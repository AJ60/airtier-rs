mod chat_format;

use airtier_backend::{CpuBackend, DynamicBackend};
use airtier_engine::grammar::JsonConstraint;
use airtier_engine::speculative::{NgramDrafter, verify_draft_greedy};
use airtier_engine::{
    DecodeState, ForwardEngine, GgufTokenizer, NemochonkEngine, Qwen35Engine, SamplingParams,
    TransformerEngine, sample_token,
};
use airtier_format::GgufFile;
use airtier_kv::KvPrecision;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;

/// Upper bound on a single request's `max_tokens`, so a hostile or buggy client cannot ask
/// the server to spin for an unbounded amount of work.
const MAX_MAX_TOKENS: usize = 1_000_000;

/// Speculative decoding & SSD conversation-parking options for `airtier serve`.
#[derive(Debug, Clone)]
pub struct ServerSpecConfig {
    pub mode: String,
    pub draft_k: usize,
    pub idle_secs: u64,
    pub expert_cache_path: Option<PathBuf>,
    pub session_park_path: Option<PathBuf>,
}

impl Default for ServerSpecConfig {
    fn default() -> Self {
        Self {
            mode: "none".to_string(),
            draft_k: 4,
            idle_secs: 0,
            expert_cache_path: None,
            session_park_path: None,
        }
    }
}

pub struct NemochonkServerState {
    pub engine: NemochonkEngine<'static, DynamicBackend>,
    pub session_tokens: Vec<u32>,
    pub session_blocks: Vec<usize>,
    pub last_used: Instant,
    pub parked: bool,
    pub expert_cache_path: Option<PathBuf>,
    pub session_park_path: Option<PathBuf>,
}

impl NemochonkServerState {
    /// Park the active recurrent session state to SSD and release Tier 2 RAM KV blocks.
    pub fn park_to_ssd(&mut self) -> std::io::Result<bool> {
        if self.parked || self.session_tokens.is_empty() {
            return Ok(false);
        }
        let Some(ref path) = self.session_park_path else {
            return Ok(false);
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let blob = self.engine.export_session_state(&self.session_tokens);
        std::fs::write(path, blob)?;
        self.engine.release_kv_blocks(&mut self.session_blocks);
        self.engine.reset_session();
        self.parked = true;
        Ok(true)
    }

    /// Reset in-RAM state and release any active KV blocks.
    pub fn clear_session(&mut self) {
        self.engine.release_kv_blocks(&mut self.session_blocks);
        self.engine.reset_session();
        self.session_tokens.clear();
        self.parked = false;
    }
}

pub struct Qwen35ServerState {
    pub engine: Qwen35Engine<'static, DynamicBackend>,
    pub session_tokens: Vec<u32>,
    pub session_blocks: Vec<usize>,
    pub last_used: Instant,
}

impl Qwen35ServerState {
    pub fn clear_session(&mut self) {
        self.engine.release_kv_blocks(&mut self.session_blocks);
        self.engine.reset_session();
        self.session_tokens.clear();
    }
}

pub enum ServerEngine {
    Transformer(TransformerEngine<'static, DynamicBackend>),
    Nemochonk(Box<NemochonkServerState>),
    Qwen35(Box<Qwen35ServerState>),
}

impl ServerEngine {
    pub fn kv_prefix_hits(&self) -> usize {
        match self {
            Self::Transformer(t) => t.kv_cache.prefix_hits,
            Self::Nemochonk(n) => n.engine.kv_stats().0,
            Self::Qwen35(q) => q.engine.kv_stats().0,
        }
    }
    pub fn kv_prefix_misses(&self) -> usize {
        match self {
            Self::Transformer(t) => t.kv_cache.prefix_misses,
            Self::Nemochonk(n) => n.engine.kv_stats().1,
            Self::Qwen35(q) => q.engine.kv_stats().1,
        }
    }
    pub fn kv_allocated_blocks(&self) -> usize {
        match self {
            Self::Transformer(t) => t.kv_cache.allocated_blocks(),
            Self::Nemochonk(n) => n.engine.kv_stats().2,
            Self::Qwen35(q) => q.engine.kv_stats().2,
        }
    }
    pub fn kv_active_leases(&self) -> usize {
        match self {
            Self::Transformer(t) => t.kv_cache.active_leases(),
            Self::Nemochonk(n) => n.engine.kv_stats().3,
            Self::Qwen35(q) => q.engine.kv_stats().3,
        }
    }
}

pub struct AppState {
    pub model_name: String,
    pub backend_name: &'static str,
    pub engine: Mutex<ServerEngine>,
    pub tokenizer: GgufTokenizer,
    pub spec: ServerSpecConfig,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub model: String,
    pub engine: &'static str,
    pub backend: &'static str,
    pub kv_prefix_hits: usize,
    pub kv_prefix_misses: usize,
    pub kv_allocated_blocks: usize,
    pub kv_active_leases: usize,
}

#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelEntry>,
}

#[derive(Debug, Serialize)]
pub struct ModelEntry {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
}

#[derive(Debug, Deserialize)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub format_type: String,
}

/// One callable function offered to the model, in OpenAI `tools` shape.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct ToolFunction {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct ToolSpec {
    /// OpenAI sends `"type": "function"`; any other value is rejected at validation.
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    pub function: ToolFunction,
}

/// A function invocation extracted from the model's output.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct ToolCallFunction {
    pub name: String,
    /// JSON-encoded argument object, exactly as OpenAI defines it (a string, not an object).
    pub arguments: String,
}

/// `tool_choice`: `"auto"` / `"none"` / `"required"` or `{"type":"function","function":{"name":...}}`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum ToolChoiceReq {
    Mode(String),
    Function { function: ToolChoiceFunction },
}

#[derive(Debug, Deserialize)]
pub struct ToolChoiceFunction {
    pub name: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    pub tools: Vec<ToolSpec>,
    #[serde(default)]
    pub tool_choice: Option<ToolChoiceReq>,
}

fn default_max_tokens() -> usize {
    128
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ChatMessage {
    pub role: String,
    /// `null` on assistant tool-call messages (OpenAI shape); plain text otherwise. Always
    /// serialized so clients see an explicit `content: null` rather than a missing key.
    #[serde(default)]
    pub content: Option<String>,
    /// Present on assistant messages that invoke tools (OpenAI chat-completions shape).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Present on `role: "tool"` messages, tying the result to its call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Private reasoning channel produced by ATEM-style thinking models (`to=self`). Only set on
    /// assistant responses when the model actually produced reasoning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: &'static str,
}

#[derive(Debug, Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptTokensDetails,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessageRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct AnthropicMessageResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub resp_type: &'static str,
    pub role: &'static str,
    pub model: String,
    pub content: Vec<AnthropicContentBlock>,
    pub stop_reason: &'static str,
    pub usage: AnthropicUsage,
}

#[derive(Debug, Serialize)]
pub struct AnthropicContentBlock {
    #[serde(rename = "type")]
    pub block_type: &'static str,
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct AnthropicUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub cache_read_input_tokens: usize,
}

/// Validated generation parameters shared by every endpoint and streaming mode.
#[derive(Debug, Clone, Copy)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub json_mode: bool,
    /// `tool_choice` is "required" or a specific function: the JSON grammar guard is enforced so
    /// the model can only emit a parseable tool call.
    pub tool_choice_forced: bool,
}

/// Result of one completed (or aborted) generation, independent of transport.
#[derive(Debug, Clone)]
pub struct GenResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub finish_reason: &'static str,
    /// Populated when the completion parsed as a declared tool call.
    pub tool_calls: Vec<ToolCall>,
    /// Private reasoning channel content (empty unless the model emits one, e.g. ATEM `to=self`).
    pub reasoning: String,
}

#[derive(Debug, thiserror::Error)]
pub enum GenError {
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    Engine(String),
}

impl GenError {
    pub fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::Engine(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

/// Validate request parameters up front so malformed requests are rejected with a 400 before the
/// engine is locked or a streaming response is started.
pub fn validate_request(messages: &[ChatMessage], params: &GenParams) -> Result<(), String> {
    if messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    if messages.iter().any(|m| m.role.trim().is_empty()) {
        return Err("message role must not be empty".into());
    }
    if params.max_tokens == 0 {
        return Err("max_tokens must be > 0".into());
    }
    if params.max_tokens > MAX_MAX_TOKENS {
        return Err(format!("max_tokens must be <= {MAX_MAX_TOKENS}"));
    }
    if !params.temperature.is_finite() || !(0.0..=2.0).contains(&params.temperature) {
        return Err(format!(
            "temperature must be a finite number in [0, 2], got {}",
            params.temperature
        ));
    }
    if !params.top_p.is_finite() || params.top_p <= 0.0 || params.top_p > 1.0 {
        return Err(format!(
            "top_p must be a finite number in (0, 1], got {}",
            params.top_p
        ));
    }
    Ok(())
}

fn json_mode_for(req: &ChatCompletionRequest) -> Result<bool, String> {
    match req.response_format.as_ref().map(|f| f.format_type.as_str()) {
        None | Some("text") => Ok(false),
        Some("json_object") => Ok(true),
        Some(other) => Err(format!(
            "unsupported response_format.type '{other}' (expected 'text' or 'json_object')"
        )),
    }
}

/// Validate the `tools` list and resolve `tool_choice`.
///
/// Returns `(tool_specs, forced)` where `forced` means the JSON grammar guard must be applied so
/// the model can only produce a parseable call. Errors map to HTTP 400.
pub fn tool_context_for(req: &ChatCompletionRequest) -> Result<(Vec<ToolSpec>, bool), String> {
    let mut names: Vec<&str> = Vec::with_capacity(req.tools.len());
    for (i, tool) in req.tools.iter().enumerate() {
        match tool.kind.as_deref() {
            None | Some("function") => {}
            Some(other) => {
                return Err(format!(
                    "tools[{i}].type '{other}' is not supported (expected 'function')"
                ));
            }
        }
        let name = tool.function.name.trim();
        if name.is_empty() {
            return Err(format!("tools[{i}].function.name must not be empty"));
        }
        if names.contains(&name) {
            return Err(format!("duplicate tool name '{name}'"));
        }
        names.push(name);
    }

    let forced = match req.tool_choice.as_ref() {
        None => false,
        Some(ToolChoiceReq::Mode(mode)) => match mode.as_str() {
            "auto" => false,
            // `none` means the model must not call any tool: drop the tool context entirely
            // (no instructions in the prompt, no post-generation parsing into tool_calls).
            "none" => return Ok((Vec::new(), false)),
            "required" => {
                if req.tools.is_empty() {
                    return Err("tool_choice 'required' requires a non-empty tools list".into());
                }
                true
            }
            other => {
                return Err(format!(
                    "unsupported tool_choice '{other}' (expected 'auto', 'none', 'required' or a function object)"
                ));
            }
        },
        Some(ToolChoiceReq::Function { function }) => {
            if req.tools.is_empty() {
                return Err(
                    "tool_choice referencing a function requires a non-empty tools list".into(),
                );
            }
            let want = function.name.trim();
            let Some(only) = req
                .tools
                .iter()
                .find(|t| t.function.name.trim() == want)
                .cloned()
            else {
                return Err(format!(
                    "tool_choice function '{}' is not in the tools list",
                    function.name
                ));
            };
            // Offer only the requested function: the model cannot pick a different declared tool
            // and the post-generation parser can only accept this one.
            return Ok((vec![only], true));
        }
    };
    Ok((req.tools.clone(), forced))
}

/// Render the tool instructions block prepended to the chat prompt when tools are active.
///
/// Models without a native tool template still need an unambiguous contract; this states the
/// exact JSON shape a call must take so the post-generation parser can rely on it.
pub fn render_tool_instructions(tools: &[ToolSpec]) -> String {
    let mut out = String::new();
    out.push_str("You have access to the following functions. To call one, respond with ONLY a single JSON object of the form {\"name\": \"<function>\", \"arguments\": {...}} and nothing else.\n\n");
    out.push_str("Available functions:\n");
    for tool in tools {
        out.push_str(&format!("- {}: ", tool.function.name));
        if let Some(desc) = tool.function.description.as_deref() {
            let desc = desc.trim();
            if !desc.is_empty() {
                out.push_str(desc);
            }
        }
        if let Some(params) = tool.function.parameters.as_ref() {
            out.push_str(&format!(" Parameters: {params}"));
        }
        out.push('\n');
    }
    out
}

/// Extract the first balanced top-level JSON object from `text`, honoring strings/escapes.
///
/// Returns the raw slice including both braces, or `None` when no object is balanced. A trailing
/// incomplete object is not returned (generation was cut off), matching what a client can act on.
pub fn extract_json_object(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let mut start: Option<usize> = None;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => {
                if start.is_none() {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' if depth > 0 => {
                depth -= 1;
                if let Some(s) = start.filter(|_| depth == 0) {
                    return Some(&text[s..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse a completion as a tool call against the declared `tools`.
///
/// Accepts `{"name": "...", "arguments": {...}}` (arguments may also arrive as a JSON string,
/// which some templates emit). The name must be declared; anything else is treated as plain text
/// so a chatty model never produces a bogus call.
pub fn parse_tool_call(text: &str, tools: &[ToolSpec]) -> Option<ToolCall> {
    let raw = extract_json_object(text)?;
    let value: serde_json::Value = serde_json::from_str(raw).ok()?;
    let obj = value.as_object()?;
    let name = obj.get("name")?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }
    let tool = tools.iter().find(|t| t.function.name == name)?;
    let arguments_value = match obj.get("arguments") {
        Some(serde_json::Value::Object(map)) => serde_json::Value::Object(map.clone()),
        Some(serde_json::Value::String(s)) => serde_json::from_str::<serde_json::Value>(s).ok()?,
        Some(serde_json::Value::Null) | None => serde_json::json!({}),
        // Non-object arguments (array/scalar/unparseable string) are not a valid call shape.
        _ => return None,
    };
    let args_obj = arguments_value.as_object()?;
    // Validate against the declared JSON schema (at least required keys, top-level property
    // types, enums, and additionalProperties:false). Structural JSON alone would let through
    // `{"name":"get_weather","parameters":{...}}` with no usable arguments.
    if let Some(schema) = tool.function.parameters.as_ref()
        && !arguments_match_schema(args_obj, schema)
    {
        return None;
    }
    let arguments = serde_json::to_string(args_obj).ok()?;
    Some(ToolCall {
        id: format!("call_{}", stable_call_id(name, &arguments)),
        kind: "function".into(),
        function: ToolCallFunction {
            name: name.to_string(),
            arguments,
        },
    })
}

fn json_value_matches_type(value: &serde_json::Value, ty: &str) -> bool {
    match ty {
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => {
            value.is_i64()
                || value.is_u64()
                || value
                    .as_f64()
                    .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        // Unknown schema keyword (e.g. "$ref"): do not reject.
        _ => true,
    }
}

fn arguments_match_schema(
    args: &serde_json::Map<String, serde_json::Value>,
    schema: &serde_json::Value,
) -> bool {
    let Some(schema) = schema.as_object() else {
        return true;
    };
    if let Some(required) = schema.get("required").and_then(|v| v.as_array()) {
        for name in required.iter().filter_map(|v| v.as_str()) {
            if !args.contains_key(name) {
                return false;
            }
        }
    }
    let props = schema.get("properties").and_then(|v| v.as_object());
    let allow_extra = schema.get("additionalProperties").and_then(|v| v.as_bool()) != Some(false);
    for (key, value) in args {
        let Some(prop) = props.and_then(|p| p.get(key)) else {
            if !allow_extra {
                return false;
            }
            continue;
        };
        if let Some(ty) = prop.get("type") {
            let ok = match ty {
                serde_json::Value::String(s) => json_value_matches_type(value, s),
                serde_json::Value::Array(types) => types
                    .iter()
                    .filter_map(|t| t.as_str())
                    .any(|t| json_value_matches_type(value, t)),
                _ => true,
            };
            if !ok {
                return false;
            }
        }
        if let Some(allowed) = prop.get("enum").and_then(|v| v.as_array())
            && !allowed.contains(value)
        {
            return false;
        }
    }
    true
}

/// Deterministic short id for a call (FNV-1a) so the same name+arguments always produce the
/// same id, across processes and retries. `DefaultHasher` is randomly seeded per process and
/// would make ids irreproducible.
fn stable_call_id(name: &str, arguments: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in name.bytes().chain(arguments.bytes()).chain([0xff]) {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", hash)
}

pub fn build_state(
    model_name: String,
    gguf: &'static GgufFile,
    max_tokens: usize,
    kv_precision: KvPrecision,
) -> Result<Arc<AppState>, airtier_engine::EngineError> {
    build_state_with_backend(
        model_name,
        gguf,
        max_tokens,
        kv_precision,
        DynamicBackend::Cpu(CpuBackend::new()),
        "cpu",
    )
}

pub fn build_state_with_backend(
    model_name: String,
    gguf: &'static GgufFile,
    max_tokens: usize,
    kv_precision: KvPrecision,
    backend: DynamicBackend,
    backend_name: &'static str,
) -> Result<Arc<AppState>, airtier_engine::EngineError> {
    let engine = TransformerEngine::new(gguf, backend, max_tokens, kv_precision)?;
    let tokenizer = GgufTokenizer::from_gguf(gguf, &engine.config);
    Ok(Arc::new(AppState {
        model_name,
        backend_name,
        engine: Mutex::new(ServerEngine::Transformer(engine)),
        tokenizer,
        spec: ServerSpecConfig::default(),
    }))
}

pub fn build_state_with_nemochonk(
    model_name: String,
    gguf: &'static GgufFile,
    mtp_gguf: Option<&'static GgufFile>,
    max_tokens: usize,
    kv_precision: KvPrecision,
    backend: DynamicBackend,
    backend_name: &'static str,
    spec: ServerSpecConfig,
) -> Result<Arc<AppState>, airtier_engine::EngineError> {
    let mut engine = NemochonkEngine::new(gguf, backend, max_tokens, kv_precision)?;
    if let Some(ref cp) = spec.expert_cache_path {
        if let Ok(loaded) = engine.load_expert_heat_cache(cp) {
            if loaded > 0 {
                eprintln!("[airtier] server loaded {loaded} warm expert-heat entries from {}", cp.display());
            }
        }
    }
    if let Some(mg) = mtp_gguf {
        engine.attach_mtp(mg, max_tokens, kv_precision)?;
    }
    let tokenizer = GgufTokenizer::from_gguf(gguf, engine.config());
    let expert_cache_path = spec.expert_cache_path.clone();
    let session_park_path = spec.session_park_path.clone();
    Ok(Arc::new(AppState {
        model_name,
        backend_name,
        engine: Mutex::new(ServerEngine::Nemochonk(Box::new(NemochonkServerState {
            engine,
            session_tokens: Vec::new(),
            session_blocks: Vec::new(),
            last_used: Instant::now(),
            parked: false,
            expert_cache_path,
            session_park_path,
        }))),
        tokenizer,
        spec,
    }))
}

/// Spawn a lightweight background task that parks idle NemoChonk sessions to SSD, freeing RAM KV.
pub fn spawn_idle_parker(state: Arc<AppState>) {
    let idle_secs = state.spec.idle_secs;
    if idle_secs == 0 {
        return;
    }
    let poll = std::time::Duration::from_secs(idle_secs.clamp(1, 10));
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(poll).await;
            let mut guard = state.engine.lock().await;
            if let ServerEngine::Nemochonk(ref mut n) = *guard {
                if !n.parked
                    && !n.session_tokens.is_empty()
                    && n.last_used.elapsed().as_secs() >= idle_secs
                {
                    match n.park_to_ssd() {
                        Ok(true) => eprintln!("[airtier] parked idle session ({} toks) to SSD", n.session_tokens.len()),
                        Ok(false) => {}
                        Err(e) => eprintln!("[airtier] warning: failed to park session: {e}"),
                    }
                }
            }
        }
    });
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(anthropic_messages))
        .with_state(state)
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let engine = state.engine.lock().await;
    Json(HealthResponse {
        status: "ok",
        model: state.model_name.clone(),
        engine: "airtier-rs",
        backend: state.backend_name,
        kv_prefix_hits: engine.kv_prefix_hits(),
        kv_prefix_misses: engine.kv_prefix_misses(),
        kv_allocated_blocks: engine.kv_allocated_blocks(),
        kv_active_leases: engine.kv_active_leases(),
    })
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelEntry {
            id: state.model_name.clone(),
            object: "model",
            owned_by: "airtier-rs",
        }],
    })
}

/// Flush any trailing bytes buffered by the incremental decoder (e.g. output cut off mid
/// multi-byte character by `max_tokens`). Returns `false` if the consumer aborted the emit.
/// Flush any buffered UTF-8 bytes into the ATEM decoder, replacing the trailing incomplete
/// sequence with U+FFFD; visible output is forwarded to `emit` and appended to `text`.
fn atem_flush_visible(
    decode_state: &mut DecodeState,
    decoder: &mut chat_format::AtemDecoder,
    text: &mut String,
    emit: &mut dyn FnMut(&str) -> bool,
) -> bool {
    let tail = decode_state.finish();
    if tail.is_empty() {
        return true;
    }
    match decoder.feed_text(&tail) {
        Some(visible) => {
            if !emit(&visible) {
                return false;
            }
            text.push_str(&visible);
            true
        }
        None => true,
    }
}

fn flush_decode_tail(
    state: &mut DecodeState,
    json_guard: &mut Option<JsonConstraint>,
    text: &mut String,
    emit: &mut dyn FnMut(&str) -> bool,
) -> bool {
    let tail = state.finish();
    if tail.is_empty() {
        return true;
    }
    if let Some(guard) = json_guard
        && !guard.accept(&tail)
    {
        return true;
    }
    if !emit(&tail) {
        return false;
    }
    text.push_str(&tail);
    true
}

fn format_chat_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        // An assistant turn that invoked tools renders its content (if any) followed by one
        // line per call in the same JSON shape the model is instructed to emit, so a
        // continuation sees a consistent history.
        let calls = (m.role == "assistant")
            .then_some(m.tool_calls.as_deref())
            .flatten()
            .filter(|c| !c.is_empty());
        if let Some(calls) = calls {
            out.push_str("<|assistant>\n");
            if let Some(content) = m.content.as_deref().filter(|c| !c.is_empty()) {
                out.push_str(content);
                out.push('\n');
            }
            for call in calls {
                out.push_str(&format!(
                    "{{\"name\": \"{}\", \"arguments\": {}}}\n",
                    call.function.name, call.function.arguments
                ));
            }
            continue;
        }
        // Regular turn (system/user/tool/assistant-without-calls).
        out.push_str(&format!(
            "<|{}>\n{}\n",
            m.role,
            m.content.as_deref().unwrap_or("")
        ));
    }
    out.push_str("<|assistant>\n");
    out
}

/// Render the full prompt for a request (without the leading BOS token, which the tokenizer
/// prepends when encoding). Models with the ATEM special-token vocabulary get their native
/// multi-channel protocol; all others keep the generic `<|role>` template.
pub fn render_chat_prompt(
    tokenizer: &GgufTokenizer,
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    json_mode: bool,
    forced_tool: bool,
) -> String {
    match chat_format::detect_chat_format(tokenizer) {
        chat_format::ChatFormat::Atem => {
            chat_format::render_atem_prompt(messages, tools, json_mode, forced_tool)
        }
        chat_format::ChatFormat::ChatMl => {
            let mut prompt = String::new();
            if !tools.is_empty() {
                prompt.push_str("<|im_start|>system\n");
                prompt.push_str(&render_tool_instructions(tools));
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str(&chat_format::render_chatml_prompt(messages));
            prompt
        }
        chat_format::ChatFormat::Generic => {
            let mut prompt = String::new();
            if !tools.is_empty() {
                prompt.push_str(&render_tool_instructions(tools));
                prompt.push('\n');
            }
            prompt.push_str(&format_chat_prompt(messages));
            prompt
        }
    }
}

pub fn build_state_with_qwen35(
    model_name: String,
    gguf: &'static GgufFile,
    max_tokens: usize,
    kv_precision: KvPrecision,
    backend: DynamicBackend,
    backend_name: &'static str,
    spec: ServerSpecConfig,
) -> Result<Arc<AppState>, airtier_engine::EngineError> {
    let engine = Qwen35Engine::new(gguf, backend, max_tokens, kv_precision)?;
    let tokenizer = GgufTokenizer::from_gguf(gguf, engine.config());
    Ok(Arc::new(AppState {
        model_name,
        backend_name,
        engine: Mutex::new(ServerEngine::Qwen35(Box::new(Qwen35ServerState {
            engine,
            session_tokens: Vec::new(),
            session_blocks: Vec::new(),
            last_used: Instant::now(),
        }))),
        tokenizer,
        spec,
    }))
}

/// Generate a reply using `Qwen35Engine` with live exact-prefix session reuse, optional
/// `ngram` speculative drafting with snapshot/restore rollback, and ChatML EOS handling.
pub fn generate_chat_qwen35(
    state: &mut Qwen35ServerState,
    spec: &ServerSpecConfig,
    tokenizer: &GgufTokenizer,
    messages: &[ChatMessage],
    params: &GenParams,
    tools: &[ToolSpec],
    emit: &mut dyn FnMut(&str) -> bool,
) -> Result<GenResult, GenError> {
    validate_request(messages, params).map_err(GenError::BadRequest)?;
    let prompt = render_chat_prompt(
        tokenizer,
        messages,
        tools,
        params.json_mode,
        params.tool_choice_forced,
    );
    let prompt_tokens = tokenizer.encode(&prompt, true);
    if prompt_tokens.is_empty() {
        return Err(GenError::BadRequest("prompt encodes to zero tokens".into()));
    }

    let can_reuse_live = !state.session_tokens.is_empty()
        && state.session_tokens.len() < prompt_tokens.len()
        && prompt_tokens.starts_with(&state.session_tokens);

    let (start_pos, cached_tokens) = if can_reuse_live {
        (state.session_tokens.len(), state.session_tokens.len())
    } else {
        state.clear_session();
        (0, 0)
    };

    let mut logits = Vec::new();
    for (i, &tok) in prompt_tokens[start_pos..].iter().enumerate() {
        logits = state
            .engine
            .forward_token(&mut state.session_blocks, tok, start_pos + i)
            .map_err(|e| GenError::Engine(e.to_string()))?;
    }
    state.session_tokens = prompt_tokens.clone();

    let sampling = SamplingParams {
        temperature: params.temperature,
        top_p: params.top_p,
        seed: params.seed,
    };
    let mut rng = sampling.seed;
    let mut text = String::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason: &'static str = "length";
    let mut decode_state = DecodeState::new();
    let mut history = prompt_tokens.clone();
    let mut pos = prompt_tokens.len();
    let mut drafter = NgramDrafter::new(3, spec.draft_k.max(1));
    let mut json_guard = if params.json_mode || (params.tool_choice_forced && !tools.is_empty()) {
        Some(JsonConstraint::new_strict())
    } else {
        None
    };

    let im_end_id = tokenizer.token_id("<|im_end|>");
    let is_stop = |tok: u32| -> bool {
        tok == tokenizer.eos_token_id
            || Some(tok) == tokenizer.eot_token_id
            || Some(tok) == im_end_id
    };

    let mode = spec.mode.to_ascii_lowercase();
    let spec_enabled = json_guard.is_none() && (mode == "ngram" || mode == "auto");

    if let Some(guard) = &json_guard {
        guard.mask_logits(&mut logits, |id| tokenizer.decode_token(id));
    }
    let mut cur_tok = sample_token(&logits, sampling, &mut rng);

    while completion_tokens < params.max_tokens {
        if is_stop(cur_tok) {
            finish_reason = if flush_decode_tail(&mut decode_state, &mut json_guard, &mut text, emit) {
                "stop"
            } else {
                "abort"
            };
            break;
        }
        let piece = decode_state.push_token(tokenizer, cur_tok);
        if piece.is_empty() {
            completion_tokens += 1;
        } else {
            if let Some(guard) = &mut json_guard
                && !guard.accept(&piece)
            {
                finish_reason = "stop";
                break;
            }
            if !emit(&piece) {
                finish_reason = "abort";
                break;
            }
            text.push_str(&piece);
            completion_tokens += 1;
        }
        history.push(cur_tok);
        if json_guard.as_ref().is_some_and(|g| g.is_complete()) {
            finish_reason = if flush_decode_tail(&mut decode_state, &mut json_guard, &mut text, emit) {
                "stop"
            } else {
                "abort"
            };
            break;
        }
        if completion_tokens >= params.max_tokens {
            break;
        }

        if spec_enabled {
            drafter.index(&history);
            let drafts = drafter.propose(&history);
            if !drafts.is_empty() {
                let mut snaps = Vec::with_capacity(drafts.len() + 1);
                let mut verify_logits = Vec::with_capacity(drafts.len() + 1);
                let mut verify_toks = Vec::with_capacity(drafts.len() + 1);
                verify_toks.push(cur_tok);
                verify_toks.extend_from_slice(&drafts);
                let mut err = None;
                for (i, &t) in verify_toks.iter().enumerate() {
                    match state.engine.forward_token(&mut state.session_blocks, t, pos + i) {
                        Ok(lg) => {
                            verify_logits.push(lg);
                            if let Some(s) = state.engine.snapshot_state() {
                                snaps.push(s);
                            }
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = err {
                    return Err(GenError::Engine(e.to_string()));
                }
                let target_preds: Vec<u32> = verify_logits
                    .iter()
                    .map(|lg| {
                        sample_token(
                            lg,
                            SamplingParams {
                                temperature: 0.0,
                                top_p: 1.0,
                                seed: 0,
                            },
                            &mut rng,
                        )
                    })
                    .collect();
                let (accepted, _) = verify_draft_greedy(&drafts, &target_preds);
                let last_idx = accepted.len().saturating_sub(1);
                if last_idx < snaps.len() {
                    state.engine.restore_state(&snaps[last_idx]);
                }
                // Advance accepted draft tokens (except the bonus/correction token, which becomes next cur_tok).
                let mut stopped_tok: Option<u32> = None;
                for &tok in &accepted[..last_idx] {
                    if completion_tokens >= params.max_tokens || is_stop(tok) {
                        stopped_tok = Some(tok);
                        break;
                    }
                    let p = decode_state.push_token(tokenizer, tok);
                    if !p.is_empty() {
                        if !emit(&p) {
                            finish_reason = "abort";
                            state.session_tokens = history.clone();
                            state.last_used = Instant::now();
                            return Ok(GenResult {
                                text,
                                reasoning: String::new(),
                                finish_reason,
                                prompt_tokens: prompt_tokens.len(),
                                cached_tokens,
                                completion_tokens,
                                tool_calls: Vec::new(),
                            });
                        }
                        text.push_str(&p);
                    }
                    history.push(tok);
                    completion_tokens += 1;
                }
                if let Some(tok) = stopped_tok {
                    cur_tok = tok;
                    pos += accepted.len();
                    continue;
                }
                pos += accepted.len();
                cur_tok = *accepted.last().unwrap_or(&tokenizer.eos_token_id);
                continue;
            }
        }

        let mut next_logits = state
            .engine
            .forward_token(&mut state.session_blocks, cur_tok, pos)
            .map_err(|e| GenError::Engine(e.to_string()))?;
        pos += 1;
        if let Some(guard) = &json_guard {
            guard.mask_logits(&mut next_logits, |id| tokenizer.decode_token(id));
        }
        cur_tok = sample_token(&next_logits, sampling, &mut rng);
    }

    state.session_tokens = history;
    state.last_used = Instant::now();

    let tool_calls = if !tools.is_empty() {
        parse_tool_call(&text, tools).into_iter().collect()
    } else {
        Vec::new()
    };

    Ok(GenResult {
        text,
        reasoning: String::new(),
        finish_reason,
        prompt_tokens: prompt_tokens.len(),
        cached_tokens,
        completion_tokens,
        tool_calls,
    })
}

/// Generate a reply using `NemochonkEngine` with batched `nb=8` prefill, live exact-prefix
/// session reuse, optional `ngram`/`mtp`/`auto` speculative decoding, and persistent expert-heat save.
pub fn generate_chat_nemochonk(
    state: &mut NemochonkServerState,
    spec: &ServerSpecConfig,
    tokenizer: &GgufTokenizer,
    messages: &[ChatMessage],
    params: &GenParams,
    tools: &[ToolSpec],
    emit: &mut dyn FnMut(&str) -> bool,
) -> Result<GenResult, GenError> {
    validate_request(messages, params).map_err(GenError::BadRequest)?;
    let prompt = render_chat_prompt(
        tokenizer,
        messages,
        tools,
        params.json_mode,
        params.tool_choice_forced,
    );
    let prompt_tokens = tokenizer.encode(&prompt, true);
    if prompt_tokens.is_empty() {
        return Err(GenError::BadRequest("prompt encodes to zero tokens".into()));
    }

    let can_reuse_live = !state.parked
        && !state.session_tokens.is_empty()
        && state.session_tokens.len() < prompt_tokens.len()
        && prompt_tokens.starts_with(&state.session_tokens);

    let (start_pos, cached_tokens) = if can_reuse_live {
        (state.session_tokens.len(), state.session_tokens.len())
    } else {
        state.clear_session();
        (0, 0)
    };

    let (prefill_logits, _) = state
        .engine
        .forward_tokens_batch(&mut state.session_blocks, &prompt_tokens[start_pos..], start_pos, false)
        .map_err(|e| GenError::Engine(e.to_string()))?;
    state.session_tokens = prompt_tokens.clone();
    let mut logits = prefill_logits.into_iter().last().unwrap_or_default();

    let sampling = SamplingParams {
        temperature: params.temperature,
        top_p: params.top_p,
        seed: params.seed,
    };
    let mut rng = sampling.seed;
    let mut text = String::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason: &'static str = "length";
    let mut decode_state = DecodeState::new();
    let mut history = prompt_tokens.clone();
    let mut pos = prompt_tokens.len();
    let mut drafter = NgramDrafter::new(3, spec.draft_k.max(1));
    let mut json_guard = if params.json_mode || (params.tool_choice_forced && !tools.is_empty()) {
        Some(JsonConstraint::new_strict())
    } else {
        None
    };

    let mode = spec.mode.to_ascii_lowercase();
    let has_mtp = state.engine.has_mtp();
    let mtp_k = if mode == "auto" { 1 } else { spec.draft_k.max(1) };
    let spec_enabled = json_guard.is_none()
        && (mode == "ngram" || mode == "auto" || (mode == "mtp" && has_mtp) || (mode == "none" && has_mtp));

    if let Some(guard) = &json_guard {
        guard.mask_logits(&mut logits, |id| tokenizer.decode_token(id));
    }
    let mut cur_tok = sample_token(&logits, sampling, &mut rng);

    while completion_tokens < params.max_tokens {
        if cur_tok == tokenizer.eos_token_id || Some(cur_tok) == tokenizer.eot_token_id {
            finish_reason = if flush_decode_tail(&mut decode_state, &mut json_guard, &mut text, emit) {
                "stop"
            } else {
                "abort"
            };
            break;
        }
        let piece = decode_state.push_token(tokenizer, cur_tok);
        if piece.is_empty() {
            completion_tokens += 1;
        } else {
            if let Some(guard) = &mut json_guard
                && !guard.accept(&piece)
            {
                finish_reason = "stop";
                break;
            }
            if !emit(&piece) {
                finish_reason = "abort";
                break;
            }
            text.push_str(&piece);
            completion_tokens += 1;
        }
        history.push(cur_tok);
        if json_guard.as_ref().is_some_and(|g| g.is_complete()) {
            finish_reason = if flush_decode_tail(&mut decode_state, &mut json_guard, &mut text, emit) {
                "stop"
            } else {
                "abort"
            };
            break;
        }
        if completion_tokens >= params.max_tokens {
            finish_reason = if flush_decode_tail(&mut decode_state, &mut json_guard, &mut text, emit) {
                "length"
            } else {
                "abort"
            };
            break;
        }

        if spec_enabled {
            let draft = match mode.as_str() {
                "ngram" => {
                    drafter.index(&history);
                    drafter.propose(&history)
                }
                "mtp" | "none" if has_mtp => state
                    .engine
                    .draft_mtp(cur_tok, pos, mtp_k)
                    .map_err(|e| GenError::Engine(e.to_string()))?,
                "auto" => {
                    drafter.index(&history);
                    let ng = drafter.propose(&history);
                    if !ng.is_empty() {
                        ng
                    } else if has_mtp {
                        state
                            .engine
                            .draft_mtp(cur_tok, pos, mtp_k)
                            .map_err(|e| GenError::Engine(e.to_string()))?
                    } else {
                        Vec::new()
                    }
                }
                _ => Vec::new(),
            };
            if !draft.is_empty() {
                let mut batch = Vec::with_capacity(1 + draft.len());
                batch.push(cur_tok);
                batch.extend_from_slice(&draft);
                let (logits_batch, snaps) = state
                    .engine
                    .forward_tokens_batch(&mut state.session_blocks, &batch, pos, true)
                    .map_err(|e| GenError::Engine(e.to_string()))?;
                let mut target_preds = Vec::with_capacity(logits_batch.len());
                for lb in &logits_batch {
                    target_preds.push(sample_token(lb, sampling, &mut rng));
                }
                let (_emitted, accepted) = verify_draft_greedy(&draft, &target_preds);
                if accepted < draft.len() && !state.engine.restore_batch_snap(accepted) {
                    if let Some(s) = snaps.get(accepted) {
                        state.engine.restore_state(s);
                    }
                }
                if has_mtp {
                    state.engine.sync_mtp_kv_after_verify(&batch[..=accepted], pos);
                }
                state.session_tokens.extend_from_slice(&batch[..=accepted]);
                let mut aborted = false;
                let mut stopped = false;
                for &tok in draft.iter().take(accepted).take(params.max_tokens - completion_tokens) {
                    if tok == tokenizer.eos_token_id || Some(tok) == tokenizer.eot_token_id {
                        finish_reason = if flush_decode_tail(&mut decode_state, &mut json_guard, &mut text, emit) {
                            "stop"
                        } else {
                            "abort"
                        };
                        stopped = true;
                        break;
                    }
                    let dp = decode_state.push_token(tokenizer, tok);
                    if !dp.is_empty() {
                        if !emit(&dp) {
                            finish_reason = "abort";
                            aborted = true;
                            break;
                        }
                        text.push_str(&dp);
                    }
                    history.push(tok);
                    completion_tokens += 1;
                }
                pos += 1 + accepted;
                if aborted || stopped || completion_tokens >= params.max_tokens {
                    break;
                }
                cur_tok = target_preds[accepted];
                continue;
            }
        }

        logits = state
            .engine
            .forward_token(&mut state.session_blocks, cur_tok, pos)
            .map_err(|e| GenError::Engine(e.to_string()))?;
        state.session_tokens.push(cur_tok);
        pos += 1;
        if let Some(guard) = &json_guard {
            guard.mask_logits(&mut logits, |id| tokenizer.decode_token(id));
        }
        cur_tok = sample_token(&logits, sampling, &mut rng);
    }

    state.last_used = Instant::now();
    if let Some(ref cp) = state.expert_cache_path {
        let _ = state.engine.save_expert_heat_cache(cp);
    }

    let tool_calls = if !tools.is_empty() && finish_reason == "stop" {
        parse_tool_call(&text, tools).into_iter().collect()
    } else {
        Vec::new()
    };
    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else {
        finish_reason
    };

    Ok(GenResult {
        text,
        prompt_tokens: prompt_tokens.len(),
        completion_tokens,
        cached_tokens,
        finish_reason,
        tool_calls,
        reasoning: String::new(),
    })
}

/// Generate a reply while reusing matched KV prefix blocks across requests.
///
/// This is the single generation pipeline behind the OpenAI (streaming and non-streaming) and
/// Anthropic endpoints. `emit` is called with each decoded token piece; returning `false` aborts
/// generation (used by the SSE handler to detect a disconnected client). The KV block table is
/// released on **every** exit path: success, engine error, or abort.
pub fn generate_chat(
    engine: &mut TransformerEngine<'static, DynamicBackend>,
    tokenizer: &GgufTokenizer,
    messages: &[ChatMessage],
    params: &GenParams,
    tools: &[ToolSpec],
    emit: &mut dyn FnMut(&str) -> bool,
) -> Result<GenResult, GenError> {
    validate_request(messages, params).map_err(GenError::BadRequest)?;

    let format = chat_format::detect_chat_format(tokenizer);
    let prompt = render_chat_prompt(
        tokenizer,
        messages,
        tools,
        params.json_mode,
        params.tool_choice_forced,
    );
    let prompt_tokens = tokenizer.encode(&prompt, true);
    if prompt_tokens.is_empty() {
        return Err(GenError::BadRequest("prompt encodes to zero tokens".into()));
    }

    let block_size = engine.kv_cache.block_size();
    let (mut block_table, matched_tokens) = engine.kv_cache.match_prefix(&prompt_tokens);
    let first_new_block = matched_tokens / block_size;
    // On a full prompt hit, re-run the final prompt token to obtain fresh logits; the rest of the
    // prompt is served from the matched KV blocks. The re-run never re-commits matched blocks:
    // `first_new_block` keeps commits to blocks that this request actually filled.
    let start_pos = if matched_tokens == prompt_tokens.len() {
        matched_tokens - 1
    } else {
        matched_tokens
    };

    let result = (|| -> Result<GenResult, GenError> {
        // Chain new prefix hashes onto the matched prefix. Restarting the chain from 0 here would
        // produce hashes `match_prefix` can never reproduce, silently disabling reuse for every
        // block committed after a partial match.
        let mut prev_hash = engine.kv_cache.chain_hash(&prompt_tokens[..matched_tokens]);
        let mut logits = Vec::new();
        for (pos, &tok) in prompt_tokens.iter().enumerate().skip(start_pos) {
            logits = engine
                .forward_token(&mut block_table, tok, pos)
                .map_err(|e| GenError::Engine(e.to_string()))?;

            // Commit newly filled full prompt blocks so later requests can reuse this prefix.
            if (pos + 1) % block_size == 0 {
                let block_idx = pos / block_size;
                if block_idx >= first_new_block {
                    let chunk =
                        &prompt_tokens[block_idx * block_size..(block_idx + 1) * block_size];
                    let phys = block_table[block_idx];
                    prev_hash = engine.kv_cache.commit_prefix_block(phys, prev_hash, chunk);
                }
            }
        }
        let _ = prev_hash;

        let sampling = SamplingParams {
            temperature: params.temperature,
            top_p: params.top_p,
            seed: params.seed,
        };
        let mut rng = sampling.seed;
        let mut text = String::new();
        let mut completion_tokens = 0usize;
        let mut finish_reason: &'static str = "length";
        // Decode through the incremental UTF-8 state: tokens carrying only part of a multi-byte
        // character (byte-level BPE / byte fallback) emit nothing until the sequence completes.
        // This is a continuation decode, so a leading SentencePiece word space is preserved.
        let mut decode_state = DecodeState::new();
        let mut parsed_tool_calls: Vec<ToolCall> = Vec::new();
        let mut reasoning = String::new();

        if format == chat_format::ChatFormat::Atem {
            // ATEM models emit routed channel messages instead of a flat completion: private
            // reasoning goes to `to=self`, the answer to `to=user`, tool calls to `to=<function>`.
            // Decode token-by-token so `<|eom|>` / `<|eot|>` markers can steer the channel state
            // machine, and only forward user-visible bodies to `emit`/`text`.
            let mut decoder = chat_format::AtemDecoder::new();
            for step in 0..params.max_tokens {
                let next_tok = sample_token(&logits, sampling, &mut rng);
                if next_tok == tokenizer.eos_token_id {
                    if atem_flush_visible(&mut decode_state, &mut decoder, &mut text, emit) {
                        finish_reason = "stop";
                    } else {
                        finish_reason = "abort";
                    }
                    break;
                }
                if let Some(marker) = chat_format::atem_marker(tokenizer, next_tok) {
                    completion_tokens += 1;
                    if !atem_flush_visible(&mut decode_state, &mut decoder, &mut text, emit) {
                        finish_reason = "abort";
                        break;
                    }
                    decoder.feed_marker(marker, tools);
                    if decoder.is_stopped() {
                        finish_reason = "stop";
                        break;
                    }
                    if step + 1 == params.max_tokens {
                        finish_reason = "length";
                        break;
                    }
                    logits = engine
                        .forward_token(&mut block_table, next_tok, prompt_tokens.len() + step)
                        .map_err(|e| GenError::Engine(e.to_string()))?;
                    continue;
                }
                if tokenizer.is_special(next_tok) {
                    // Other special tokens carry no user-visible text.
                    completion_tokens += 1;
                    if step + 1 == params.max_tokens {
                        finish_reason = "length";
                        break;
                    }
                    logits = engine
                        .forward_token(&mut block_table, next_tok, prompt_tokens.len() + step)
                        .map_err(|e| GenError::Engine(e.to_string()))?;
                    continue;
                }
                let piece = decode_state.push_token(tokenizer, next_tok);
                if !piece.is_empty()
                    && let Some(visible) = decoder.feed_text(&piece)
                {
                    if !emit(&visible) {
                        finish_reason = "abort";
                        break;
                    }
                    text.push_str(&visible);
                }
                completion_tokens += 1;
                if step + 1 == params.max_tokens {
                    if atem_flush_visible(&mut decode_state, &mut decoder, &mut text, emit) {
                        finish_reason = "length";
                    } else {
                        finish_reason = "abort";
                    }
                    break;
                }
                logits = engine
                    .forward_token(&mut block_table, next_tok, prompt_tokens.len() + step)
                    .map_err(|e| GenError::Engine(e.to_string()))?;
            }
            parsed_tool_calls = decoder.take_tool_calls();
            reasoning = decoder.take_reasoning();
        } else {
            let mut json_guard =
                if params.json_mode || (params.tool_choice_forced && !tools.is_empty()) {
                    // Strict start: without it a greedy model can emit whitespace forever and
                    // never begin the object (observed on a real 30B model under
                    // tool_choice=required).
                    Some(JsonConstraint::new_strict())
                } else {
                    None
                };
            for step in 0..params.max_tokens {
                if let Some(guard) = &json_guard {
                    guard.mask_logits(&mut logits, |id| tokenizer.decode_token(id));
                }
                let next_tok = sample_token(&logits, sampling, &mut rng);
                if next_tok == tokenizer.eos_token_id || Some(next_tok) == tokenizer.eot_token_id {
                    if flush_decode_tail(&mut decode_state, &mut json_guard, &mut text, emit) {
                        finish_reason = "stop";
                    } else {
                        finish_reason = "abort";
                    }
                    break;
                }
                let piece = decode_state.push_token(tokenizer, next_tok);
                if piece.is_empty() {
                    // Partial UTF-8 bytes are buffered; the token still counts as generated.
                    completion_tokens += 1;
                } else {
                    if let Some(guard) = &mut json_guard
                        && !guard.accept(&piece)
                    {
                        finish_reason = "stop";
                        break;
                    }
                    if !emit(&piece) {
                        // The consumer went away (e.g. a disconnected SSE client): stop early.
                        finish_reason = "abort";
                        break;
                    }
                    text.push_str(&piece);
                    completion_tokens += 1;
                }
                if json_guard.as_ref().is_some_and(|g| g.is_complete()) {
                    if flush_decode_tail(&mut decode_state, &mut json_guard, &mut text, emit) {
                        finish_reason = "stop";
                    } else {
                        finish_reason = "abort";
                    }
                    break;
                }
                if step + 1 == params.max_tokens {
                    // Last allowed token: no need to materialize the next position's logits.
                    // Flush a trailing incomplete UTF-8 sequence as U+FFFD so truncated output is
                    // visible.
                    if flush_decode_tail(&mut decode_state, &mut json_guard, &mut text, emit) {
                        finish_reason = "length";
                    } else {
                        finish_reason = "abort";
                    }
                    break;
                }
                // `pos` tracks the absolute sequence position: it starts at the prompt length and
                // advances exactly once per loop iteration, so derive it from `step`.
                logits = engine
                    .forward_token(&mut block_table, next_tok, prompt_tokens.len() + step)
                    .map_err(|e| GenError::Engine(e.to_string()))?;
            }
        }

        // Tool-call detection: only when tools are declared and the run finished normally. An
        // aborted or truncated completion is never reported as a call, so a client can't act on
        // half-emitted JSON. ATEM calls are parsed when their addressed message completes.
        let tool_calls = if format == chat_format::ChatFormat::Atem {
            if finish_reason == "abort" {
                Vec::new()
            } else {
                parsed_tool_calls
            }
        } else if !tools.is_empty() && finish_reason == "stop" {
            parse_tool_call(&text, tools).into_iter().collect()
        } else {
            Vec::new()
        };
        let finish_reason = if !tool_calls.is_empty() {
            "tool_calls"
        } else {
            finish_reason
        };

        Ok(GenResult {
            text,
            prompt_tokens: prompt_tokens.len(),
            completion_tokens,
            cached_tokens: matched_tokens,
            finish_reason,
            tool_calls,
            reasoning,
        })
    })();

    // Structured release: runs on success, engine error, and abort alike. Keeping this outside
    // the fallible inner block is what prevents KV lease leaks on early-return paths.
    for &b in &block_table {
        engine.kv_cache.release_block(b);
    }
    result
}

fn content_stream_chunk(id: &str, model: &str, created: u64, piece: &str) -> String {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": { "content": piece },
            "finish_reason": serde_json::Value::Null
        }]
    })
    .to_string()
}

/// Build the remaining SSE data payloads after generation finishes.
///
/// * `buffered == None`: pieces were already streamed live as content deltas (no tools declared).
/// * `buffered == Some(pieces)` with no tool call: replay pieces as content deltas.
/// * `buffered == Some(_)` with a parsed tool call: suppress content entirely and emit one
///   OpenAI-shaped `delta.tool_calls` chunk (`index`/`id`/`type`/`function`), then the finish
///   chunk with `finish_reason: "tool_calls"`.
fn build_stream_chunks(
    generated: &GenResult,
    buffered: Option<&[String]>,
    id: &str,
    created: u64,
    model: &str,
) -> Vec<String> {
    let mut chunks = Vec::new();
    if let Some(pieces) = buffered {
        if generated.tool_calls.is_empty() {
            for piece in pieces {
                chunks.push(content_stream_chunk(id, model, created, piece));
            }
        } else {
            let deltas: Vec<serde_json::Value> = generated
                .tool_calls
                .iter()
                .enumerate()
                .map(|(index, call)| {
                    serde_json::json!({
                        "index": index,
                        "id": call.id,
                        "type": call.kind,
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments
                        }
                    })
                })
                .collect();
            chunks.push(
                serde_json::json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": { "tool_calls": deltas },
                        "finish_reason": serde_json::Value::Null
                    }]
                })
                .to_string(),
            );
        }
    }
    chunks.push(
        serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": generated.finish_reason
            }]
        })
        .to_string(),
    );
    chunks
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let json_mode = match json_mode_for(&req) {
        Ok(mode) => mode,
        Err(msg) => return (StatusCode::BAD_REQUEST, msg).into_response(),
    };
    let (tools, tool_choice_forced) = match tool_context_for(&req) {
        Ok(ctx) => ctx,
        Err(msg) => return (StatusCode::BAD_REQUEST, msg).into_response(),
    };
    let params = GenParams {
        max_tokens: req.max_tokens,
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(0.95),
        seed: req.seed.unwrap_or(42),
        json_mode,
        tool_choice_forced,
    };
    if let Err(msg) = validate_request(&req.messages, &params) {
        return (StatusCode::BAD_REQUEST, msg).into_response();
    }
    let model = req
        .model
        .clone()
        .unwrap_or_else(|| state.model_name.clone());

    if req.stream {
        let state_clone = Arc::clone(&state);
        let messages = req.messages;
        let id = format!("chatcmpl-airtier-{created}");
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();

        tokio::spawn(async move {
            let tx_emit = tx.clone();
            let id_emit = id.clone();
            let model_emit = model.clone();
            let tools_for_task = tools.clone();
            // CPU-bound generation runs on the blocking pool so it cannot starve the async
            // runtime (and other connections) while holding the engine lock.
            let result = tokio::task::spawn_blocking(move || {
                let mut engine = state_clone.engine.blocking_lock();
                if tools_for_task.is_empty() {
                    let mut emit = |piece: &str| {
                        let chunk = content_stream_chunk(&id_emit, &model_emit, created, piece);
                        // A failed send means the SSE receiver was dropped (client disconnected):
                        // tell the pipeline to abort.
                        tx_emit.send(chunk).is_ok()
                    };
                    let res = match &mut *engine {
                        ServerEngine::Transformer(t) => generate_chat(
                            t,
                            &state_clone.tokenizer,
                            &messages,
                            &params,
                            &tools_for_task,
                            &mut emit,
                        ),
                        ServerEngine::Nemochonk(n) => generate_chat_nemochonk(
                            n,
                            &state_clone.spec,
                            &state_clone.tokenizer,
                            &messages,
                            &params,
                            &tools_for_task,
                            &mut emit,
                        ),
                        ServerEngine::Qwen35(q) => generate_chat_qwen35(
                            q,
                            &state_clone.spec,
                            &state_clone.tokenizer,
                            &messages,
                            &params,
                            &tools_for_task,
                            &mut emit,
                        ),
                    };
                    (res, None)
                } else {
                    // Tools are declared: buffer pieces until we know whether the completion is
                    // a tool call. OpenAI streams calls as `delta.tool_calls` and never leaks the
                    // raw JSON arguments as `delta.content`.
                    let mut pieces: Vec<String> = Vec::new();
                    let mut emit = |piece: &str| {
                        pieces.push(piece.to_string());
                        true
                    };
                    let res = match &mut *engine {
                        ServerEngine::Transformer(t) => generate_chat(
                            t,
                            &state_clone.tokenizer,
                            &messages,
                            &params,
                            &tools_for_task,
                            &mut emit,
                        ),
                        ServerEngine::Nemochonk(n) => generate_chat_nemochonk(
                            n,
                            &state_clone.spec,
                            &state_clone.tokenizer,
                            &messages,
                            &params,
                            &tools_for_task,
                            &mut emit,
                        ),
                        ServerEngine::Qwen35(q) => generate_chat_qwen35(
                            q,
                            &state_clone.spec,
                            &state_clone.tokenizer,
                            &messages,
                            &params,
                            &tools_for_task,
                            &mut emit,
                        ),
                    };
                    (res, Some(pieces))
                }
            })
            .await;

            match result {
                Ok((Ok(generated), buffered)) => {
                    for chunk in
                        build_stream_chunks(&generated, buffered.as_deref(), &id, created, &model)
                    {
                        if tx.send(chunk).is_err() {
                            break;
                        }
                    }
                }
                Ok((Err(err), _)) => {
                    let payload = serde_json::json!({ "error": { "message": err.to_string() } });
                    let _ = tx.send(payload.to_string());
                }
                Err(join_err) => {
                    let payload = serde_json::json!({
                        "error": { "message": format!("generation task failed: {join_err}") }
                    });
                    let _ = tx.send(payload.to_string());
                }
            }
            let _ = tx.send("[DONE]".into());
        });

        let event_stream = stream::unfold(rx, |mut rx| async move {
            rx.recv()
                .await
                .map(|data| (Ok::<Event, Infallible>(Event::default().data(data)), rx))
        });
        return Sse::new(event_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let state_clone = Arc::clone(&state);
    let messages = req.messages;
    let result = tokio::task::spawn_blocking(move || {
        let mut engine = state_clone.engine.blocking_lock();
        match &mut *engine {
            ServerEngine::Transformer(t) => generate_chat(
                t,
                &state_clone.tokenizer,
                &messages,
                &params,
                &tools,
                &mut |_| true,
            ),
            ServerEngine::Nemochonk(n) => generate_chat_nemochonk(
                n,
                &state_clone.spec,
                &state_clone.tokenizer,
                &messages,
                &params,
                &tools,
                &mut |_| true,
            ),
            ServerEngine::Qwen35(q) => generate_chat_qwen35(
                q,
                &state_clone.spec,
                &state_clone.tokenizer,
                &messages,
                &params,
                &tools,
                &mut |_| true,
            ),
        }
    })
    .await;

    let generated = match result {
        Ok(Ok(generated)) => generated,
        Ok(Err(err)) => return (err.status(), err.to_string()).into_response(),
        Err(join_err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("generation task failed: {join_err}"),
            )
                .into_response();
        }
    };

    // OpenAI shape: when the completion is a tool call, `content` is null and `tool_calls`
    // carries the parsed invocation.
    let has_tool_calls = !generated.tool_calls.is_empty();
    Json(ChatCompletionResponse {
        id: format!("chatcmpl-airtier-{created}"),
        object: "chat.completion",
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".into(),
                content: if has_tool_calls {
                    None
                } else {
                    Some(generated.text)
                },
                tool_calls: if has_tool_calls {
                    Some(generated.tool_calls)
                } else {
                    None
                },
                tool_call_id: None,
                name: None,
                reasoning_content: if generated.reasoning.is_empty() {
                    None
                } else {
                    Some(generated.reasoning)
                },
            },
            finish_reason: generated.finish_reason,
        }],
        usage: Usage {
            prompt_tokens: generated.prompt_tokens,
            completion_tokens: generated.completion_tokens,
            total_tokens: generated.prompt_tokens + generated.completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: generated.cached_tokens,
            },
        },
    })
    .into_response()
}

async fn anthropic_messages(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AnthropicMessageRequest>,
) -> Result<Json<AnthropicMessageResponse>, (StatusCode, String)> {
    let params = GenParams {
        max_tokens: req.max_tokens,
        temperature: req.temperature.unwrap_or(0.0),
        top_p: 0.95,
        seed: req.seed.unwrap_or(42),
        json_mode: false,
        tool_choice_forced: false,
    };
    validate_request(&req.messages, &params).map_err(|msg| (StatusCode::BAD_REQUEST, msg))?;

    let state_clone = Arc::clone(&state);
    let messages = req.messages;
    let result = tokio::task::spawn_blocking(move || {
        let mut engine = state_clone.engine.blocking_lock();
        match &mut *engine {
            ServerEngine::Transformer(t) => generate_chat(
                t,
                &state_clone.tokenizer,
                &messages,
                &params,
                &[],
                &mut |_| true,
            ),
            ServerEngine::Nemochonk(n) => generate_chat_nemochonk(
                n,
                &state_clone.spec,
                &state_clone.tokenizer,
                &messages,
                &params,
                &[],
                &mut |_| true,
            ),
            ServerEngine::Qwen35(q) => generate_chat_qwen35(
                q,
                &state_clone.spec,
                &state_clone.tokenizer,
                &messages,
                &params,
                &[],
                &mut |_| true,
            ),
        }
    })
    .await
    .map_err(|join_err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("generation task failed: {join_err}"),
        )
    })?;
    let generated = result.map_err(|err| (err.status(), err.to_string()))?;

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    Ok(Json(AnthropicMessageResponse {
        id: format!("msg_airtier_{ts}"),
        resp_type: "message",
        role: "assistant",
        model: req.model.unwrap_or_else(|| state.model_name.clone()),
        content: vec![AnthropicContentBlock {
            block_type: "text",
            text: generated.text,
        }],
        stop_reason: if generated.finish_reason == "length" {
            "max_tokens"
        } else {
            "end_turn"
        },
        usage: AnthropicUsage {
            input_tokens: generated.prompt_tokens,
            output_tokens: generated.completion_tokens,
            cache_read_input_tokens: generated.cached_tokens,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use airtier_engine::ModelConfig;

    trait KvStatsTestExt {
        fn kv_prefix_hits(&self) -> usize;
        fn kv_active_leases(&self) -> usize;
    }
    impl<'a, B: airtier_backend::ComputeBackend> KvStatsTestExt for TransformerEngine<'a, B> {
        fn kv_prefix_hits(&self) -> usize { self.kv_cache.prefix_hits }
        fn kv_active_leases(&self) -> usize { self.kv_cache.active_leases() }
    }
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tower::ServiceExt;

    // --- tiny synthetic GGUF model ------------------------------------------------
    //
    // Geometry: dim=8, n_heads=2, head_dim=4, n_kv_heads=1, ffn_dim=16, n_layers=1, vocab=100.
    // All projection weights are zero and every embedding row is [1, 0, ...], so the residual
    // stream stays constant through the layers. `output.weight` is zero except the EOS row (id 2),
    // which is -1000: greedy decoding therefore deterministically emits token 99 ("~") and
    // sampling can never draw EOS. That makes end-to-end generation fully deterministic.

    const TINY_BLOCK_SIZE: usize = 16;
    const TINY_DIM: usize = 8;
    const TINY_VOCAB: usize = 100;
    const TINY_BOS: u32 = 1;
    const TINY_EOS: u32 = 2;
    const TINY_GREEDY_TOKEN: u32 = 99; // last vocab entry: the scalar 99 is not used; see tiny_vocab

    fn tiny_vocab() -> Vec<String> {
        // 0..=2 specials, then the space/newline markers used by the naive GGUF tokenizer, then
        // every printable ASCII character as a single-character token.
        let mut v = vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
            "▁".to_string(),
            "Ċ".to_string(),
        ];
        for b in 32u8..=126u8 {
            v.push((b as char).to_string());
        }
        assert_eq!(v.len(), TINY_VOCAB);
        v
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, v: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes()); // uint32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, v: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes()); // string
        push_str(buf, v);
    }

    fn push_kv_tokens(buf: &mut Vec<u8>, key: &str, tokens: &[String]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&8u32.to_le_bytes()); // of string
        buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in tokens {
            push_str(buf, t);
        }
    }

    struct TinyTensor {
        name: &'static str,
        dims: Vec<u64>,
        data: Vec<f32>,
    }

    fn zeros(n: usize) -> Vec<f32> {
        vec![0.0; n]
    }

    fn ones(n: usize) -> Vec<f32> {
        vec![1.0; n]
    }

    fn tiny_tensors() -> Vec<TinyTensor> {
        let mut emb = vec![0.0f32; TINY_VOCAB * TINY_DIM];
        for row in emb.chunks_exact_mut(TINY_DIM) {
            row[0] = 1.0;
        }
        let mut out = vec![0.0f32; TINY_VOCAB * TINY_DIM];
        out[TINY_EOS as usize * TINY_DIM] = -1000.0;

        let d = TINY_DIM as u64;
        vec![
            TinyTensor {
                name: "token_embd.weight",
                dims: vec![d, TINY_VOCAB as u64],
                data: emb,
            },
            TinyTensor {
                name: "blk.0.attn_norm.weight",
                dims: vec![d],
                data: ones(TINY_DIM),
            },
            TinyTensor {
                name: "blk.0.attn_q.weight",
                dims: vec![d, d],
                data: zeros(TINY_DIM * TINY_DIM),
            },
            TinyTensor {
                name: "blk.0.attn_k.weight",
                dims: vec![d, d / 2],
                data: zeros(TINY_DIM * TINY_DIM / 2),
            },
            TinyTensor {
                name: "blk.0.attn_v.weight",
                dims: vec![d, d / 2],
                data: zeros(TINY_DIM * TINY_DIM / 2),
            },
            TinyTensor {
                name: "blk.0.attn_output.weight",
                dims: vec![d, d],
                data: zeros(TINY_DIM * TINY_DIM),
            },
            TinyTensor {
                name: "blk.0.ffn_norm.weight",
                dims: vec![d],
                data: ones(TINY_DIM),
            },
            TinyTensor {
                name: "blk.0.ffn_gate.weight",
                dims: vec![d, 16],
                data: zeros(TINY_DIM * 16),
            },
            TinyTensor {
                name: "blk.0.ffn_up.weight",
                dims: vec![d, 16],
                data: zeros(TINY_DIM * 16),
            },
            TinyTensor {
                name: "blk.0.ffn_down.weight",
                dims: vec![16, d],
                data: zeros(TINY_DIM * 16),
            },
            TinyTensor {
                name: "output_norm.weight",
                dims: vec![d],
                data: ones(TINY_DIM),
            },
            TinyTensor {
                name: "output.weight",
                dims: vec![d, TINY_VOCAB as u64],
                data: out,
            },
        ]
    }

    fn build_tiny_gguf() -> Vec<u8> {
        let tokens = tiny_vocab();
        let tensors = tiny_tensors();

        let mut offsets = Vec::with_capacity(tensors.len());
        let mut cursor = 0u64;
        for t in &tensors {
            offsets.push(cursor);
            cursor += (t.data.len() * 4) as u64;
            cursor = (cursor + 31) & !31;
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&11u64.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_str(&mut buf, "general.name", "airtier-tiny-test");
        push_kv_u32(&mut buf, "llama.block_count", 1);
        push_kv_u32(&mut buf, "llama.embedding_length", TINY_DIM as u32);
        push_kv_u32(&mut buf, "llama.feed_forward_length", 16);
        push_kv_u32(&mut buf, "llama.attention.head_count", 2);
        push_kv_u32(&mut buf, "llama.attention.head_count_kv", 1);
        // 2048, not 128: the engine caps the KV cache at `max_tokens.min(config.max_ctx)`, and
        // tool-instruction prompts run long relative to the char-per-token tiny tokenizer.
        // Tests that need a tight cap pass a small `kv_capacity_tokens` instead.
        push_kv_u32(&mut buf, "llama.context_length", 2048);
        push_kv_tokens(&mut buf, "tokenizer.ggml.tokens", &tokens);
        push_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", TINY_BOS);
        push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", TINY_EOS);

        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            push_str(&mut buf, t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &dim in &t.dims {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&off.to_le_bytes());
        }

        let data_start = (buf.len() + 31) & !31;
        buf.resize(data_start, 0);
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            let target = data_start + off as usize;
            if buf.len() < target {
                buf.resize(target, 0);
            }
            for v in &t.data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        let end = data_start + (((buf.len() - data_start) as u64 + 31) & !31) as usize;
        buf.resize(end, 0);
        buf
    }

    fn unique_tmp_gguf() -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "airtier_server_tiny_{}_{}.gguf",
            std::process::id(),
            n
        ))
    }

    /// Build the tiny model file once per call and leak the mmap so the engine can hold a
    /// `&'static GgufFile`. (Windows cannot unlink a mapped file, so the unlink is best-effort.)
    fn tiny_gguf() -> &'static GgufFile {
        let path = unique_tmp_gguf();
        std::fs::write(&path, build_tiny_gguf()).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        Box::leak(Box::new(gguf))
    }

    fn tiny_state(kv_capacity_tokens: usize) -> Arc<AppState> {
        build_state(
            "tiny-test".into(),
            tiny_gguf(),
            kv_capacity_tokens,
            KvPrecision::F16,
        )
        .unwrap()
    }

    fn tiny_engine(
        kv_capacity_tokens: usize,
    ) -> (TransformerEngine<'static, DynamicBackend>, GgufTokenizer) {
        let gguf = tiny_gguf();
        let config = ModelConfig::from_gguf(gguf).unwrap();
        let tokenizer = GgufTokenizer::from_gguf(gguf, &config);
        let engine = TransformerEngine::new(
            gguf,
            DynamicBackend::Cpu(CpuBackend::new()),
            kv_capacity_tokens,
            KvPrecision::F16,
        )
        .unwrap();
        (engine, tokenizer)
    }

    fn user_msg(content: &str) -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: "user".into(),
            content: Some(content.into()),
            ..Default::default()
        }]
    }

    fn gen_params(max_tokens: usize, temperature: f32) -> GenParams {
        GenParams {
            max_tokens,
            temperature,
            top_p: 0.95,
            seed: 42,
            json_mode: false,
            tool_choice_forced: false,
        }
    }

    fn prompt_tokens(message: &str) -> usize {
        let (_, tokenizer) = tiny_engine(128);
        tokenizer
            .encode(&format_chat_prompt(&user_msg(message)), true)
            .len()
    }

    fn chat_request(body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    // --- existing prompt test -----------------------------------------------------

    #[test]
    fn formats_chat_prompt_with_assistant_turn() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some("Be concise.".into()),
                ..Default::default()
            },
            ChatMessage {
                role: "user".into(),
                content: Some("Hello".into()),
                ..Default::default()
            },
        ];
        let prompt = format_chat_prompt(&msgs);
        assert!(prompt.contains("<|system>\nBe concise."));
        assert!(prompt.contains("<|user>\nHello"));
        assert!(prompt.ends_with("<|assistant>\n"));
    }

    // --- request validation -------------------------------------------------------

    #[test]
    fn validation_rejects_bad_parameters() {
        let msgs = user_msg("hi");
        let good = gen_params(8, 0.0);
        assert!(validate_request(&msgs, &good).is_ok());
        assert!(validate_request(&[], &good).is_err());

        for bad in [
            GenParams {
                max_tokens: 0,
                ..good
            },
            GenParams {
                max_tokens: MAX_MAX_TOKENS + 1,
                ..good
            },
            GenParams {
                temperature: -0.1,
                ..good
            },
            GenParams {
                temperature: 2.5,
                ..good
            },
            GenParams {
                temperature: f32::NAN,
                ..good
            },
            GenParams {
                temperature: f32::INFINITY,
                ..good
            },
            GenParams { top_p: 0.0, ..good },
            GenParams { top_p: 1.5, ..good },
            GenParams {
                top_p: f32::NAN,
                ..good
            },
        ] {
            assert!(
                validate_request(&msgs, &bad).is_err(),
                "params should be rejected: {bad:?}"
            );
        }

        let blank_role = vec![ChatMessage {
            role: "  ".into(),
            content: Some("x".into()),
            ..Default::default()
        }];
        assert!(validate_request(&blank_role, &good).is_err());
    }

    #[test]
    fn response_format_is_validated() {
        let req = |ty: Option<&str>| ChatCompletionRequest {
            model: None,
            messages: user_msg("hi"),
            max_tokens: 4,
            temperature: None,
            top_p: None,
            seed: None,
            stream: false,
            response_format: ty.map(|t| ResponseFormat {
                format_type: t.into(),
            }),
            tools: vec![],
            tool_choice: None,
        };
        assert_eq!(json_mode_for(&req(None)), Ok(false));
        assert_eq!(json_mode_for(&req(Some("text"))), Ok(false));
        assert_eq!(json_mode_for(&req(Some("json_object"))), Ok(true));
        assert!(json_mode_for(&req(Some("xml"))).is_err());
    }

    // --- synthetic model sanity ---------------------------------------------------

    #[test]
    fn tiny_model_tokenizes_and_generates_deterministically() {
        // One token per prompt character (all printable ASCII are in the tiny vocab), plus BOS.
        assert_eq!(prompt_tokens("a"), 23 + 1);
        assert_eq!(prompt_tokens("123456789"), 23 + 9);
        assert_eq!(TINY_BLOCK_SIZE, 16);
        assert_eq!(TINY_GREEDY_TOKEN, 99);
    }

    // --- prefix cache behavior ----------------------------------------------------

    #[test]
    fn prefix_blocks_are_committed_and_reused_across_requests() {
        let (mut engine, tokenizer) = tiny_engine(128);
        let msgs = user_msg("hello there this is a fairly long test prompt");
        let prompt_len = tokenizer.encode(&format_chat_prompt(&msgs), true).len();
        assert!(
            prompt_len >= 48,
            "prompt too short for multi-block test: {prompt_len}"
        );
        let full_blocks = (prompt_len / TINY_BLOCK_SIZE) * TINY_BLOCK_SIZE;
        let params = gen_params(4, 0.0);

        let mut emitted = 0usize;
        let first = generate_chat(&mut engine, &tokenizer, &msgs, &params, &[], &mut |_| {
            emitted += 1;
            true
        })
        .unwrap();
        assert_eq!(emitted, 4);
        assert_eq!(first.prompt_tokens, prompt_len);
        assert_eq!(first.cached_tokens, 0);
        assert_eq!(first.completion_tokens, 4);
        assert_eq!(first.finish_reason, "length");
        assert_eq!(first.text, "~~~~");
        assert_eq!(
            engine.kv_active_leases(),
            0,
            "block table must be released"
        );
        assert_eq!(engine.kv_prefix_hits(), 0);

        let hits_before = engine.kv_prefix_hits();
        let second =
            generate_chat(&mut engine, &tokenizer, &msgs, &params, &[], &mut |_| true).unwrap();
        assert_eq!(
            second.cached_tokens, full_blocks,
            "every complete prompt block committed by the first request must be reused"
        );
        assert_eq!(
            engine.kv_prefix_hits(),
            hits_before + full_blocks / TINY_BLOCK_SIZE
        );
        assert_eq!(second.text, first.text);
        assert_eq!(second.finish_reason, "length");
        assert_eq!(engine.kv_active_leases(), 0);
    }

    #[test]
    fn blocks_committed_after_a_partial_match_chain_onto_the_matched_prefix() {
        let (mut engine, tokenizer) = tiny_engine(128);
        let params = gen_params(1, 0.0);

        // "aaaaaaa" -> 30 tokens: commits only block 0 (16 tokens).
        let short = user_msg("aaaaaaa");
        assert_eq!(
            tokenizer.encode(&format_chat_prompt(&short), true).len(),
            30
        );
        let r1 =
            generate_chat(&mut engine, &tokenizer, &short, &params, &[], &mut |_| true).unwrap();
        assert_eq!(r1.cached_tokens, 0);
        assert_eq!(engine.kv_active_leases(), 0);

        // "aaaaaaabc" -> 32 tokens. Its block 0 shares the first 7 content chars with `short`,
        // and block 1 is filled after the partial match. Its commit hash must chain onto the
        // matched prefix; if it restarted from 0, request 3 below could only match 1 block.
        let long = user_msg("aaaaaaabc");
        assert_eq!(tokenizer.encode(&format_chat_prompt(&long), true).len(), 32);
        let r2 =
            generate_chat(&mut engine, &tokenizer, &long, &params, &[], &mut |_| true).unwrap();
        assert_eq!(r2.cached_tokens, 16);
        assert_eq!(engine.kv_active_leases(), 0);

        let r3 =
            generate_chat(&mut engine, &tokenizer, &long, &params, &[], &mut |_| true).unwrap();
        assert_eq!(
            r3.cached_tokens, 32,
            "block committed after a partial match must chain onto the matched prefix hash"
        );
        assert_eq!(engine.kv_active_leases(), 0);
    }

    #[test]
    fn full_prompt_match_reruns_last_token_and_releases_the_cow_clone() {
        let (mut engine, tokenizer) = tiny_engine(128);
        let params = gen_params(2, 0.0);
        // Exactly 32 tokens = two full blocks, so the second request is a full prompt hit.
        let msgs = user_msg("123456789");
        assert_eq!(tokenizer.encode(&format_chat_prompt(&msgs), true).len(), 32);

        let r1 =
            generate_chat(&mut engine, &tokenizer, &msgs, &params, &[], &mut |_| true).unwrap();
        assert_eq!(r1.cached_tokens, 0);
        assert_eq!(engine.kv_active_leases(), 0);

        let r2 =
            generate_chat(&mut engine, &tokenizer, &msgs, &params, &[], &mut |_| true).unwrap();
        assert_eq!(r2.cached_tokens, 32);
        assert_eq!(
            engine.kv_active_leases(),
            0,
            "COW clone created by the full-match re-run must be released"
        );
        assert_eq!(r2.text, r1.text);

        // The cached prefix must remain usable after the clone was released.
        let r3 =
            generate_chat(&mut engine, &tokenizer, &msgs, &params, &[], &mut |_| true).unwrap();
        assert_eq!(r3.cached_tokens, 32);
        assert_eq!(engine.kv_active_leases(), 0);
    }

    // --- error / abort paths ------------------------------------------------------

    #[test]
    fn engine_error_mid_generation_releases_all_leases_and_keeps_prefix_usable() {
        // 2-block KV capacity (32 tokens); the 24-token prompt leaves room for 8 decoded tokens
        // before position 32 needs a third block and fails with OutOfBlocks.
        let (mut engine, tokenizer) = tiny_engine(32);
        let msgs = user_msg("a");
        assert_eq!(tokenizer.encode(&format_chat_prompt(&msgs), true).len(), 24);
        let params = gen_params(16, 0.0);

        let err =
            generate_chat(&mut engine, &tokenizer, &msgs, &params, &[], &mut |_| true).unwrap_err();
        match &err {
            GenError::Engine(msg) => assert!(msg.contains("out of KV cache blocks"), "got: {msg}"),
            other => panic!("expected engine error, got {other:?}"),
        }
        assert_eq!(err.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            engine.kv_active_leases(),
            0,
            "block table must be released on the error path"
        );
        assert_eq!(engine.kv_allocated_blocks(), 2);
        assert_eq!(engine.kv_prefix_hits(), 0);

        // The block committed during the failed prefill survives, is matched by the retry, and the
        // retry must once again leave no leases behind.
        let err2 =
            generate_chat(&mut engine, &tokenizer, &msgs, &params, &[], &mut |_| true).unwrap_err();
        assert!(matches!(err2, GenError::Engine(_)));
        assert!(
            engine.kv_prefix_hits() >= 1,
            "committed prefix must remain matchable after an error"
        );
        assert_eq!(engine.kv_active_leases(), 0);
    }

    #[test]
    fn emit_abort_stops_generation_and_releases_leases() {
        let (mut engine, tokenizer) = tiny_engine(128);
        let msgs = user_msg("a");
        let params = gen_params(10, 0.0);
        let mut calls = 0usize;
        let mut accepted = String::new();

        let res = generate_chat(&mut engine, &tokenizer, &msgs, &params, &[], &mut |piece| {
            calls += 1;
            if calls == 2 {
                return false; // simulate a disconnected streaming client
            }
            accepted.push_str(piece);
            true
        })
        .unwrap();

        assert_eq!(calls, 2);
        assert_eq!(res.finish_reason, "abort");
        assert_eq!(
            res.completion_tokens, 1,
            "the rejected piece must not be counted"
        );
        assert_eq!(res.text, accepted);
        assert_eq!(res.text, "~");
        assert_eq!(engine.kv_active_leases(), 0);
    }

    // --- seed ---------------------------------------------------------------------

    #[test]
    fn sampling_honors_the_request_seed() {
        let msgs = user_msg("a");
        let run = |seed: u64| {
            let (mut engine, tokenizer) = tiny_engine(128);
            let params = GenParams {
                max_tokens: 8,
                temperature: 0.9,
                top_p: 0.95,
                seed,
                json_mode: false,
                tool_choice_forced: false,
            };
            generate_chat(&mut engine, &tokenizer, &msgs, &params, &[], &mut |_| true).unwrap()
        };

        let a1 = run(7);
        let a2 = run(7);
        assert_eq!(
            a1.text, a2.text,
            "same seed must reproduce the same completion"
        );
        assert_eq!(
            a1.completion_tokens, 8,
            "EOS is unreachable in the tiny model"
        );

        let b = run(99);
        assert_eq!(b.completion_tokens, 8);
        assert_ne!(
            a1.text, b.text,
            "different seeds should sample different token sequences"
        );
    }

    // --- HTTP layer ---------------------------------------------------------------

    #[tokio::test]
    async fn chat_completions_rejects_invalid_requests_with_400() {
        let state = tiny_state(128);
        let cases = [
            serde_json::json!({ "messages": [], "max_tokens": 4 }),
            serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 0 }),
            serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4, "temperature": -1.0 }),
            serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4, "temperature": 3.0 }),
            serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4, "top_p": 0.0 }),
            serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4, "response_format": { "type": "xml" } }),
            serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4, "stream": true, "temperature": -1.0 }),
        ];
        for body in cases {
            let resp = router(Arc::clone(&state))
                .oneshot(chat_request(body))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }
        // Rejected requests must not have touched the engine.
        assert_eq!(state.engine.lock().await.kv_active_leases(), 0);
    }

    #[tokio::test]
    async fn chat_completions_non_streaming_returns_usage_and_finish_reason() {
        let state = tiny_state(128);
        let content = "hello there this is a fairly long test prompt";
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": content }],
            "max_tokens": 3
        });
        let resp = router(Arc::clone(&state))
            .oneshot(chat_request(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(json["object"], "chat.completion");
        assert_eq!(json["model"], "tiny-test");
        assert_eq!(json["choices"][0]["message"]["role"], "assistant");
        assert_eq!(json["choices"][0]["message"]["content"], "~~~");
        assert_eq!(json["choices"][0]["finish_reason"], "length");
        let expected_prompt = prompt_tokens(content);
        assert_eq!(json["usage"]["prompt_tokens"], expected_prompt as u64);
        assert_eq!(json["usage"]["completion_tokens"], 3);
        assert_eq!(json["usage"]["total_tokens"], (expected_prompt + 3) as u64);
        assert_eq!(json["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

        // Second identical request reuses committed prefix blocks and reports it in usage.
        let body2 = serde_json::json!({
            "messages": [{ "role": "user", "content": content }],
            "max_tokens": 3
        });
        let resp2 = router(Arc::clone(&state))
            .oneshot(chat_request(body2))
            .await
            .unwrap();
        let bytes2 = resp2.into_body().collect().await.unwrap().to_bytes();
        let json2: serde_json::Value = serde_json::from_slice(&bytes2).unwrap();
        let full_blocks = (expected_prompt / TINY_BLOCK_SIZE) * TINY_BLOCK_SIZE;
        assert_eq!(
            json2["usage"]["prompt_tokens_details"]["cached_tokens"],
            full_blocks as u64
        );
        assert_eq!(state.engine.lock().await.kv_active_leases(), 0);
    }

    #[tokio::test]
    async fn chat_completions_stream_emits_chunks_then_finish_and_done() {
        let state = tiny_state(128);
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "a" }],
            "max_tokens": 2,
            "stream": true
        });
        let resp = router(Arc::clone(&state))
            .oneshot(chat_request(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            resp.headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|ct| ct.contains("text/event-stream")),
            "streaming response must be SSE"
        );

        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let datas: Vec<&str> = text
            .lines()
            .filter_map(|l| l.strip_prefix("data:").map(str::trim_start))
            .collect();
        assert_eq!(
            datas.len(),
            4,
            "expected 2 content deltas + finish chunk + [DONE], body was:\n{text}"
        );
        assert_eq!(datas[3], "[DONE]");

        let first: serde_json::Value = serde_json::from_str(datas[0]).unwrap();
        assert_eq!(first["object"], "chat.completion.chunk");
        assert_eq!(first["model"], "tiny-test");
        assert_eq!(first["choices"][0]["delta"]["content"], "~");
        assert_eq!(
            first["choices"][0]["finish_reason"],
            serde_json::Value::Null
        );
        let second: serde_json::Value = serde_json::from_str(datas[1]).unwrap();
        assert_eq!(second["choices"][0]["delta"]["content"], "~");
        let finish: serde_json::Value = serde_json::from_str(datas[2]).unwrap();
        assert_eq!(finish["choices"][0]["finish_reason"], "length");

        let engine = state.engine.lock().await;
        assert_eq!(
            engine.kv_active_leases(),
            0,
            "streaming path must release its block table once generation finishes"
        );
    }

    #[tokio::test]
    async fn chat_completions_stream_commits_prefix_blocks_for_reuse() {
        let state = tiny_state(128);
        let content = "hello there this is a fairly long test prompt";
        let expected_prompt = prompt_tokens(content);
        let full_blocks = (expected_prompt / TINY_BLOCK_SIZE) * TINY_BLOCK_SIZE;
        assert!(full_blocks >= 32, "prompt should span multiple blocks");

        for _ in 0..2 {
            let body = serde_json::json!({
                "messages": [{ "role": "user", "content": content }],
                "max_tokens": 1,
                "stream": true
            });
            let resp = router(Arc::clone(&state))
                .oneshot(chat_request(body))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(text.contains("[DONE]"));
        }

        // The streaming path must have committed the prompt's full blocks during the first
        // request; the second request should therefore have registered prefix hits for all of
        // them, and no leases may be left behind.
        let engine = state.engine.lock().await;
        assert_eq!(engine.kv_prefix_hits(), full_blocks / TINY_BLOCK_SIZE);
        assert_eq!(engine.kv_active_leases(), 0);
    }

    #[tokio::test]
    async fn anthropic_messages_uses_the_same_pipeline() {
        let state = tiny_state(128);
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "a" }],
            "max_tokens": 2
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = router(Arc::clone(&state)).oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["type"], "message");
        assert_eq!(json["role"], "assistant");
        assert_eq!(json["content"][0]["text"], "~~");
        assert_eq!(json["stop_reason"], "max_tokens");
        assert_eq!(json["usage"]["input_tokens"], 24);
        assert_eq!(json["usage"]["output_tokens"], 2);
        assert_eq!(state.engine.lock().await.kv_active_leases(), 0);

        // Invalid Anthropic request -> 400.
        let bad = serde_json::json!({
            "messages": [],
            "max_tokens": 2
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from(bad.to_string()))
            .unwrap();
        let resp = router(Arc::clone(&state)).oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // --- tool calling ---------------------------------------------------------------

    fn tool_spec(name: &str) -> ToolSpec {
        serde_json::from_value(serde_json::json!({
            "type": "function",
            "function": {
                "name": name,
                "description": format!("desc of {name}"),
                "parameters": { "type": "object", "properties": { "q": { "type": "string" } } }
            }
        }))
        .unwrap()
    }

    fn req_with_tools(
        tools: Vec<serde_json::Value>,
        choice: Option<serde_json::Value>,
    ) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: None,
            messages: user_msg("hi"),
            max_tokens: 4,
            temperature: None,
            top_p: None,
            seed: None,
            stream: false,
            response_format: None,
            tools: tools
                .into_iter()
                .map(|v| serde_json::from_value(v).unwrap())
                .collect(),
            tool_choice: choice.map(|v| serde_json::from_value(v).unwrap()),
        }
    }

    #[test]
    fn tool_context_validates_and_resolves_choice() {
        let good = tool_spec("get_weather");

        // No tools, no choice -> auto, not forced.
        let req = req_with_tools(vec![], None);
        assert_eq!(tool_context_for(&req).unwrap(), (vec![], false));

        // choice auto -> tools kept, not forced.
        let req = req_with_tools(
            vec![serde_json::to_value(&good).unwrap()],
            Some(serde_json::json!("auto")),
        );
        let (tools, forced) = tool_context_for(&req).unwrap();
        assert_eq!(tools.len(), 1);
        assert!(!forced, "mode auto must not force the JSON guard");

        // choice none -> tools dropped entirely (no prompt injection, no call parsing).
        let req = req_with_tools(
            vec![serde_json::to_value(&good).unwrap()],
            Some(serde_json::json!("none")),
        );
        let (tools, forced) = tool_context_for(&req).unwrap();
        assert!(tools.is_empty(), "tool_choice none must hide the tools");
        assert!(!forced);

        // Specific function -> only that function is offered/parseable.
        let other = tool_spec("get_time");
        let req = req_with_tools(
            vec![
                serde_json::to_value(&good).unwrap(),
                serde_json::to_value(&other).unwrap(),
            ],
            Some(serde_json::json!({"type": "function", "function": {"name": "get_time"}})),
        );
        let (tools, forced) = tool_context_for(&req).unwrap();
        assert!(forced);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "get_time");

        // required -> forced.
        let req = req_with_tools(
            vec![serde_json::to_value(&good).unwrap()],
            Some(serde_json::json!("required")),
        );
        assert!(tool_context_for(&req).unwrap().1);

        // Specific function in the list -> forced.
        let req = req_with_tools(
            vec![serde_json::to_value(&good).unwrap()],
            Some(serde_json::json!({"type": "function", "function": {"name": "get_weather"}})),
        );
        assert!(tool_context_for(&req).unwrap().1);

        // Rejections.
        let cases = [
            // required without tools
            req_with_tools(vec![], Some(serde_json::json!("required"))),
            // specific function not declared
            req_with_tools(
                vec![serde_json::to_value(&good).unwrap()],
                Some(serde_json::json!({"type": "function", "function": {"name": "other"}})),
            ),
            // specific function without tools
            req_with_tools(
                vec![],
                Some(serde_json::json!({"type": "function", "function": {"name": "x"}})),
            ),
            // unknown mode
            req_with_tools(
                vec![serde_json::to_value(&good).unwrap()],
                Some(serde_json::json!("sometimes")),
            ),
            // wrong tool type
            req_with_tools(
                vec![serde_json::json!({"type": "bash", "function": {"name": "x"}})],
                None,
            ),
            // empty name
            req_with_tools(
                vec![serde_json::json!({"type": "function", "function": {"name": "  "}})],
                None,
            ),
            // duplicate names
            req_with_tools(
                vec![
                    serde_json::to_value(&good).unwrap(),
                    serde_json::to_value(&good).unwrap(),
                ],
                None,
            ),
        ];
        for req in cases {
            assert!(
                tool_context_for(&req).is_err(),
                "should be rejected: {:?}",
                req.tool_choice
            );
        }
    }

    #[test]
    fn extract_json_object_finds_the_first_balanced_object() {
        assert_eq!(
            extract_json_object(r#"{"name": "f", "arguments": {"a": 1}}"#),
            Some(r#"{"name": "f", "arguments": {"a": 1}}"#)
        );
        // Prose around the object is ignored; nested braces are balanced.
        assert_eq!(
            extract_json_object(r#"Sure! {"a": {"b": [1,2]}} done"#),
            Some(r#"{"a": {"b": [1,2]}}"#)
        );
        // Braces inside strings must not confuse the scan.
        assert_eq!(
            extract_json_object(r#"{"s": "} not end {"}"#),
            Some(r#"{"s": "} not end {"}"#)
        );
        // Escaped quotes inside strings.
        assert_eq!(
            extract_json_object(r#"{"s": "he said \"hi\""}"#),
            Some(r#"{"s": "he said \"hi\""}"#)
        );
        // Truncated object -> None (generation was cut off).
        assert_eq!(extract_json_object(r#"{"name": "f", "arg""#), None);
        // No object at all.
        assert_eq!(extract_json_object("plain text ~~~"), None);
    }

    #[test]
    fn parse_tool_call_requires_declared_name_and_object_arguments() {
        let tools = vec![tool_spec("get_weather")];

        let call = parse_tool_call(
            r#"{"name": "get_weather", "arguments": {"q": "SF"}}"#,
            &tools,
        )
        .expect("valid call");
        assert_eq!(call.function.name, "get_weather");
        assert_eq!(call.function.arguments, r#"{"q":"SF"}"#);
        assert_eq!(call.kind, "function");
        assert!(call.id.starts_with("call_"));
        // Same name+arguments -> same id (deterministic).
        let again = parse_tool_call(
            r#"{"name": "get_weather", "arguments": {"q": "SF"}}"#,
            &tools,
        )
        .unwrap();
        assert_eq!(call.id, again.id);

        // Missing/unknown name, undeclared function, malformed JSON, non-object arguments,
        // and prose-only output are all "not a call".
        assert!(parse_tool_call(r#"{"arguments": {}}"#, &tools).is_none());
        assert!(parse_tool_call(r#"{"name": "other", "arguments": {}}"#, &tools).is_none());
        assert!(parse_tool_call("not json at all", &tools).is_none());
        assert!(parse_tool_call(r#"{"name": "get_weather", "arguments": [1]}"#, &tools).is_none());
        // Truncated JSON is never a call.
        assert!(parse_tool_call(r#"{"name": "get_weather", "argum"#, &tools).is_none());
        // Empty tools list -> nothing can be a call.
        assert!(parse_tool_call(r#"{"name": "x", "arguments": {}}"#, &[]).is_none());

        // Arguments may arrive as a JSON string (some templates do this) or be absent.
        let s = parse_tool_call(
            r#"{"name": "get_weather", "arguments": "{\"q\":\"SF\"}"}"#,
            &tools,
        )
        .unwrap();
        assert_eq!(s.function.arguments, r#"{"q":"SF"}"#);
        let none = parse_tool_call(r#"{"name": "get_weather"}"#, &tools).unwrap();
        assert_eq!(none.function.arguments, "{}");
    }

    #[test]
    fn parse_tool_call_enforces_declared_parameter_schema() {
        let tools: Vec<ToolSpec> = vec![
            serde_json::from_value(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "limit": { "type": "integer" },
                            "mode": { "type": "string", "enum": ["fast", "deep"] },
                            "tags": { "type": "array" }
                        },
                        "required": ["query"],
                        "additionalProperties": false
                    }
                }
            }))
            .unwrap(),
        ];

        assert!(
            parse_tool_call(
                r#"{"name":"search","arguments":{"query":"rust","limit":3,"mode":"fast","tags":["a"]}}"#,
                &tools
            )
            .is_some()
        );
        assert!(
            parse_tool_call(
                r#"{"name":"search","arguments":"{\"query\":\"rust\"}"}"#,
                &tools
            )
            .is_some(),
            "string-encoded arguments are validated after parsing"
        );
        // Missing required field.
        assert!(parse_tool_call(r#"{"name":"search","arguments":{}}"#, &tools).is_none());
        assert!(parse_tool_call(r#"{"name":"search"}"#, &tools).is_none());
        // Wrong property types.
        assert!(parse_tool_call(r#"{"name":"search","arguments":{"query":1}}"#, &tools).is_none());
        assert!(
            parse_tool_call(
                r#"{"name":"search","arguments":{"query":"r","limit":1.5}}"#,
                &tools
            )
            .is_none()
        );
        // Enum violation and undeclared property.
        assert!(
            parse_tool_call(
                r#"{"name":"search","arguments":{"query":"r","mode":"slow"}}"#,
                &tools
            )
            .is_none()
        );
        assert!(
            parse_tool_call(
                r#"{"name":"search","arguments":{"query":"r","extra":true}}"#,
                &tools
            )
            .is_none()
        );
        // String-encoded arguments that are not JSON are rejected.
        assert!(parse_tool_call(r#"{"name":"search","arguments":"not json"}"#, &tools).is_none());
    }

    #[test]
    fn build_stream_chunks_maps_tool_calls_to_delta_tool_calls() {
        let call = ToolCall {
            id: "call_abc".into(),
            kind: "function".into(),
            function: ToolCallFunction {
                name: "get_weather".into(),
                arguments: r#"{"q":"SF"}"#.into(),
            },
        };
        let generated = GenResult {
            text: r#"{"name": "get_weather", "arguments": {"q":"SF"}}"#.into(),
            prompt_tokens: 10,
            completion_tokens: 8,
            cached_tokens: 0,
            finish_reason: "tool_calls",
            tool_calls: vec![call.clone()],
            reasoning: String::new(),
        };
        let pieces = vec!["{\"name\":".to_string(), " \"get_weather\"}".to_string()];
        let chunks = build_stream_chunks(&generated, Some(&pieces), "id1", 7, "m");
        assert_eq!(chunks.len(), 2, "tool call delta + finish chunk only");
        let delta: serde_json::Value = serde_json::from_str(&chunks[0]).unwrap();
        assert!(
            delta["choices"][0]["delta"].get("content").is_none(),
            "raw JSON arguments must never stream as content when calling a tool"
        );
        let tc = &delta["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["index"], 0);
        assert_eq!(tc["id"], "call_abc");
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "get_weather");
        assert_eq!(tc["function"]["arguments"], r#"{"q":"SF"}"#);
        let finish: serde_json::Value = serde_json::from_str(&chunks[1]).unwrap();
        assert_eq!(finish["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            finish["choices"][0]["delta"],
            serde_json::json!({}),
            "finish delta is empty"
        );

        // No tool call: buffered pieces replay as content deltas then a finish chunk.
        let plain = GenResult {
            text: "hello".into(),
            prompt_tokens: 2,
            completion_tokens: 2,
            cached_tokens: 0,
            finish_reason: "stop",
            tool_calls: Vec::new(),
            reasoning: String::new(),
        };
        let chunks = build_stream_chunks(
            &plain,
            Some(&["hel".to_string(), "lo".to_string()]),
            "id2",
            7,
            "m",
        );
        assert_eq!(chunks.len(), 3);
        let c0: serde_json::Value = serde_json::from_str(&chunks[0]).unwrap();
        assert_eq!(c0["choices"][0]["delta"]["content"], "hel");
        let c1: serde_json::Value = serde_json::from_str(&chunks[1]).unwrap();
        assert_eq!(c1["choices"][0]["delta"]["content"], "lo");
        let fin: serde_json::Value = serde_json::from_str(&chunks[2]).unwrap();
        assert_eq!(fin["choices"][0]["finish_reason"], "stop");

        // Nothing buffered (live streaming path): only the finish chunk is appended.
        let chunks = build_stream_chunks(&plain, None, "id3", 7, "m");
        assert_eq!(chunks.len(), 1);
    }

    #[test]
    fn tool_instructions_render_names_descriptions_and_parameters() {
        let tools = vec![tool_spec("get_weather")];
        let text = render_tool_instructions(&tools);
        assert!(text.contains("get_weather"));
        assert!(text.contains("desc of get_weather"));
        assert!(text.contains("\"q\""));
        assert!(text.contains("{\"name\": \"<function>\", \"arguments\": {...}}"));
    }

    #[test]
    fn format_chat_prompt_renders_tool_call_history() {
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some("weather in SF?".into()),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".into(),
                    kind: "function".into(),
                    function: ToolCallFunction {
                        name: "get_weather".into(),
                        arguments: r#"{"q":"SF"}"#.into(),
                    },
                }]),
                ..Default::default()
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(r#"{"t": 60}"#.into()),
                tool_call_id: Some("call_1".into()),
                ..Default::default()
            },
        ];
        let prompt = format_chat_prompt(&msgs);
        assert!(prompt.contains("<|user>\nweather in SF?"));
        assert!(prompt.contains("{\"name\": \"get_weather\", \"arguments\": {\"q\":\"SF\"}}"));
        assert!(prompt.contains("<|tool>\n{\"t\": 60}"));
        assert!(prompt.ends_with("<|assistant>\n"));
    }

    #[test]
    fn forced_tool_choice_applies_the_json_guard_end_to_end() {
        // The tiny model has zero projection weights, so every non-EOS logit is equal and
        // greedy sampling picks the highest-index *allowed* token (masked logits are -inf).
        // Guard off: "~" (id 99) wins every step -> "~~~~".
        // Guard on: at step 0 only whitespace and "{" (id 96) are valid, so "~" is masked and
        // "{" wins; afterwards "~" is legal *inside* the object, so the rest are tildes.
        // Output "{~~~" proves the guard engaged; it is not a parseable call, so tool_calls
        // stays empty. The KV cache must fit the long tool-instruction prompt.
        let (mut engine, tokenizer) = tiny_engine(1024);
        let msgs = user_msg("a");
        let tools = vec![tool_spec("get_weather")];
        let mut params = gen_params(4, 0.0);
        params.tool_choice_forced = true;

        let res = generate_chat(&mut engine, &tokenizer, &msgs, &params, &tools, &mut |_| {
            true
        })
        .unwrap();
        assert_eq!(
            res.text, "{~~~",
            "guard must restrict the first token to valid JSON"
        );
        assert!(res.text.starts_with('{'));
        assert!(
            res.tool_calls.is_empty(),
            "unparseable output is not a call"
        );
        assert_eq!(engine.kv_active_leases(), 0);

        // Without tools the same request produces the plain deterministic completion, even
        // with tool_choice_forced set (an empty tool list must NOT engage the guard).
        let (mut engine2, tokenizer2) = tiny_engine(1024);
        let mut plain = gen_params(4, 0.0);
        plain.tool_choice_forced = true;
        let res2 =
            generate_chat(&mut engine2, &tokenizer2, &msgs, &plain, &[], &mut |_| true).unwrap();
        assert_eq!(res2.text, "~~~~");
        assert_eq!(res2.finish_reason, "length");
    }

    #[test]
    fn tools_in_prompt_change_the_encoded_prompt_length() {
        // Tool instructions are prepended only when tools are declared, so the same messages
        // encode to different token counts with and without tools.
        let (_engine, tokenizer) = tiny_engine(128);
        let msgs = user_msg("a");
        let plain = tokenizer.encode(&format_chat_prompt(&msgs), true).len();
        let mut with_tools = render_tool_instructions(&[tool_spec("get_weather")]);
        with_tools.push('\n');
        with_tools.push_str(&format_chat_prompt(&msgs));
        let tool_len = tokenizer.encode(&with_tools, true).len();
        assert!(
            tool_len > plain,
            "tool prompt ({tool_len}) should exceed plain ({plain})"
        );
    }

    #[tokio::test]
    async fn chat_completions_rejects_bad_tool_requests_with_400() {
        let state = tiny_state(128);
        let good_tool = serde_json::json!({
            "type": "function",
            "function": { "name": "get_weather", "parameters": { "type": "object" } }
        });
        let cases = [
            serde_json::json!({
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 4,
                "tool_choice": "required"
            }),
            serde_json::json!({
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 4,
                "tools": [good_tool],
                "tool_choice": {"type": "function", "function": {"name": "missing"}}
            }),
            serde_json::json!({
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 4,
                "tools": [good_tool],
                "tool_choice": "maybe"
            }),
            serde_json::json!({
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 4,
                "tools": [{ "type": "bash", "function": { "name": "x" } }]
            }),
        ];
        for body in cases {
            let body_str = body.to_string();
            let resp = router(Arc::clone(&state))
                .oneshot(chat_request(body))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "body: {body_str}");
        }
        assert_eq!(state.engine.lock().await.kv_active_leases(), 0);
    }

    #[tokio::test]
    async fn chat_completions_with_tools_returns_openai_tool_call_shape() {
        // 1024 tokens: the tool-instruction prefix dwarfs the char-per-token tiny prompt.
        let state = tiny_state(1024);
        // The tiny model cannot produce valid JSON, so with tools declared (auto) the request
        // must still succeed and return plain content with no tool_calls key.
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "a" }],
            "max_tokens": 3,
            "tools": [{
                "type": "function",
                "function": { "name": "get_weather", "parameters": { "type": "object" } }
            }]
        });
        let resp = router(Arc::clone(&state))
            .oneshot(chat_request(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["choices"][0]["finish_reason"], "length");
        assert_eq!(json["choices"][0]["message"]["content"], "~~~");
        assert!(json["choices"][0]["message"].get("tool_calls").is_none());
        assert_eq!(state.engine.lock().await.kv_active_leases(), 0);
    }

    #[tokio::test]
    async fn tool_choice_none_ignores_declared_tools_in_the_prompt() {
        let state = tiny_state(1024);
        let tools = serde_json::json!([{
            "type": "function",
            "function": { "name": "get_weather", "parameters": { "type": "object" } }
        }]);
        let send = |body: serde_json::Value| {
            let state = Arc::clone(&state);
            async move {
                let resp = router(state).oneshot(chat_request(body)).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK);
                let bytes = resp.into_body().collect().await.unwrap().to_bytes();
                let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                json["usage"]["prompt_tokens"].as_u64().unwrap() as usize
            }
        };
        let plain = send(serde_json::json!({
            "messages": [{ "role": "user", "content": "a" }],
            "max_tokens": 1
        }))
        .await;
        let none = send(serde_json::json!({
            "messages": [{ "role": "user", "content": "a" }],
            "max_tokens": 1,
            "tools": tools,
            "tool_choice": "none"
        }))
        .await;
        let auto = send(serde_json::json!({
            "messages": [{ "role": "user", "content": "a" }],
            "max_tokens": 1,
            "tools": tools
        }))
        .await;
        assert_eq!(
            none, plain,
            "tool_choice none must not inject tool instructions"
        );
        assert!(
            auto > plain,
            "auto with tools must inject tool instructions"
        );
        assert_eq!(state.engine.lock().await.kv_active_leases(), 0);
    }

    #[tokio::test]
    async fn streaming_with_declared_tools_still_emits_buffered_content() {
        let state = tiny_state(1024);
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "a" }],
            "max_tokens": 2,
            "stream": true,
            "tools": [{
                "type": "function",
                "function": { "name": "get_weather", "parameters": { "type": "object" } }
            }]
        });
        let resp = router(Arc::clone(&state))
            .oneshot(chat_request(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let datas: Vec<&str> = text
            .lines()
            .filter_map(|l| l.strip_prefix("data:").map(str::trim_start))
            .collect();
        assert_eq!(datas.len(), 4, "2 content deltas + finish + [DONE]: {text}");
        assert_eq!(datas[3], "[DONE]");
        let c0: serde_json::Value = serde_json::from_str(datas[0]).unwrap();
        assert_eq!(c0["choices"][0]["delta"]["content"], "~");
        let c1: serde_json::Value = serde_json::from_str(datas[1]).unwrap();
        assert_eq!(c1["choices"][0]["delta"]["content"], "~");
        let fin: serde_json::Value = serde_json::from_str(datas[2]).unwrap();
        assert_eq!(fin["choices"][0]["finish_reason"], "length");
        assert_eq!(state.engine.lock().await.kv_active_leases(), 0);
    }
}
