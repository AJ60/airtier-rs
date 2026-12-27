use airtier_backend::CpuBackend;
use airtier_engine::{GgufTokenizer, SamplingParams, TransformerEngine, sample_token};
use airtier_format::GgufFile;
use airtier_kv::KvPrecision;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;

pub struct AppState {
    pub model_name: String,
    pub engine: Mutex<TransformerEngine<'static, CpuBackend>>,
    pub tokenizer: GgufTokenizer,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub model: String,
    pub engine: &'static str,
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
}

fn default_max_tokens() -> usize {
    128
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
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
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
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
}

pub fn build_state(
    model_name: String,
    gguf: &'static GgufFile,
    max_tokens: usize,
    kv_precision: KvPrecision,
) -> Result<Arc<AppState>, airtier_engine::EngineError> {
    let engine = TransformerEngine::new(gguf, CpuBackend::new(), max_tokens, kv_precision)?;
    let tokenizer = GgufTokenizer::from_gguf(gguf, &engine.config);
    Ok(Arc::new(AppState {
        model_name,
        engine: Mutex::new(engine),
        tokenizer,
    }))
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
    Json(HealthResponse {
        status: "ok",
        model: state.model_name.clone(),
        engine: "airtier-rs",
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

fn format_chat_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str(&format!("<|{}>\n{}\n", m.role, m.content));
    }
    out.push_str("<|assistant>\n");
    out
}

async fn generate_reply(
    state: &AppState,
    messages: &[ChatMessage],
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
) -> Result<(String, usize, usize), (StatusCode, String)> {
    let prompt = format_chat_prompt(messages);
    let prompt_tokens = state.tokenizer.encode(&prompt, true);
    if prompt_tokens.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty prompt".into()));
    }

    let mut engine = state.engine.lock().await;
    let mut block_table = Vec::new();
    let mut logits = Vec::new();
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        logits = engine
            .forward_token(&mut block_table, tok, pos)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    }

    let params = SamplingParams {
        temperature,
        top_p,
        seed: 42,
    };
    let mut rng = params.seed;
    let mut pos = prompt_tokens.len();
    let mut text = String::new();
    let mut completion_tokens = 0usize;

    for _ in 0..max_tokens {
        let next_tok = sample_token(&logits, params, &mut rng);
        if next_tok == state.tokenizer.eos_token_id {
            break;
        }
        text.push_str(&state.tokenizer.decode_token(next_tok));
        completion_tokens += 1;
        if completion_tokens >= max_tokens {
            break;
        }
        logits = engine
            .forward_token(&mut block_table, next_tok, pos)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        pos += 1;
    }

    // Release sequence KV blocks cleanly.
    for b in block_table {
        engine.kv_cache.release_block(b);
    }

    Ok((text, prompt_tokens.len(), completion_tokens))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Json<ChatCompletionResponse>, (StatusCode, String)> {
    let (reply, prompt_toks, comp_toks) = generate_reply(
        &state,
        &req.messages,
        req.max_tokens,
        req.temperature.unwrap_or(0.0),
        req.top_p.unwrap_or(0.95),
    )
    .await?;

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    Ok(Json(ChatCompletionResponse {
        id: format!("chatcmpl-airtier-{created}"),
        object: "chat.completion",
        created,
        model: req.model.unwrap_or_else(|| state.model_name.clone()),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".into(),
                content: reply,
            },
            finish_reason: "stop",
        }],
        usage: Usage {
            prompt_tokens: prompt_toks,
            completion_tokens: comp_toks,
            total_tokens: prompt_toks + comp_toks,
        },
    }))
}

async fn anthropic_messages(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AnthropicMessageRequest>,
) -> Result<Json<AnthropicMessageResponse>, (StatusCode, String)> {
    let (reply, input_tokens, output_tokens) = generate_reply(
        &state,
        &req.messages,
        req.max_tokens,
        req.temperature.unwrap_or(0.0),
        0.95,
    )
    .await?;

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
            text: reply,
        }],
        stop_reason: "end_turn",
        usage: AnthropicUsage {
            input_tokens,
            output_tokens,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_chat_prompt_with_assistant_turn() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "Be concise.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hello".into(),
            },
        ];
        let prompt = format_chat_prompt(&msgs);
        assert!(prompt.contains("<|system>\nBe concise."));
        assert!(prompt.contains("<|user>\nHello"));
        assert!(prompt.ends_with("<|assistant>\n"));
    }
}
