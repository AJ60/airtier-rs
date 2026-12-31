//! Model-specific chat protocols.
//!
//! Most GGUF models work with the generic `<|role>` template. Models carrying the Meta
//! ATEM-style special tokens (`<|start|>`, `<|message|>`, `<|eot|>`, `<|eom|>` — notably
//! Muse-Glimmer) expect a structured multi-channel protocol instead:
//!
//! ```text
//! <|start|>system<|message|>...<|eot|>
//! <|start|>user<|message|>...<|eot|>
//! <|start|>assistant to=self<|message|>private reasoning<|eom|>
//! <|start|>assistant to=user<|message|>visible answer<|eot|>
//! ```
//!
//! Tool calls use `<atem:function_calls>` blocks addressed to the function name. This module
//! renders prompts in that format, decodes the model's channel stream (hiding `to=self`
//! reasoning from `content`), and parses `<atem:function_calls>` into OpenAI-style calls.

use crate::{
    ChatMessage, ToolCall, ToolCallFunction, ToolSpec, arguments_match_schema, stable_call_id,
};
use airtier_engine::GgufTokenizer;
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    Generic,
    Atem,
    ChatMl,
    MistralV15,
}

/// Decide which chat protocol a model speaks from its vocabulary's special tokens.
pub fn detect_chat_format(tokenizer: &GgufTokenizer) -> ChatFormat {
    let has = |s: &str| tokenizer.token_id(s).is_some();
    if has("<|start|>") && has("<|message|>") && has("<|eot|>") && has("<|eom|>") {
        ChatFormat::Atem
    } else if has("[INST]") && has("[/INST]") && has("[MODEL_SETTINGS]") {
        ChatFormat::MistralV15
    } else if has("<|im_start|>") && has("<|im_end|>") {
        ChatFormat::ChatMl
    } else {
        ChatFormat::Generic
    }
}

/// Render messages in Mistral InstructTokenizerV15 format (used by NemoChonk).
/// Defaults `reasoning_effort` to `"low"` so short prompts answer directly without long think loops.
pub fn render_mistral_v15_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    let mut emitted_settings = false;
    for m in messages {
        match m.role.as_str() {
            "system" => {
                out.push_str("[SYSTEM_PROMPT]");
                if let Some(ref c) = m.content {
                    out.push_str(c);
                }
                out.push_str("[/SYSTEM_PROMPT]");
            }
            "user" => {
                if !emitted_settings {
                    out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\":\"low\"}[/MODEL_SETTINGS]");
                    emitted_settings = true;
                }
                out.push_str("[INST]");
                if let Some(ref c) = m.content {
                    out.push_str(c);
                }
                out.push_str("[/INST]");
            }
            "assistant" => {
                if let Some(ref c) = m.content {
                    out.push_str(c);
                }
                out.push_str("</s>");
            }
            _ => {
                if let Some(ref c) = m.content {
                    out.push_str(c);
                }
            }
        }
    }
    out
}

/// Render messages in ChatML format (`<|im_start|>role\ncontent<|im_end|>\n`).
pub fn render_chatml_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        if let Some(ref c) = m.content {
            out.push_str(c);
        }
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Streaming channel markers of the ATEM protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtemMarker {
    /// `<|start|>`
    Start,
    /// `<|message|>` (ends the routing header, begins the body)
    Message,
    /// `<|eom|>` (end of message, the assistant will continue with another message)
    EndMessage,
    /// `<|eot|>` (end of turn, generation is complete)
    EndTurn,
}

/// Identify an ATEM control token by id.
pub fn atem_marker(tokenizer: &GgufTokenizer, id: u32) -> Option<AtemMarker> {
    if !tokenizer.is_special(id) {
        return None;
    }
    match tokenizer.token_text(id)? {
        "<|start|>" => Some(AtemMarker::Start),
        "<|message|>" => Some(AtemMarker::Message),
        "<|eom|>" => Some(AtemMarker::EndMessage),
        "<|eot|>" => Some(AtemMarker::EndTurn),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Prompt rendering
// ---------------------------------------------------------------------------------------------

fn escape_atem_content(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn escape_atem_header(value: &str) -> String {
    escape_atem_content(value)
        .replace('\r', " ")
        .replace('\n', " ")
}

fn escape_atem_attr(value: &str) -> String {
    escape_atem_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn xml_unescape_attr(value: &str) -> String {
    value
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

fn json_string(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_string())
}

fn render_atem_param_value(value: &Value) -> String {
    match value {
        Value::Bool(true) => "true".to_string(),
        Value::Bool(false) => "false".to_string(),
        Value::Null => "null".to_string(),
        Value::String(s) => escape_atem_content(s),
        other => escape_atem_content(&other.to_string()),
    }
}

fn tool_parameter_schema(tool: &ToolSpec) -> String {
    let Some(params) = tool.function.parameters.as_ref() else {
        return r#"{"type": "object", "properties": {}, "additionalProperties": false}"#
            .to_string();
    };
    let Some(map) = params.as_object() else {
        return params.to_string();
    };
    if map.is_empty() {
        return r#"{"type": "object", "properties": {}, "additionalProperties": false}"#
            .to_string();
    }
    if map.contains_key("additionalProperties") {
        return params.to_string();
    }
    // The training renderer appends `additionalProperties: false` when the schema omits it.
    let text = params.to_string();
    match text.strip_suffix('}') {
        Some(body) => format!("{body}, \"additionalProperties\": false}}"),
        None => text,
    }
}

fn render_atem_tool_defs(tools: &[ToolSpec]) -> String {
    let mut out = String::new();
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");
    out.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for tool in tools {
        let desc = tool.function.description.as_deref().unwrap_or("");
        let schema = tool_parameter_schema(tool);
        out.push_str(&format!(
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            escape_atem_content(&json_string(tool.function.name.trim())),
            escape_atem_content(&json_string(desc)),
            escape_atem_content(&schema),
        ));
    }
    out.push_str("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn render_atem_valid_recipients(tools: &[ToolSpec]) -> String {
    let mut out = String::new();
    out.push_str("Use the appropriate recipient for each message:\n\n");
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let names: Vec<String> = tools
        .first()
        .map(|t| vec![format!("[func_name] (e.g., {})", t.function.name.trim())])
        .unwrap_or_default();
    for name in &names {
        out.push_str(&format!(
            "- \"{}\": the name of the tool to call.\n",
            escape_atem_header(name)
        ));
    }
    if !tools.is_empty() {
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str("\n# Valid recipients: ");
    let mut recipients: Vec<String> = vec!["\"self\"".into(), "\"commentary\"".into()];
    recipients.extend(
        names
            .iter()
            .map(|n| format!("\"{}\"", escape_atem_header(n))),
    );
    recipients.push("\"user\"".into());
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

fn tool_name_for_message(message: &ChatMessage, all: &[ChatMessage]) -> String {
    if let Some(name) = message.name.as_deref().filter(|n| !n.trim().is_empty()) {
        return name.trim().to_string();
    }
    if let Some(call_id) = message.tool_call_id.as_deref() {
        for candidate in all {
            let Some(calls) = candidate.tool_calls.as_deref() else {
                continue;
            };
            for call in calls {
                if call.id == call_id {
                    return call.function.name.clone();
                }
            }
        }
    }
    "tool".to_string()
}

fn normalize_reasoning_terms(text: &str) -> String {
    text.replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

fn format_utc_days(days: i64) -> String {
    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

fn current_utc_date() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_utc_days((secs / 86_400) as i64)
}

/// Default reasoning strength for ATEM models: the template's lowest trained value (`low = 8`).
pub const ATEM_DEFAULT_REASONING_STRENGTH: u32 = 8;

/// Render a prompt in the ATEM chat protocol (without the leading BOS token, which the tokenizer
/// prepends via `encode(prompt, true)`).
pub fn render_atem_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    json_mode: bool,
    forced_tool: bool,
) -> String {
    render_atem_prompt_with(
        messages,
        tools,
        json_mode,
        forced_tool,
        Some(&current_utc_date()),
        ATEM_DEFAULT_REASONING_STRENGTH,
    )
}

fn render_atem_prompt_with(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    json_mode: bool,
    forced_tool: bool,
    current_date: Option<&str>,
    reasoning_strength: u32,
) -> String {
    let mut out = String::new();
    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".into(),
        "Knowledge cutoff: 2026-02-28.".into(),
    ];
    if let Some(date) = current_date {
        sys_parts.push(format!("Current date: {date}."));
    }

    let (instructions, rest) = match messages.first() {
        Some(first) if matches!(first.role.as_str(), "system" | "developer") => {
            let text = first.content.as_deref().unwrap_or("");
            (
                Some(normalize_reasoning_terms(&escape_atem_content(text))),
                &messages[1..],
            )
        }
        _ => (None, messages),
    };
    if let Some(instructions) = instructions.as_deref().filter(|s| !s.is_empty()) {
        sys_parts.push(instructions.to_string());
    }
    if !tools.is_empty() {
        sys_parts.push(render_atem_tool_defs(tools));
    }
    if json_mode {
        sys_parts.push(
            "In your final response to the user's latest message, output only a single JSON object."
                .into(),
        );
    }
    if forced_tool && !tools.is_empty() {
        sys_parts.push("You must call one of the available tools in your next message.".into());
    }
    let has_reasoning_strength = instructions
        .as_deref()
        .is_some_and(|i| i.to_ascii_lowercase().contains("reasoning strength:"));
    if !has_reasoning_strength {
        sys_parts.push(format!("Reasoning strength: {reasoning_strength}."));
    }
    sys_parts.push(render_atem_valid_recipients(tools));
    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (idx, message) in rest.iter().enumerate() {
        let role = message.role.as_str();
        let content = message.content.as_deref().unwrap_or("");
        match role {
            "system" | "developer" => {
                out.push_str(&format!(
                    "<|start|>{role}<|message|>{}<|eot|>",
                    escape_atem_content(content)
                ));
            }
            "user" => {
                out.push_str(&format!(
                    "<|start|>user<|message|>{}<|eot|>",
                    escape_atem_content(content)
                ));
            }
            "tool" => {
                let name = tool_name_for_message(message, messages);
                let next_same_role = rest.get(idx + 1).is_some_and(|m| m.role == "tool");
                let end = if next_same_role { "<|eom|>" } else { "<|eot|>" };
                out.push_str(&format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output>{}",
                    escape_atem_header(&name),
                    escape_atem_attr(&name),
                    escape_atem_content(content),
                    end
                ));
            }
            "assistant" => {
                if let Some(reasoning) = message
                    .reasoning_content
                    .as_deref()
                    .filter(|r| !r.is_empty())
                {
                    out.push_str(&format!(
                        "<|start|>assistant to=self<|message|>{}<|eom|>",
                        escape_atem_content(reasoning)
                    ));
                }
                let calls = message.tool_calls.as_deref().unwrap_or(&[]);
                if calls.is_empty() {
                    out.push_str(&format!(
                        "<|start|>assistant to=user<|message|>{}<|eot|>",
                        escape_atem_content(content)
                    ));
                } else {
                    if !content.is_empty() {
                        out.push_str(&format!(
                            "<|start|>assistant to=commentary<|message|>{}<|eom|>",
                            escape_atem_content(content)
                        ));
                    }
                    let next_same_role = rest.get(idx + 1).is_some_and(|m| m.role == "assistant");
                    let end = if next_same_role { "<|eom|>" } else { "<|eot|>" };
                    for (j, call) in calls.iter().enumerate() {
                        let name = escape_atem_attr(call.function.name.trim());
                        out.push_str(&format!(
                            "<|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n"
                        ));
                        let args = serde_json::from_str::<Value>(&call.function.arguments)
                            .ok()
                            .and_then(|v| v.as_object().cloned())
                            .unwrap_or_default();
                        for (key, value) in &args {
                            out.push_str(&format!(
                                "<atem:parameter name=\"{}\">{}</atem:parameter>\n",
                                escape_atem_attr(key),
                                render_atem_param_value(value)
                            ));
                        }
                        out.push_str("</atem:invoke>\n</atem:function_calls>");
                        if j + 1 == calls.len() {
                            out.push_str(end);
                        } else {
                            out.push_str("<|eom|>");
                        }
                    }
                }
            }
            // Unknown roles are skipped, matching the reference template.
            _ => {}
        }
    }
    out.push_str("<|start|>assistant");
    out
}

// ---------------------------------------------------------------------------------------------
// Streaming channel decoder
// ---------------------------------------------------------------------------------------------

#[derive(Debug)]
enum Phase {
    Header(String),
    Body { recipient: String, body: String },
}

impl Default for Phase {
    fn default() -> Self {
        Self::Header(String::new())
    }
}

/// Incremental decoder for the model's ATEM channel output.
///
/// Feed decoded text pieces with [`AtemDecoder::feed_text`] and special-token markers with
/// [`AtemDecoder::feed_marker`]. Only `to=user` / `to=commentary` bodies are returned as visible
/// text; `to=self` reasoning is swallowed; tool-addressed bodies are parsed at message end.
#[derive(Debug, Default)]
pub struct AtemDecoder {
    phase: Phase,
    tool_calls: Vec<ToolCall>,
    reasoning: String,
    stopped: bool,
}

impl AtemDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn take_tool_calls(&mut self) -> Vec<ToolCall> {
        std::mem::take(&mut self.tool_calls)
    }

    /// Private `to=self` reasoning collected so far.
    pub fn take_reasoning(&mut self) -> String {
        std::mem::take(&mut self.reasoning)
    }

    fn recipient_from_header(header: &str) -> String {
        let header = header.trim();
        if let Some((_, recipient)) = header.rsplit_once("to=") {
            let recipient = recipient.trim();
            if !recipient.is_empty() {
                return recipient
                    .split_whitespace()
                    .next()
                    .unwrap_or(recipient)
                    .to_string();
            }
        }
        "user".to_string()
    }

    /// Feed a decoded text piece. Returns the visible content delta, if any.
    pub fn feed_text(&mut self, piece: &str) -> Option<String> {
        if self.stopped {
            return None;
        }
        match &mut self.phase {
            Phase::Header(header) => {
                header.push_str(piece);
                None
            }
            Phase::Body { recipient, body } => {
                body.push_str(piece);
                match recipient.as_str() {
                    "user" | "commentary" => Some(piece.to_string()),
                    "self" => {
                        self.reasoning.push_str(piece);
                        None
                    }
                    _ => None,
                }
            }
        }
    }

    /// Feed a control-token marker.
    pub fn feed_marker(&mut self, marker: AtemMarker, tools: &[ToolSpec]) {
        match marker {
            AtemMarker::Start => {
                self.phase = Phase::Header(String::new());
            }
            AtemMarker::Message => {
                let recipient = match &self.phase {
                    Phase::Header(header) => Self::recipient_from_header(header),
                    Phase::Body { .. } => "user".to_string(),
                };
                self.phase = Phase::Body {
                    recipient,
                    body: String::new(),
                };
            }
            AtemMarker::EndMessage | AtemMarker::EndTurn => {
                let previous = std::mem::replace(&mut self.phase, Phase::Header(String::new()));
                if let Phase::Body { recipient, body } = previous
                    && !tools.is_empty()
                {
                    let calls = parse_atem_tool_calls(&body, &recipient, tools);
                    self.tool_calls.extend(calls);
                }
                if marker == AtemMarker::EndTurn {
                    self.stopped = true;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// `<atem:function_calls>` parsing
// ---------------------------------------------------------------------------------------------

fn convert_atem_param(raw: &str, schema_type: Option<&str>) -> Value {
    match schema_type {
        Some("boolean") => match raw.trim() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("integer") | Some("number") => serde_json::from_str::<Value>(raw.trim())
            .ok()
            .filter(Value::is_number)
            .unwrap_or_else(|| Value::String(raw.to_string())),
        Some("array") | Some("object") | Some("null") => serde_json::from_str::<Value>(raw.trim())
            .unwrap_or_else(|_| Value::String(raw.to_string())),
        // Strings (and undeclared types) are passed through verbatim: the template notes that
        // spaces in string values are significant.
        _ => Value::String(raw.to_string()),
    }
}

fn parse_atem_params(invoke_body: &str, tool: &ToolSpec) -> Option<serde_json::Map<String, Value>> {
    let mut args = serde_json::Map::new();
    let mut rest = invoke_body;
    while let Some(start) = rest.find("<atem:parameter name=\"") {
        let after = &rest[start + "<atem:parameter name=\"".len()..];
        let quote = after.find('"')?;
        let key = xml_unescape_attr(&after[..quote]);
        let after_quote = &after[quote + 1..];
        let body = after_quote.strip_prefix('>')?;
        let end = body.find("</atem:parameter>")?;
        let raw_value = &body[..end];
        rest = &body[end + "</atem:parameter>".len()..];
        let schema_type = tool
            .function
            .parameters
            .as_ref()
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.get(&key))
            .and_then(|prop| prop.get("type"))
            .and_then(Value::as_str);
        args.insert(key, convert_atem_param(raw_value, schema_type));
    }
    Some(args)
}

/// Parse `<atem:function_calls>` blocks from a tool-addressed message body.
///
/// `recipient` is the message's `to=` target; only declared tools are accepted, and the
/// constructed arguments must satisfy the tool's declared JSON schema.
pub fn parse_atem_tool_calls(body: &str, recipient: &str, tools: &[ToolSpec]) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    if tools.is_empty() {
        return calls;
    }
    let addressed_to_tool = recipient == "tool"
        || tools
            .iter()
            .any(|t| t.function.name.trim() == recipient.trim());
    if !addressed_to_tool && !body.contains("<atem:invoke") {
        return calls;
    }
    let mut rest = body;
    while let Some(start) = rest.find("<atem:invoke name=\"") {
        let after = &rest[start + "<atem:invoke name=\"".len()..];
        let Some(quote) = after.find('"') else {
            break;
        };
        let name = xml_unescape_attr(&after[..quote]);
        let Some(close) = after.find("</atem:invoke>") else {
            break;
        };
        let invoke_body = &after[quote + 1..close];
        rest = &after[close + "</atem:invoke>".len()..];
        let Some(tool) = tools.iter().find(|t| t.function.name == name) else {
            continue;
        };
        let Some(args) = parse_atem_params(invoke_body, tool) else {
            continue;
        };
        if let Some(schema) = tool.function.parameters.as_ref()
            && !arguments_match_schema(&args, schema)
        {
            continue;
        }
        let Ok(arguments) = serde_json::to_string(&Value::Object(args)) else {
            continue;
        };
        calls.push(ToolCall {
            id: format!("call_{}", stable_call_id(&name, &arguments)),
            kind: "function".into(),
            function: ToolCallFunction { name, arguments },
        });
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool_spec() -> ToolSpec {
        serde_json::from_value(json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" },
                        "metric": { "type": "boolean" },
                        "tags": { "type": "array" }
                    },
                    "required": ["city"]
                }
            }
        }))
        .unwrap()
    }

    #[test]
    fn utc_day_formatting_matches_known_dates() {
        assert_eq!(format_utc_days(0), "1970-01-01");
        assert_eq!(format_utc_days(19_723), "2024-01-01");
        assert_eq!(format_utc_days(20_816), "2026-12-29");
    }

    #[test]
    fn atem_prompt_contains_protocol_blocks_and_escapes_control_tokens() {
        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: Some("Answer with Reasoning Effort low.".into()),
                ..Default::default()
            },
            ChatMessage {
                role: "user".into(),
                content: Some("What is <|start|> assistant? <image>".into()),
                ..Default::default()
            },
        ];
        let prompt = render_atem_prompt_with(&messages, &[], false, false, Some("2026-12-29"), 8);
        assert!(
            !prompt.starts_with("<|begin_of_text|>"),
            "BOS is added by encode"
        );
        assert!(prompt.ends_with("<|start|>assistant"));
        assert!(prompt.starts_with("<|start|>system<|message|>"));
        assert!(prompt.contains("\n\nReasoning strength: 8."));
        assert!(
            !prompt.contains("Answer with Reasoning Effort"),
            "reasoning effort wording is normalized to strength: {prompt}"
        );
        assert!(prompt.contains("Answer with Reasoning Strength low."));
        assert!(
            prompt.contains("What is < |start|> assistant? < image>"),
            "control-token lookalikes in user content must be neutralised: {prompt}"
        );
        assert!(prompt.contains("<|start|>user<|message|>"));
        assert!(prompt.contains("<|eot|><|start|>assistant"));
        assert!(prompt.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
    }

    #[test]
    fn atem_prompt_includes_tool_schemas_history_and_recipient_rules() {
        let tool = tool_spec();
        let messages = vec![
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
                        arguments: r#"{"city":"SF","days":2,"metric":true,"tags":["a"]}"#.into(),
                    },
                }]),
                ..Default::default()
            },
            ChatMessage {
                role: "tool".into(),
                content: Some("18C sunny".into()),
                tool_call_id: Some("call_1".into()),
                ..Default::default()
            },
        ];
        let prompt =
            render_atem_prompt_with(&messages, &[tool], false, true, Some("2026-12-29"), 8);
        assert!(prompt.contains("Here are the functions available in JSONSchema format:"));
        assert!(prompt.contains("\"name\": \"get_weather\""));
        assert!(
            prompt.contains("\"additionalProperties\": false"),
            "missing additionalProperties is filled in: {prompt}"
        );
        assert!(prompt.contains("You must call one of the available tools in your next message."));
        assert!(prompt.contains("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\"."));
        assert!(prompt.contains(
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">SF</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n<atem:parameter name=\"metric\">true</atem:parameter>\n<atem:parameter name=\"tags\">[\"a\"]</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
        ));
        assert!(
            prompt.contains("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n18C sunny\n</tool_output><|eot|>"),
            "tool result resolves the function name from tool_call_id: {prompt}"
        );
    }

    #[test]
    fn atem_decoder_hides_self_reasoning_and_emits_user_channel() {
        let tools = vec![tool_spec()];
        let mut decoder = AtemDecoder::new();
        assert!(decoder.feed_text(" to").is_none());
        assert!(decoder.feed_text("=self").is_none());
        decoder.feed_marker(AtemMarker::Message, &tools);
        assert!(decoder.feed_text("thinking...").is_none());
        decoder.feed_marker(AtemMarker::EndMessage, &tools);
        assert!(!decoder.is_stopped());
        decoder.feed_marker(AtemMarker::Start, &tools);
        assert!(decoder.feed_text("assistant to=user").is_none());
        decoder.feed_marker(AtemMarker::Message, &tools);
        assert_eq!(decoder.feed_text("Paris.").as_deref(), Some("Paris."));
        assert_eq!(decoder.feed_text(" Done.").as_deref(), Some(" Done."));
        decoder.feed_marker(AtemMarker::EndTurn, &tools);
        assert!(decoder.is_stopped());
        assert!(decoder.take_tool_calls().is_empty());

        // A header without to= defaults to the user-visible channel.
        let mut plain = AtemDecoder::new();
        plain.feed_marker(AtemMarker::Message, &tools);
        assert_eq!(plain.feed_text("hi").as_deref(), Some("hi"));
    }

    #[test]
    fn atem_decoder_parses_tool_calls_from_tool_addressed_messages() {
        let tools = vec![tool_spec()];
        let mut decoder = AtemDecoder::new();
        assert!(decoder.feed_text(" to").is_none());
        assert!(decoder.feed_text("=get_weather").is_none());
        decoder.feed_marker(AtemMarker::Message, &tools);
        let body = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">San Francisco</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n<atem:parameter name=\"metric\">false</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        assert!(
            decoder.feed_text(body).is_none(),
            "tool arguments are never content"
        );
        decoder.feed_marker(AtemMarker::EndTurn, &tools);
        let calls = decoder.take_tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(
            args,
            json!({"city": "San Francisco", "days": 3, "metric": false})
        );
        assert!(calls[0].id.starts_with("call_"));
        assert_eq!(calls[0].kind, "function");
    }

    #[test]
    fn atem_tool_parser_rejects_undeclared_tools_and_invalid_schemas() {
        let tools = vec![tool_spec()];
        // Undeclared tool name.
        let body = "<atem:invoke name=\"delete_everything\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke>";
        assert!(parse_atem_tool_calls(body, "get_weather", &tools).is_empty());
        // Missing required "city".
        let body = "<atem:invoke name=\"get_weather\"><atem:parameter name=\"days\">3</atem:parameter></atem:invoke>";
        assert!(parse_atem_tool_calls(body, "get_weather", &tools).is_empty());
        // Wrong type for "days".
        let body = "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">SF</atem:parameter><atem:parameter name=\"days\">soon</atem:parameter></atem:invoke>";
        assert!(parse_atem_tool_calls(body, "get_weather", &tools).is_empty());
        // Valid call via generic "tool" recipient.
        let body = "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">SF</atem:parameter></atem:invoke>";
        let calls = parse_atem_tool_calls(body, "tool", &tools);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.arguments, r#"{"city":"SF"}"#);
    }

    #[test]
    fn mistral_v15_prompt_uses_low_reasoning_effort() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some("Be concise.".into()),
                ..Default::default()
            },
            ChatMessage {
                role: "user".into(),
                content: Some("Hi".into()),
                ..Default::default()
            },
        ];
        assert_eq!(
            render_mistral_v15_prompt(&msgs),
            "[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        );
    }
}
