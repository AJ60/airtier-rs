use airtier_backend::{CpuBackend, DynamicBackend};
use airtier_engine::grammar::JsonConstraint;
use airtier_engine::{GgufTokenizer, SamplingParams, TransformerEngine, sample_token};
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
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;

pub struct AppState {
    pub model_name: String,
    pub backend_name: &'static str,
    pub engine: Mutex<TransformerEngine<'static, DynamicBackend>>,
    pub tokenizer: GgufTokenizer,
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
    pub stream: bool,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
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
    let engine = state.engine.lock().await;
    Json(HealthResponse {
        status: "ok",
        model: state.model_name.clone(),
        engine: "airtier-rs",
        backend: state.backend_name,
        kv_prefix_hits: engine.kv_cache.prefix_hits,
        kv_prefix_misses: engine.kv_cache.prefix_misses,
        kv_allocated_blocks: engine.kv_cache.allocated_blocks(),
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

/// Generate reply tokens while reusing matched KV prefix blocks across multi-turn requests.
async fn generate_reply(
    state: &AppState,
    messages: &[ChatMessage],
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    json_mode: bool,
) -> Result<(String, usize, usize, usize), (StatusCode, String)> {
    let prompt = format_chat_prompt(messages);
    let prompt_tokens = state.tokenizer.encode(&prompt, true);
    if prompt_tokens.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty prompt".into()));
    }

    let mut engine = state.engine.lock().await;
    let block_size = engine.kv_cache.block_size();
    let (mut block_table, matched_tokens) = engine.kv_cache.match_prefix(&prompt_tokens);

    // If the whole prompt matched cache, re-run only the final token to obtain fresh logits.
    let start_pos = if matched_tokens == prompt_tokens.len() && matched_tokens > 0 {
        matched_tokens - 1
    } else {
        matched_tokens
    };

    let mut logits = Vec::new();
    let mut prev_hash = 0u64;
    for (pos, &tok) in prompt_tokens.iter().enumerate().skip(start_pos) {
        logits = engine
            .forward_token(&mut block_table, tok, pos)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

        // Commit newly filled full prompt blocks to the prefix cache for future turns.
        if (pos + 1) % block_size == 0 {
            let block_idx = pos / block_size;
            let chunk = &prompt_tokens[block_idx * block_size..(block_idx + 1) * block_size];
            let phys = block_table[block_idx];
            prev_hash = engine.kv_cache.commit_prefix_block(phys, prev_hash, chunk);
        }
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
    let mut json_guard = if json_mode {
        Some(JsonConstraint::new())
    } else {
        None
    };

    for _ in 0..max_tokens {
        if let Some(guard) = &json_guard {
            guard.mask_logits(&mut logits, |id| state.tokenizer.decode_token(id));
        }
        let next_tok = sample_token(&logits, params, &mut rng);
        if next_tok == state.tokenizer.eos_token_id {
            break;
        }
        let piece = state.tokenizer.decode_token(next_tok);
        if let Some(guard) = &mut json_guard {
            if !guard.accept(&piece) {
                break;
            }
        }
        text.push_str(&piece);
        completion_tokens += 1;
        if json_guard.as_ref().is_some_and(|g| g.is_complete()) {
            break;
        }
        if completion_tokens >= max_tokens {
            break;
        }
        logits = engine
            .forward_token(&mut block_table, next_tok, pos)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        pos += 1;
    }

    for b in block_table {
        engine.kv_cache.release_block(b);
    }

    Ok((text, prompt_tokens.len(), completion_tokens, matched_tokens))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let json_mode = req
        .response_format
        .as_ref()
        .is_some_and(|f| f.format_type == "json_object");
    let model = req.model.unwrap_or_else(|| state.model_name.clone());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    if req.stream {
        let state_clone = Arc::clone(&state);
        let messages = req.messages;
        let max_tokens = req.max_tokens;
        let temp = req.temperature.unwrap_or(0.0);
        let top_p = req.top_p.unwrap_or(0.95);
        let id = format!("chatcmpl-airtier-{created}");

        let (tx, rx) = tokio::sync::mpsc::channel::<String>(32);
        tokio::spawn(async move {
            let prompt = format_chat_prompt(&messages);
            let prompt_tokens = state_clone.tokenizer.encode(&prompt, true);
            if prompt_tokens.is_empty() {
                let _ = tx.send("[DONE]".into()).await;
                return;
            }
            let mut engine = state_clone.engine.lock().await;
            let (mut block_table, matched) = engine.kv_cache.match_prefix(&prompt_tokens);
            let start_pos = if matched == prompt_tokens.len() && matched > 0 {
                matched - 1
            } else {
                matched
            };
            let mut logits = Vec::new();
            for (pos, &tok) in prompt_tokens.iter().enumerate().skip(start_pos) {
                match engine.forward_token(&mut block_table, tok, pos) {
                    Ok(l) => logits = l,
                    Err(_) => break,
                }
            }

            let params = SamplingParams {
                temperature: temp,
                top_p,
                seed: 42,
            };
            let mut rng = params.seed;
            let mut pos = prompt_tokens.len();
            let mut guard = if json_mode {
                Some(JsonConstraint::new())
            } else {
                None
            };

            for _ in 0..max_tokens {
                if let Some(g) = &guard {
                    g.mask_logits(&mut logits, |tid| state_clone.tokenizer.decode_token(tid));
                }
                let next_tok = sample_token(&logits, params, &mut rng);
                if next_tok == state_clone.tokenizer.eos_token_id {
                    break;
                }
                let piece = state_clone.tokenizer.decode_token(next_tok);
                if let Some(g) = &mut guard {
                    if !g.accept(&piece) {
                        break;
                    }
                }
                let chunk = serde_json::json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": piece },
                        "finish_reason": serde_json::Value::Null
                    }]
                });
                if tx.send(chunk.to_string()).await.is_err() {
                    break;
                }
                if guard.as_ref().is_some_and(|g| g.is_complete()) {
                    break;
                }
                match engine.forward_token(&mut block_table, next_tok, pos) {
                    Ok(l) => logits = l,
                    Err(_) => break,
                }
                pos += 1;
            }
            for b in block_table {
                engine.kv_cache.release_block(b);
            }
            let _ = tx.send("[DONE]".into()).await;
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

    match generate_reply(
        &state,
        &req.messages,
        req.max_tokens,
        req.temperature.unwrap_or(0.0),
        req.top_p.unwrap_or(0.95),
        json_mode,
    )
    .await
    {
        Ok((reply, prompt_toks, comp_toks, cached_toks)) => Json(ChatCompletionResponse {
            id: format!("chatcmpl-airtier-{created}"),
            object: "chat.completion",
            created,
            model,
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
                prompt_tokens_details: PromptTokensDetails {
                    cached_tokens: cached_toks,
                },
            },
        })
        .into_response(),
        Err((status, msg)) => (status, msg).into_response(),
    }
}

async fn anthropic_messages(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AnthropicMessageRequest>,
) -> Result<Json<AnthropicMessageResponse>, (StatusCode, String)> {
    let (reply, input_tokens, output_tokens, cached_tokens) = generate_reply(
        &state,
        &req.messages,
        req.max_tokens,
        req.temperature.unwrap_or(0.0),
        0.95,
        false,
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
            cache_read_input_tokens: cached_tokens,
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
