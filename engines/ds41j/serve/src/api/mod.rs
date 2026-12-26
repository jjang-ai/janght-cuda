//! HTTP API router, shared generation runtime, health probes, models, and Prometheus metrics.

pub mod anthropic;
pub mod openai;
pub mod responses;

use crate::cli::{env_u32_first, resolve_served_model_name};
use crate::driver::{compute_wait_step_cap, mem_available_mib, EngineDriver, SubmitAck};
use crate::dsml::PostThinkStopFilter;
use crate::ffi::{
    SubmitSpec, JANGHT_ERR_BAD_ARG, JANGHT_ERR_BUSY, JANGHT_ERR_MEMORY_FLOOR, JANGHT_STOP_CANCELLED,
    JANGHT_STOP_EOS,
};
use crate::http::{
    check_api_key, validate_post_host, write_cors_preflight, write_head_response,
    write_json_response, write_not_found, write_simple_error, write_text_response,
    ParsedHttpRequest, PeerDisconnectCheck, PEER_CHECK_INTERVAL,
};
use crate::json_fsm::BitmaskLruCache;
use crate::params::completion_tail_cfg;
use crate::template::ChatMessage;
use crate::tokenizer::{ModelTokenizer, StreamingUtf8Decoder};
use crate::vision::RawImageSource;
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncWrite};

pub const DEFAULT_OPENAI_MODEL: &str = "deepseek-v4.1-flash-1214";
pub const DEFAULT_ANTHROPIC_MODEL: &str = "DeepSeek-V4.1-Flash-1214";

pub const RESPONSE_STORE_MAX_ENTRIES: usize = 256;
pub const RESPONSE_STORE_MAX_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct StoredResponse {
    pub id: String,
    pub response_json: Value,
    pub clean_messages: Vec<ChatMessage>,
    /// The pictures of `clean_messages`, in order: a message only marks their places.
    pub images: Vec<RawImageSource>,
    pub instructions: Option<String>,
    pub approx_bytes: usize,
}

#[derive(Default)]
struct ResponseStoreInner {
    entries: VecDeque<StoredResponse>,
    total_bytes: usize,
}

/// Bounded thread-safe LRU store (`256` entries / `32 MiB`) for stateful `/v1/responses`.
#[derive(Default)]
pub struct ResponseStore {
    inner: Mutex<ResponseStoreInner>,
}

impl ResponseStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, item: StoredResponse) {
        let mut g = self.inner.lock().unwrap();
        if let Some(pos) = g.entries.iter().position(|e| e.id == item.id) {
            if let Some(old) = g.entries.remove(pos) {
                g.total_bytes = g.total_bytes.saturating_sub(old.approx_bytes);
            }
        }
        g.total_bytes = g.total_bytes.saturating_add(item.approx_bytes);
        g.entries.push_back(item);
        while g.entries.len() > RESPONSE_STORE_MAX_ENTRIES
            || (g.total_bytes > RESPONSE_STORE_MAX_BYTES && g.entries.len() > 1)
        {
            if let Some(evicted) = g.entries.pop_front() {
                g.total_bytes = g.total_bytes.saturating_sub(evicted.approx_bytes);
            } else {
                break;
            }
        }
    }

    pub fn get(&self, id: &str) -> Option<StoredResponse> {
        let mut g = self.inner.lock().unwrap();
        let pos = g.entries.iter().position(|e| e.id == id)?;
        let item = g.entries.remove(pos)?;
        let cloned = item.clone();
        g.entries.push_back(item); // LRU touch
        Some(cloned)
    }

    pub fn remove(&self, id: &str) -> Option<StoredResponse> {
        let mut g = self.inner.lock().unwrap();
        let pos = g.entries.iter().position(|e| e.id == id)?;
        let old = g.entries.remove(pos)?;
        g.total_bytes = g.total_bytes.saturating_sub(old.approx_bytes);
        Some(old)
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().entries.len()
    }
}

/// Zero-overhead anti-jitter SSE token pacer.
/// - `0 ns` overhead when `active_prefills == 0` or `pace_ms == 0`.
/// - Token 0 is always emitted immediately (zero TTFT impact).
/// - When concurrent prefills are active (`active_prefills > 0`), smooths multi-token bursts
///   at `pace_ms` (default 4 ms) while flushing immediately on terminal Done/Error frames.
pub struct SsePacer {
    pace: Duration,
    last_emit: Option<Instant>,
    emitted_first: bool,
}

impl SsePacer {
    pub fn from_env() -> Self {
        let ms = env_u32_first(&["JANGHT_SSE_PACE_MS", "DS41_SSE_PACE_MS"], 4);
        Self::new(Duration::from_millis(ms as u64))
    }

    pub fn new(pace: Duration) -> Self {
        Self {
            pace,
            last_emit: None,
            emitted_first: false,
        }
    }

    #[inline]
    pub async fn pace_before_delta(&mut self, active_prefills: usize) {
        if !self.emitted_first {
            self.emitted_first = true;
            self.last_emit = Some(Instant::now());
            return;
        }
        if self.pace.is_zero() || active_prefills == 0 {
            self.last_emit = None;
            return;
        }
        let now = Instant::now();
        if let Some(prev) = self.last_emit {
            let elapsed = now.saturating_duration_since(prev);
            if elapsed < self.pace {
                tokio::time::sleep(self.pace - elapsed).await;
            }
        }
        self.last_emit = Some(Instant::now());
    }
}

pub struct ServerState {
    pub driver: Arc<EngineDriver>,
    pub tokenizer: Arc<ModelTokenizer>,
    pub vision_enabled: bool,
    pub allow_remote_bind: bool,
    pub api_key: Option<String>,
    pub cli_model_name: Option<String>,
    pub req_timeout: Duration,
    pub stream_timeout: Duration,
    pub completion_tail: (usize, usize),
    pub response_store: Arc<ResponseStore>,
    pub bitmask_cache: Arc<BitmaskLruCache>,
}

impl ServerState {
    pub fn new(
        driver: Arc<EngineDriver>,
        tokenizer: Arc<ModelTokenizer>,
        vision_enabled: bool,
        allow_remote_bind: bool,
        api_key: Option<String>,
        cli_model_name: Option<String>,
    ) -> Arc<Self> {
        let req_timeout_s = env_u32_first(&["JANGHT_REQ_TIMEOUT_SECS", "DS41_REQ_TIMEOUT_SECS"], 900);
        let stream_timeout_s =
            env_u32_first(&["JANGHT_STREAM_TIMEOUT_SECS", "DS41_STREAM_TIMEOUT_SECS"], 1800);
        Arc::new(Self {
            driver,
            tokenizer,
            vision_enabled,
            allow_remote_bind,
            api_key,
            cli_model_name,
            req_timeout: Duration::from_secs(req_timeout_s.max(1) as u64),
            stream_timeout: Duration::from_secs(stream_timeout_s.max(1) as u64),
            completion_tail: completion_tail_cfg(),
            response_store: Arc::new(ResponseStore::new()),
            bitmask_cache: Arc::new(BitmaskLruCache::new()),
        })
    }

    pub fn openai_model_name(&self) -> String {
        resolve_served_model_name(self.cli_model_name.as_deref(), DEFAULT_OPENAI_MODEL)
    }

    pub fn anthropic_model_name(&self) -> String {
        resolve_served_model_name(self.cli_model_name.as_deref(), DEFAULT_ANTHROPIC_MODEL)
    }

    pub fn max_model_len(&self) -> usize {
        self.driver.caps().max_ctx_len as usize
    }
}

pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub enum GenError {
    Timeout,
    Engine(i32),
    Disconnected,
}

impl GenError {
    pub fn sse_code(&self) -> &'static str {
        match self {
            GenError::Timeout => "timeout",
            GenError::Engine(_) => "engine_error",
            GenError::Disconnected => "cancelled",
        }
    }

    pub fn message(&self) -> String {
        match self {
            GenError::Timeout => "generation timed out".to_string(),
            GenError::Engine(rc) => format!("engine execution failed (rc={rc})"),
            GenError::Disconnected => "request cancelled".to_string(),
        }
    }
}

pub struct CollectedGeneration {
    pub raw_text: String,
    pub completion_tokens: usize,
    pub finish_reason_code: u8,
    pub matched_stop: Option<String>,
}

/// Drain a submitted request to completion for non-streaming endpoints with exact
/// stop-sequence counting, EOS exclusion from rendered text, step cap, timeout, and
/// non-blocking peer disconnect cancellation.
pub async fn collect_generation<S: PeerDisconnectCheck>(
    state: &ServerState,
    stream: &S,
    mut ack: SubmitAck,
    prompt_len: usize,
    max_tokens: i32,
    stops: Vec<String>,
    thinking_prefilled: bool,
    timeout: Duration,
) -> Result<CollectedGeneration, GenError> {
    let deadline = Instant::now() + timeout;
    let wait_step_cap = compute_wait_step_cap(prompt_len, max_tokens);
    let eos_id = state.tokenizer.eos_token_id();
    let has_stops = stops.iter().any(|s| !s.is_empty());
    let mut stop_filter = PostThinkStopFilter::new(stops, thinking_prefilled);
    let mut decoder = StreamingUtf8Decoder::new();

    let mut raw_text = String::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason_code: u8 = 0;
    let mut steps_seen = 0usize;
    let mut finished = false;
    let mut token_delta = String::new();
    let mut last_peer_check = Instant::now();

    while !finished {
        let now = Instant::now();
        if now.duration_since(last_peer_check) >= PEER_CHECK_INTERVAL {
            last_peer_check = now;
            if stream.is_peer_closed() {
                state.driver.cancel(ack.request_id);
                return Err(GenError::Disconnected);
            }
        }
        if now >= deadline {
            state.driver.cancel(ack.request_id);
            return Err(GenError::Timeout);
        }
        let wait_for = (deadline - now).min(PEER_CHECK_INTERVAL);
        match tokio::time::timeout(wait_for, ack.rx.recv()).await {
            Err(_) => {
                last_peer_check = Instant::now();
                if stream.is_peer_closed() {
                    state.driver.cancel(ack.request_id);
                    return Err(GenError::Disconnected);
                }
                continue;
            }
            Ok(None) => {
                // Sender closed before terminal event -> channel overflow or driver drop
                state.driver.cancel(ack.request_id);
                return Err(GenError::Engine(-6));
            }
            Ok(Some(Err(rc))) => {
                return Err(GenError::Engine(rc));
            }
            Ok(Some(Ok(batch))) => {
                steps_seen += 1;
                if steps_seen > wait_step_cap {
                    state.driver.cancel(ack.request_id);
                    return Err(GenError::Timeout);
                }
                for ev in batch.as_slice() {
                    if ev.stop_reason == JANGHT_STOP_CANCELLED {
                        finish_reason_code = JANGHT_STOP_CANCELLED;
                        finished = true;
                        break;
                    }
                    let is_eos = ev.stop_reason == JANGHT_STOP_EOS || ev.token_id == eos_id;
                    completion_tokens += 1;
                    if !is_eos {
                        token_delta.clear();
                        decoder.push_token(
                            &state.tokenizer,
                            ev.token_id,
                            ev.finished != 0,
                            &mut token_delta,
                        );
                        if has_stops {
                            let piece = stop_filter.push(&token_delta);
                            raw_text.push_str(&piece);
                            if stop_filter.matched_stop().is_some() {
                                state.driver.cancel(ack.request_id);
                                finish_reason_code = JANGHT_STOP_EOS;
                                finished = true;
                                break;
                            }
                        } else {
                            raw_text.push_str(&token_delta);
                        }
                    }
                    if ev.finished != 0 {
                        finish_reason_code = ev.stop_reason;
                        finished = true;
                        break;
                    }
                }
            }
        }
    }

    token_delta.clear();
    decoder.finish(&mut token_delta);
    if has_stops {
        if stop_filter.matched_stop().is_none() {
            if !token_delta.is_empty() {
                raw_text.push_str(&stop_filter.push(&token_delta));
            }
            raw_text.push_str(&stop_filter.finish());
        }
    } else if !token_delta.is_empty() {
        raw_text.push_str(&token_delta);
    }

    Ok(CollectedGeneration {
        raw_text,
        completion_tokens,
        finish_reason_code,
        matched_stop: stop_filter.matched_stop().map(|s| s.to_string()),
    })
}

pub fn map_openai_submit_error(rc: i32) -> (u16, String) {
    match rc {
        JANGHT_ERR_BAD_ARG => (
            400,
            "invalid request parameters (check prompt_len + max_tokens <= max_model_len, temperature >= 0, top_p in (0,1], top_k >= 0)".to_string(),
        ),
        JANGHT_ERR_BUSY | JANGHT_ERR_MEMORY_FLOOR => {
            (503, "engine busy or admission rejected".to_string())
        }
        other => (500, format!("engine submit failed (rc={other})")),
    }
}

pub fn format_prometheus_metrics(state: &ServerState) -> String {
    let snap = state.driver.snapshot_telemetry();
    let e = &snap.engine;
    let avg_acc = if e.spec_slot_steps_total > 0 {
        (e.accepted_tokens_total as f64) / (e.spec_slot_steps_total as f64)
    } else {
        0.0
    };
    let avg_emit = if e.steps_total > 0 {
        (e.emitted_tokens_total as f64) / (e.steps_total as f64)
    } else {
        0.0
    };
    format!(
        concat!(
            "# TYPE ds41_steps_total counter\n",
            "ds41_steps_total {}\n",
            "# TYPE ds41_draft_tokens_total counter\n",
            "ds41_draft_tokens_total {}\n",
            "# TYPE ds41_accepted_tokens_total counter\n",
            "ds41_accepted_tokens_total {}\n",
            "# TYPE ds41_emitted_tokens_total counter\n",
            "ds41_emitted_tokens_total {}\n",
            "# TYPE ds41_spec_slot_steps_total counter\n",
            "ds41_spec_slot_steps_total {}\n",
            "# TYPE ds41_sam_accepted_total counter\n",
            "ds41_sam_accepted_total {}\n",
            "# TYPE ds41_prefix_cache_hits counter\n",
            "ds41_prefix_cache_hits {}\n",
            "# TYPE ds41_prefix_cache_misses counter\n",
            "ds41_prefix_cache_misses {}\n",
            "# TYPE ds41_avg_accepted_drafts_per_step gauge\n",
            "ds41_avg_accepted_drafts_per_step {:.6}\n",
            "# TYPE ds41_avg_emitted_tokens_per_step gauge\n",
            "ds41_avg_emitted_tokens_per_step {:.6}\n",
            "# TYPE ds41_active_slots gauge\n",
            "ds41_active_slots {}\n",
            "# TYPE ds41_queue_depth gauge\n",
            "ds41_queue_depth {}\n",
            "# TYPE ds41_kv_used_tokens gauge\n",
            "ds41_kv_used_tokens {}\n",
            "# TYPE ds41_saved_chat_bytes gauge\n",
            "ds41_saved_chat_bytes {}\n",
            "# TYPE ds41_mem_available_mib gauge\n",
            "ds41_mem_available_mib {}\n",
        ),
        e.steps_total,
        e.draft_tokens_total,
        e.accepted_tokens_total,
        e.emitted_tokens_total,
        e.spec_slot_steps_total,
        e.sam_accepted_total,
        e.prefix_cache_hits,
        e.prefix_cache_misses,
        avg_acc,
        avg_emit,
        e.active_slots,
        snap.queue_depth,
        e.kv_used_tokens,
        snap.saved_chat_bytes,
        mem_available_mib().unwrap_or(0),
    ) + &snap.prompt_metrics
}

/// Top-level request router enforcing CORS, POST `Host` guard, auth, and all endpoints.
pub async fn handle_http_request<S: AsyncRead + AsyncWrite + Unpin + PeerDisconnectCheck>(
    state: &Arc<ServerState>,
    req: &ParsedHttpRequest,
    stream: &mut S,
) {
    // 1. OPTIONS CORS preflight (always exempt from Host & Auth)
    if req.method.eq_ignore_ascii_case("OPTIONS") {
        let _ = write_cors_preflight(stream, req.header_first("access-control-request-headers")).await;
        return;
    }

    // 2. POST Host DNS-rebinding guard (before auth)
    if let Err((status, msg)) = validate_post_host(req, state.allow_remote_bind) {
        let _ = write_simple_error(stream, status, msg).await;
        return;
    }

    // 3. API-key authentication (exempt: GET/HEAD /health, GET/HEAD /metrics)
    let auth_exempt = (req.method == "GET" || req.method == "HEAD")
        && (req.path == "/health" || req.path == "/metrics");
    if !auth_exempt && !check_api_key(req, state.api_key.as_deref()) {
        let body = serde_json::json!({
            "error": {
                "message": "invalid or missing API key",
                "type": "authentication_error",
            }
        })
        .to_string();
        let _ = write_json_response(stream, 401, &body).await;
        return;
    }

    // 4. Route dispatch
    if req.method == "GET" || req.method == "DELETE" {
        if let Some(resp_id) = req.path.strip_prefix("/v1/responses/") {
            if !resp_id.is_empty() && !resp_id.contains('/') {
                if req.method == "GET" {
                    responses::handle_get_response(state, resp_id, stream).await;
                } else {
                    responses::handle_delete_response(state, resp_id, stream).await;
                }
                return;
            }
        }
    }

    if req.method == "GET" || req.method == "HEAD" {
        if let Some(model_id) = req.path.strip_prefix("/v1/models/") {
            if !model_id.is_empty() && !model_id.contains('/') {
                let served = state.openai_model_name();
                let (status, body) = if model_id == served
                    || model_id == DEFAULT_OPENAI_MODEL
                    || model_id == DEFAULT_ANTHROPIC_MODEL
                {
                    let body = serde_json::json!({
                        "id": model_id,
                        "object": "model",
                        "created": 0,
                        "owned_by": "dealignai",
                        "max_model_len": state.max_model_len(),
                    });
                    (200, body.to_string())
                } else {
                    let body = serde_json::json!({
                        "error": {
                            "message": format!("The model '{model_id}' does not exist"),
                            "type": "invalid_request_error",
                            "code": "model_not_found",
                        }
                    });
                    (404, body.to_string())
                };
                if req.method == "HEAD" {
                    let _ = write_head_response(stream, status, "application/json", body.len()).await;
                } else {
                    let _ = write_json_response(stream, status, &body).await;
                }
                return;
            }
        }
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            if state.driver.is_healthy() {
                let _ = write_json_response(stream, 200, "{\"status\":\"ok\"}").await;
            } else {
                let _ = write_json_response(stream, 503, "{\"status\":\"faulted\"}").await;
            }
        }
        ("HEAD", "/health") => {
            if state.driver.is_healthy() {
                let _ = write_head_response(stream, 200, "application/json", "{\"status\":\"ok\"}".len()).await;
            } else {
                let _ = write_head_response(stream, 503, "application/json", "{\"status\":\"faulted\"}".len()).await;
            }
        }
        ("GET", "/health_generate") => {
            handle_health_generate(state, stream).await;
        }
        ("GET", "/metrics") => {
            let text = format_prometheus_metrics(state);
            let _ = write_text_response(stream, 200, &text).await;
        }
        ("HEAD", "/metrics") => {
            let text = format_prometheus_metrics(state);
            let _ = write_head_response(stream, 200, "text/plain", text.len()).await;
        }
        ("GET", "/v1/models") | ("HEAD", "/v1/models") => {
            let model = state.openai_model_name();
            let body = serde_json::json!({
                "object": "list",
                "data": [{
                    "id": model,
                    "object": "model",
                    "max_model_len": state.max_model_len(),
                }]
            })
            .to_string();
            if req.method == "HEAD" {
                let _ = write_head_response(stream, 200, "application/json", body.len()).await;
            } else {
                let _ = write_json_response(stream, 200, &body).await;
            }
        }
        ("POST", "/v1/chat/completions") => {
            openai::handle_chat_completions(state, &req.body, stream).await;
        }
        ("POST", "/v1/completions") => {
            openai::handle_completions(state, &req.body, stream).await;
        }
        ("POST", "/tokenize") => {
            openai::handle_tokenize(state, &req.body, stream).await;
        }
        ("POST", "/v1/responses") => {
            responses::handle_responses(state, &req.body, stream).await;
        }
        ("POST", "/v1/messages") | ("POST", "/anthropic/v1/messages") => {
            anthropic::handle_messages(state, &req.body, stream).await;
        }
        ("POST", "/v1/messages/count_tokens") | ("POST", "/anthropic/v1/messages/count_tokens") => {
            anthropic::handle_count_tokens(state, &req.body, stream).await;
        }
        _ => {
            let _ = write_not_found(stream).await;
        }
    }
}

async fn handle_health_generate<S: AsyncRead + AsyncWrite + Unpin + PeerDisconnectCheck>(
    state: &Arc<ServerState>,
    stream: &mut S,
) {
    if !state.driver.is_healthy() {
        let _ = write_json_response(stream, 503, "{\"status\":\"unhealthy\"}").await;
        return;
    }
    let spec = SubmitSpec {
        request_id: 0,
        seed: 1,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        max_tokens: 1,
        reasoning_effort: 0,
        thinking_enabled: false,
        cache_salt_hash: 0,
        ignore_eos: false,
        bypass_cache: true,
        cache_breakpoint: 0,
    };
    match state.driver.submit(spec, vec![0, 42], Vec::new()) {
        Ok(ack) => {
            match collect_generation(
                state,
                stream,
                ack,
                2,
                1,
                Vec::new(),
                false,
                Duration::from_secs(10),
            )
            .await
            {
                Ok(gen) if state.driver.is_healthy() && gen.completion_tokens > 0 => {
                    let _ = write_json_response(stream, 200, "{\"status\":\"ok\"}").await;
                }
                _ => {
                    let _ = write_json_response(stream, 503, "{\"status\":\"unhealthy\"}").await;
                }
            }
        }
        Err(JANGHT_ERR_BUSY | JANGHT_ERR_MEMORY_FLOOR) if state.driver.is_healthy() => {
            let _ = write_json_response(stream, 200, "{\"status\":\"ok\"}").await;
        }
        Err(_) => {
            let _ = write_json_response(stream, 503, "{\"status\":\"unhealthy\"}").await;
        }
    }
}
