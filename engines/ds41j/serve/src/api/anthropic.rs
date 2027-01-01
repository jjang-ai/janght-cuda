//! Anthropic Messages API endpoints:
//! - `POST /v1/messages` & `POST /anthropic/v1/messages` (JSON + live SSE)
//! - `POST /v1/messages/count_tokens` & `POST /anthropic/v1/messages/count_tokens`

use crate::api::{collect_generation, GenError, ServerState, SsePacer};
use crate::driver::compute_wait_step_cap;
use crate::dsml::{
    parse_with_parser, OrderedSegment, PostThinkStopFilter, StreamEvent, StreamingDsmlParser,
};
use crate::ffi::{
    SubmitSpec, JANGHT_ERR_BAD_ARG, JANGHT_ERR_BUSY, JANGHT_ERR_MEMORY_FLOOR,
    JANGHT_STOP_CANCELLED, JANGHT_STOP_EOS,
};
use crate::http::{
    write_json_response, ParsedHttpRequest, PeerDisconnectCheck,
    PEER_CHECK_INTERVAL,
};
use crate::params::{
    clamp_max_tokens_to_context, parse_anthropic_stops, parse_bool_field, parse_cache_controls,
    parse_chat_conversation, parse_explicit_max_tokens, parse_json_strict, parse_render_opts,
    parse_sampling, parse_tool_choice, parse_tools, resolve_anthropic_cache_breakpoint,
    resolve_anthropic_thinking,
};
use crate::template::encode_messages_1214_with_opts;
use crate::tokenizer::StreamingUtf8Decoder;
use crate::vision::{prepare_request_images, VisionError};
use serde_json::{json, Map, Value};
use std::sync::Arc;
use std::time::Instant;
use tokio::io::{AsyncRead, AsyncWrite};

fn anthropic_error_json(err_type: &str, msg: &str) -> String {
    json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": msg,
        }
    })
    .to_string()
}

fn anthropic_usage(
    prompt_len: usize,
    cached_tokens: u32,
    output_tokens: usize,
    emit_cache_creation: bool,
    cache_breakpoint: u32,
) -> Value {
    let cached = cached_tokens as usize;
    if emit_cache_creation {
        let target_bp = if cache_breakpoint > 0 {
            cache_breakpoint as usize
        } else {
            prompt_len
        };
        let cache_creation = target_bp.saturating_sub(cached);
        let input_tokens = prompt_len
            .saturating_sub(cached)
            .saturating_sub(cache_creation);
        json!({
            "input_tokens": input_tokens,
            "cache_creation_input_tokens": cache_creation,
            "cache_read_input_tokens": cached,
            "output_tokens": output_tokens,
        })
    } else if cached > 0 {
        json!({
            "input_tokens": prompt_len.saturating_sub(cached),
            "cache_read_input_tokens": cached,
            "output_tokens": output_tokens,
        })
    } else {
        json!({
            "input_tokens": prompt_len,
            "output_tokens": output_tokens,
        })
    }
}

fn anthropic_stop_reason<'a>(
    matched_stop: Option<&'a str>,
    truncated_tool_call: bool,
    completed_tool_calls: usize,
    finish_reason_code: u8,
) -> (&'static str, Option<&'a str>) {
    if let Some(seq) = matched_stop {
        ("stop_sequence", Some(seq))
    } else if truncated_tool_call {
        ("max_tokens", None)
    } else if completed_tool_calls > 0 && finish_reason_code != JANGHT_STOP_CANCELLED {
        ("tool_use", None)
    } else if finish_reason_code == JANGHT_STOP_EOS {
        ("end_turn", None)
    } else {
        ("max_tokens", None)
    }
}

pub async fn handle_count_tokens<S: AsyncRead + AsyncWrite + Unpin>(
    state: &Arc<ServerState>,
    body: &[u8],
    stream: &mut S,
) {
    let val = match parse_json_strict(body) {
        Ok(v) => v,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };
    let Some(root) = val.as_object() else {
        let _ = write_json_response(
            stream,
            400,
            &anthropic_error_json("invalid_request_error", "request body must be a JSON object"),
        )
        .await;
        return;
    };

    let (thinking_enabled, reasoning_effort) = resolve_anthropic_thinking(root);
    let tools = match parse_tools(root) {
        Ok(t) => t,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };
    let tool_choice = match parse_tool_choice(root) {
        Ok(tc) => tc,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };
    let conv = match parse_chat_conversation(root, state.vision_enabled, true) {
        Ok(c) => c,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };

    let mut prepared_images = if conv.images.is_empty() {
        Vec::new()
    } else {
        match prepare_request_images(&conv.images) {
            Ok(imgs) => imgs,
            Err(VisionError::BadRequest(msg)) => {
                let _ = write_json_response(
                    stream,
                    400,
                    &anthropic_error_json("invalid_request_error", &msg),
                )
                .await;
                return;
            }
            Err(VisionError::Overloaded(msg)) => {
                let _ = write_json_response(
                    stream,
                    529,
                    &anthropic_error_json("overloaded_error", &msg),
                )
                .await;
                return;
            }
        }
    };

    let render_opts = parse_render_opts(root);
    let encoded = match encode_messages_1214_with_opts(
        &conv.messages,
        &tools,
        &tool_choice,
        thinking_enabled,
        reasoning_effort,
        true,
        render_opts,
    ) {
        Ok(e) => e,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };

    let prompt_ids = if prepared_images.is_empty() {
        match state.tokenizer.encode_prompt(&encoded.prompt) {
            Ok(ids) => ids,
            Err(e) => {
                let _ = write_json_response(
                    stream,
                    400,
                    &anthropic_error_json("invalid_request_error", &e),
                )
                .await;
                return;
            }
        }
    } else {
        match state
            .tokenizer
            .encode_prompt_vl(&encoded.prompt, &mut prepared_images)
        {
            Ok(ids) => ids,
            Err(e) => {
                let _ = write_json_response(
                    stream,
                    400,
                    &anthropic_error_json("invalid_request_error", &e),
                )
                .await;
                return;
            }
        }
    };

    let resp = json!({ "input_tokens": prompt_ids.len() });
    let _ = write_json_response(stream, 200, &resp.to_string()).await;
}

pub async fn handle_messages<S: AsyncRead + AsyncWrite + Unpin + PeerDisconnectCheck>(
    state: &Arc<ServerState>,
    req: &ParsedHttpRequest,
    stream: &mut S,
) {
    let val = match parse_json_strict(&req.body) {
        Ok(v) => v,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };
    let Some(root) = val.as_object() else {
        let _ = write_json_response(
            stream,
            400,
            &anthropic_error_json("invalid_request_error", "request body must be a JSON object"),
        )
        .await;
        return;
    };

    let want_stream = match parse_bool_field(root, "stream", false) {
        Ok(b) => b,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_anthropic_json()).await;
            return;
        }
    };
    let sampling = match parse_sampling(root) {
        Ok(s) => s,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_anthropic_json()).await;
            return;
        }
    };
    let (thinking_enabled, reasoning_effort) = resolve_anthropic_thinking(root);
    let cache_ctrl = match parse_cache_controls(root) {
        Ok(c) => c,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_anthropic_json()).await;
            return;
        }
    };
    let stops = match parse_anthropic_stops(root) {
        Ok(s) => s,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_anthropic_json()).await;
            return;
        }
    };
    let explicit_max = match parse_explicit_max_tokens(root, &["max_tokens"]) {
        Ok(m) => m,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_anthropic_json()).await;
            return;
        }
    };

    let tools = match parse_tools(root) {
        Ok(t) => t,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };
    let tool_choice = match parse_tool_choice(root) {
        Ok(tc) => tc,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };
    let conv = match parse_chat_conversation(root, state.vision_enabled, true) {
        Ok(c) => c,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };

    let mut prepared_images = if conv.images.is_empty() {
        Vec::new()
    } else {
        match prepare_request_images(&conv.images) {
            Ok(imgs) => imgs,
            Err(VisionError::BadRequest(msg)) => {
                let _ = write_json_response(
                    stream,
                    400,
                    &anthropic_error_json("invalid_request_error", &msg),
                )
                .await;
                return;
            }
            Err(VisionError::Overloaded(msg)) => {
                let _ = write_json_response(
                    stream,
                    529,
                    &anthropic_error_json("overloaded_error", &msg),
                )
                .await;
                return;
            }
        }
    };

    let render_opts = parse_render_opts(root);
    let encoded = match encode_messages_1214_with_opts(
        &conv.messages,
        &tools,
        &tool_choice,
        thinking_enabled,
        reasoning_effort,
        true, // Anthropic automatically enables trailing assistant prefill
        render_opts,
    ) {
        Ok(e) => e,
        Err(e) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", &e),
            )
            .await;
            return;
        }
    };

    let prompt_ids = if prepared_images.is_empty() {
        match state.tokenizer.encode_prompt(&encoded.prompt) {
            Ok(ids) => ids,
            Err(e) => {
                let _ = write_json_response(
                    stream,
                    400,
                    &anthropic_error_json("invalid_request_error", &e),
                )
                .await;
                return;
            }
        }
    } else {
        match state
            .tokenizer
            .encode_prompt_vl(&encoded.prompt, &mut prepared_images)
        {
            Ok(ids) => ids,
            Err(e) => {
                let _ = write_json_response(
                    stream,
                    400,
                    &anthropic_error_json("invalid_request_error", &e),
                )
                .await;
                return;
            }
        }
    };

    let prompt_len = prompt_ids.len();
    let requested_max = explicit_max.unwrap_or(8_192);
    let max_tokens = match clamp_max_tokens_to_context(requested_max, prompt_len, state.max_model_len()) {
        Ok(m) => m,
        Err(_) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", "prompt exceeds max_model_len"),
            )
            .await;
            return;
        }
    };

    let (has_cache_control, cache_breakpoint) = resolve_anthropic_cache_breakpoint(
        root,
        &conv,
        &tools,
        &tool_choice,
        thinking_enabled,
        reasoning_effort,
        render_opts,
        &prompt_ids,
        &state.tokenizer,
        cache_ctrl.bypass_cache,
    );
    let emit_cache_creation = has_cache_control && !cache_ctrl.bypass_cache;

    let spec = SubmitSpec {
        request_id: 0,
        seed: sampling.seed,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        min_p: sampling.min_p,
        repetition_penalty: sampling.repetition_penalty,
        presence_penalty: sampling.presence_penalty,
        frequency_penalty: sampling.frequency_penalty,
        max_tokens,
        reasoning_effort,
        thinking_enabled,
        cache_salt_hash: cache_ctrl.cache_salt_hash,
        ignore_eos: cache_ctrl.ignore_eos,
        bypass_cache: cache_ctrl.bypass_cache,
        cache_breakpoint,
    };

    let ack = match state.driver.submit_checked(spec, prompt_ids, prepared_images, None, stream.queued_peer_check()) {
        Ok(a) => a,
        Err(_) if stream.is_peer_closed() => return,
        Err(JANGHT_ERR_BAD_ARG) => {
            let _ = write_json_response(
                stream,
                400,
                &anthropic_error_json("invalid_request_error", "invalid request parameters"),
            )
            .await;
            return;
        }
        Err(JANGHT_ERR_BUSY | JANGHT_ERR_MEMORY_FLOOR) => {
            let _ = write_json_response(
                stream,
                529,
                &anthropic_error_json("overloaded_error", "engine busy"),
            )
            .await;
            return;
        }
        Err(rc) => {
            let _ = write_json_response(
                stream,
                500,
                &anthropic_error_json("api_error", &format!("engine submit failed (rc={rc})")),
            )
            .await;
            return;
        }
    };

    let req_id = ack.request_id;
    let cached_tokens = ack.cached_tokens;
    let msg_id = format!("msg_ds41_{req_id}");
    let model = state.anthropic_model_name();

    let mut parser = StreamingDsmlParser::for_prompt(&encoded, tool_choice);
    if root.get("tool_choice").and_then(|c| c.get("disable_parallel_tool_use")) == Some(&Value::Bool(true)) {
        parser.limit_to_one(want_stream);
    }
    if !want_stream {
        match collect_generation(
            state,
            stream,
            ack,
            prompt_len,
            max_tokens,
            stops,
            encoded.output_starts_in_thinking,
            state.req_timeout,
        )
        .await
        {
            Ok(gen) => {
                let mut parsed = parse_with_parser(&gen.raw_text, parser, gen.matched_stop.is_some());
                if gen.matched_stop.is_none() {
                    parsed.show_unfinished_call();
                }
                let (stop_reason, stop_seq) = anthropic_stop_reason(
                    gen.matched_stop.as_deref(),
                    parsed.truncated_tool_call,
                    parsed.tool_calls.len(),
                    gen.finish_reason_code,
                );

                let mut content_blocks: Vec<Value> = Vec::new();
                if !parsed.reasoning.is_empty() {
                    content_blocks.push(json!({
                        "type": "thinking",
                        "thinking": parsed.reasoning,
                    }));
                }
                let mut tool_idx = 0usize;
                for seg in &parsed.segments {
                    match seg {
                        OrderedSegment::Text(t) if !t.is_empty() => {
                            content_blocks.push(json!({
                                "type": "text",
                                "text": t,
                            }));
                        }
                        OrderedSegment::ToolCall(tc) => {
                            let input_val: Value = serde_json::from_str(&tc.arguments_json)
                                .unwrap_or_else(|_| Value::Object(Map::new()));
                            content_blocks.push(json!({
                                "type": "tool_use",
                                "id": format!("toolu_{req_id}_{tool_idx}"),
                                "name": tc.name,
                                "input": input_val,
                            }));
                            tool_idx += 1;
                        }
                        _ => {}
                    }
                }
                if content_blocks.is_empty() {
                    content_blocks.push(json!({ "type": "text", "text": "" }));
                }

                let mut resp = Map::new();
                resp.insert("id".to_string(), json!(msg_id));
                resp.insert("type".to_string(), json!("message"));
                resp.insert("role".to_string(), json!("assistant"));
                resp.insert("model".to_string(), json!(model));
                resp.insert("content".to_string(), Value::Array(content_blocks));
                resp.insert("stop_reason".to_string(), json!(stop_reason));
                if let Some(seq) = stop_seq {
                    resp.insert("stop_sequence".to_string(), json!(seq));
                }
                resp.insert(
                    "usage".to_string(),
                    anthropic_usage(
                        prompt_len,
                        cached_tokens,
                        gen.completion_tokens,
                        emit_cache_creation,
                        cache_breakpoint,
                    ),
                );
                let _ = write_json_response(stream, 200, &Value::Object(resp).to_string()).await;
            }
            Err(GenError::Disconnected) => {}
            Err(err) => {
                let _ = write_json_response(
                    stream,
                    500,
                    &anthropic_error_json("api_error", &err.message()),
                )
                .await;
            }
        }
        return;
    }

    // Live Anthropic SSE streaming
    if req.write_sse_headers(stream).await.is_err() {
        state.driver.cancel(req_id);
        return;
    }

    let mut sse_pacer = SsePacer::from_env();
    macro_rules! send_anth {
        ($ev:expr, $payload:expr) => {{
            if $ev == "content_block_delta" {
                sse_pacer.pace_before_delta(state.driver.active_prefills()).await;
            }
            let frame = format!("event: {}\ndata: {}\n\n", $ev, $payload);
            if req.write_sse_frame(stream, frame.as_bytes(), $ev == "message_stop").await.is_err() {
                state.driver.cancel(req_id);
                return;
            }
        }};
    }

    let mut usage = anthropic_usage(
        prompt_len,
        cached_tokens,
        0,
        emit_cache_creation,
        cache_breakpoint,
    );
    send_anth!(
        "message_start",
        json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": usage,
            }
        })
    );

    #[derive(PartialEq, Eq)]
    enum OpenBlock {
        None,
        Thinking(usize),
        Text(usize),
        Tool(usize),
    }

    let mut ack = ack;
    let deadline = Instant::now() + state.stream_timeout;
    let wait_step_cap = compute_wait_step_cap(prompt_len, max_tokens);
    let eos_id = state.tokenizer.eos_token_id();
    let has_stops = stops.iter().any(|s| !s.is_empty());
    parser.hold_calls_for_stops(has_stops);
    let mut stop_filter = PostThinkStopFilter::new(stops, encoded.output_starts_in_thinking);
    let mut decoder = StreamingUtf8Decoder::new();

    let mut next_block_idx: usize = 0;
    let mut open_block = OpenBlock::None;
    let mut any_block_emitted = false;
    let mut completion_tokens = 0usize;
    let mut finish_reason_code: u8 = 0;
    let mut steps_seen = 0usize;
    let mut finished = false;
    let mut stream_err: Option<GenError> = None;
    let mut events_buf: Vec<StreamEvent> = Vec::new();
    let mut token_delta = String::new();

    macro_rules! close_open_block {
        () => {{
            match std::mem::replace(&mut open_block, OpenBlock::None) {
                OpenBlock::None => {}
                OpenBlock::Thinking(i) | OpenBlock::Text(i) | OpenBlock::Tool(i) => {
                    send_anth!(
                        "content_block_stop",
                        json!({"type": "content_block_stop", "index": i})
                    );
                }
            }
        }};
    }

    macro_rules! flush_events {
        () => {{
            let ready = parser.ready_len(&mut events_buf);
            for ev in events_buf.drain(..ready) {
                match ev {
                    StreamEvent::ReasoningDelta(d) if !d.is_empty() => {
                        let bidx = match open_block {
                            OpenBlock::Thinking(i) => i,
                            _ => {
                                close_open_block!();
                                let i = next_block_idx;
                                next_block_idx += 1;
                                any_block_emitted = true;
                                send_anth!(
                                    "content_block_start",
                                    json!({
                                        "type": "content_block_start",
                                        "index": i,
                                        "content_block": {"type": "thinking", "thinking": ""},
                                    })
                                );
                                open_block = OpenBlock::Thinking(i);
                                i
                            }
                        };
                        send_anth!(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": bidx,
                                "delta": {"type": "thinking_delta", "thinking": d},
                            })
                        );
                    }
                    StreamEvent::TextDelta(d) if !d.is_empty() => {
                        let bidx = match open_block {
                            OpenBlock::Text(i) => i,
                            _ => {
                                close_open_block!();
                                let i = next_block_idx;
                                next_block_idx += 1;
                                any_block_emitted = true;
                                send_anth!(
                                    "content_block_start",
                                    json!({
                                        "type": "content_block_start",
                                        "index": i,
                                        "content_block": {"type": "text", "text": ""},
                                    })
                                );
                                open_block = OpenBlock::Text(i);
                                i
                            }
                        };
                        send_anth!(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": bidx,
                                "delta": {"type": "text_delta", "text": d},
                            })
                        );
                    }
                    StreamEvent::ToolStart { index, name } => {
                        close_open_block!();
                        let i = next_block_idx;
                        next_block_idx += 1;
                        any_block_emitted = true;
                        send_anth!(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": i,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": format!("toolu_{req_id}_{index}"),
                                    "name": name,
                                    "input": {},
                                }
                            })
                        );
                        open_block = OpenBlock::Tool(i);
                    }
                    StreamEvent::ToolArgsDelta { json_delta, .. } if !json_delta.is_empty() => {
                        if let OpenBlock::Tool(bidx) = open_block {
                            send_anth!(
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": bidx,
                                    "delta": {"type": "input_json_delta", "partial_json": json_delta},
                                })
                            );
                        }
                    }
                    StreamEvent::ToolEnd { .. } => {
                        if matches!(open_block, OpenBlock::Tool(_)) {
                            close_open_block!();
                        }
                    }
                    _ => {}
                }
            }
        }};
    }

    while !finished {
        let now = Instant::now();
        if now >= deadline {
            state.driver.cancel(req_id);
            stream_err = Some(GenError::Timeout);
            break;
        }
        let wait_for = (deadline - now).min(PEER_CHECK_INTERVAL);
        match tokio::time::timeout(wait_for, ack.rx.recv()).await {
            Err(_) => {
                if stream.is_peer_closed() {
                    state.driver.cancel(req_id);
                    return;
                }
                continue;
            }
            Ok(None) => {
                state.driver.cancel(req_id);
                stream_err = Some(GenError::Engine(-6));
                break;
            }
            Ok(Some(Err(rc))) => {
                stream_err = Some(GenError::Engine(rc));
                break;
            }
            Ok(Some(Ok(batch))) => {
                steps_seen += 1;
                if steps_seen > wait_step_cap {
                    state.driver.cancel(req_id);
                    stream_err = Some(GenError::Timeout);
                    break;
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
                        if !token_delta.is_empty() {
                            if has_stops {
                                let piece = stop_filter.push(&token_delta);
                                if !piece.is_empty() {
                                    parser.push(&piece, &mut events_buf);
                                }
                                if stop_filter.matched_stop().is_some() {
                                    state.driver.cancel(req_id);
                                    finish_reason_code = JANGHT_STOP_EOS;
                                    finished = true;
                                    break;
                                }
                            } else {
                                parser.push(&token_delta, &mut events_buf);
                            }
                        }
                    }
                    if ev.finished != 0 {
                        finish_reason_code = ev.stop_reason;
                        finished = true;
                        break;
                    }
                }
                flush_events!();
            }
        }
    }

    if let Some(err) = stream_err {
        let frame = format!(
            "event: error\ndata: {}\n\n",
            anthropic_error_json("api_error", &err.message())
        );
        let _ = req.write_sse_frame(stream, frame.as_bytes(), true).await;
        return;
    }

    token_delta.clear();
    decoder.finish(&mut token_delta);
    if has_stops {
        if stop_filter.matched_stop().is_none() {
            if !token_delta.is_empty() {
                let p = stop_filter.push(&token_delta);
                if !p.is_empty() {
                    parser.push(&p, &mut events_buf);
                }
            }
            let tail = stop_filter.finish();
            if !tail.is_empty() {
                parser.push(&tail, &mut events_buf);
            }
        }
    } else if !token_delta.is_empty() {
        parser.push(&token_delta, &mut events_buf);
    }
    parser.finish_stream(stop_filter.matched_stop().is_some(), &mut events_buf);
    flush_events!();
    close_open_block!();

    // If empty EOS produced zero blocks, emit an empty text block lifecycle
    if !any_block_emitted {
        send_anth!(
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        );
        send_anth!(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": ""}})
        );
        send_anth!(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": 0})
        );
    }

    let (stop_reason, stop_seq) = anthropic_stop_reason(
        stop_filter.matched_stop(),
        parser.truncated_tool_call(),
        parser.completed_tool_calls(),
        finish_reason_code,
    );
    let mut delta_obj = Map::new();
    delta_obj.insert("stop_reason".to_string(), json!(stop_reason));
    if let Some(seq) = stop_seq {
        delta_obj.insert("stop_sequence".to_string(), json!(seq));
    }
    usage["output_tokens"] = json!(completion_tokens);
    send_anth!(
        "message_delta",
        json!({
            "type": "message_delta",
            "delta": Value::Object(delta_obj),
            "usage": usage,
        })
    );
    send_anth!("message_stop", json!({"type": "message_stop"}));
}
