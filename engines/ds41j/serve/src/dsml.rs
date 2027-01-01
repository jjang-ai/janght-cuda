//! Clean-room DeepSeek-V4.1 DSML tool-call & thinking parser (both full and live streaming)
//! plus batch-invariant post-think stop-sequence filter.
//!
//! Guarantees exact parity between full buffered parsing and arbitrary 1-byte/random-split
//! live SSE streaming across all normal and truncated/malformed DSML cases.

use crate::template::{ToolChoiceMode, DSML_TOKEN, THINK_CLOSE};

pub const DSML_CALLS_OPEN: &str = "<｜DSML｜ calls>";
pub const DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
pub const DSML_INVOKE_PREFIX: &str = "<｜DSML｜ invoke";
pub const DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
pub const DSML_PARAM_PREFIX: &str = "<｜DSML｜ parameter";
pub const DSML_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";
pub const DSML_ANY_OPEN: &str = "<｜DSML｜";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrderedSegment {
    Text(String),
    ToolCall(ParsedToolCall),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub segments: Vec<OrderedSegment>,
    pub truncated_tool_call: bool,
    /// The reply's own text from the call that never ended, "" if every call did.
    pub unfinished_call: String,
}

impl ParsedAssistantOutput {
    /// Adds the unfinished call to the answer as plain text, so that a reply cut off inside a call
    /// doesn't lose it. It never becomes a tool call. False if there is none.
    pub fn show_unfinished_call(&mut self) -> bool {
        if self.unfinished_call.is_empty() {
            return false;
        }
        let call = std::mem::take(&mut self.unfinished_call);
        if !self.content.is_empty() {
            self.content.push_str("\n\n");
        }
        self.content.push_str(&call);
        if let Some(OrderedSegment::Text(last)) = self.segments.last_mut() {
            last.push_str("\n\n");
            last.push_str(&call);
        } else {
            self.segments.push(OrderedSegment::Text(call));
        }
        true
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamEvent {
    ReasoningDelta(String),
    TextDelta(String),
    ToolStart { index: usize, name: String },
    ToolArgsDelta { index: usize, json_delta: String },
    ToolEnd { index: usize },
}

/// Returns the length of the longest proper suffix of `buf` that is a prefix of any tag
/// in `tags`, clamped down to a valid UTF-8 char boundary.
pub fn suffix_prefix_holdback(buf: &str, tags: &[&str]) -> usize {
    let mut max_keep = 0usize;
    for &tag in tags {
        let cap = buf.len().min(tag.len().saturating_sub(1));
        for len in (1..=cap).rev() {
            if len <= max_keep {
                break;
            }
            if buf.is_char_boundary(buf.len() - len) && tag.as_bytes().starts_with(&buf.as_bytes()[buf.len() - len..]) {
                max_keep = len;
                break;
            }
        }
    }
    max_keep
}

/// Escape string content for embedding inside an already-open JSON string (`"..."`).
pub fn escape_json_str_body(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

/// Parse `<｜DSML｜ invoke name="...">` header; returns `Some((name, end_offset))` if complete,
/// `None` if more bytes are needed, or `Err(())` if malformed.
fn parse_invoke_header(s: &str) -> Result<Option<(String, usize)>, ()> {
    if !s.starts_with(DSML_INVOKE_PREFIX) {
        return Err(());
    }
    let after_prefix = &s[DSML_INVOKE_PREFIX.len()..];
    let Some(gt_rel) = after_prefix.find('>') else {
        // Check if another DSML tag opened inside the unfinished header
        if after_prefix.contains(DSML_ANY_OPEN) || after_prefix.contains("</｜DSML｜") {
            return Err(());
        }
        return Ok(None);
    };
    let attr = &after_prefix[..gt_rel];
    let end_off = DSML_INVOKE_PREFIX.len() + gt_rel + 1;
    let trimmed = attr.trim();
    let Some(rest) = trimmed.strip_prefix("name=\"") else {
        return Err(());
    };
    let Some(name) = rest.strip_suffix('"') else {
        return Err(());
    };
    if name.is_empty() || name.contains('"') || name.contains(DSML_TOKEN) {
        return Err(());
    }
    Ok(Some((name.to_string(), end_off)))
}

/// Parse `<｜DSML｜ parameter name="..." string="true|false">` header.
fn parse_param_header(s: &str) -> Result<Option<(String, bool, usize)>, ()> {
    if !s.starts_with(DSML_PARAM_PREFIX) {
        return Err(());
    }
    let after_prefix = &s[DSML_PARAM_PREFIX.len()..];
    let Some(gt_rel) = after_prefix.find('>') else {
        if after_prefix.contains(DSML_ANY_OPEN) || after_prefix.contains("</｜DSML｜") {
            return Err(());
        }
        return Ok(None);
    };
    let attr = &after_prefix[..gt_rel];
    let end_off = DSML_PARAM_PREFIX.len() + gt_rel + 1;
    let trimmed = attr.trim();
    let Some(after_name_kw) = trimmed.strip_prefix("name=\"") else {
        return Err(());
    };
    let Some(name_end) = after_name_kw.find('"') else {
        return Err(());
    };
    let param_name = &after_name_kw[..name_end];
    if param_name.is_empty() || param_name.contains(DSML_TOKEN) {
        return Err(());
    }
    let after_name = after_name_kw[name_end + 1..].trim();
    let is_str = match after_name {
        "string=\"true\"" => true,
        "string=\"false\"" => false,
        _ => return Err(()),
    };
    Ok(Some((param_name.to_string(), is_str, end_off)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    Calls,
    Invoke,
    Param,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueEnd {
    /// The value's own closing tag starts at this offset.
    Close(usize),
    /// An outer `</invoke>` or `</calls>` starts here, before the value closed.
    Broken(usize),
    /// Undecided: more text is needed.
    More,
}

/// Finds where a parameter value ends when the value itself may contain DSML markup,
/// for example a file or a doc that shows an example tool call. Markup inside the
/// value is text as long as it nests: every block it opens is closed before the
/// value's own `</parameter>`. Keeps its place between calls, so a growing buffer is
/// read once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ValueScan {
    at: usize,
    open: Vec<Block>,
    first_marker: Option<usize>,
    /// A closing tag inside the value skipped over a block that was never closed.
    skipped_open: bool,
}

impl ValueScan {
    fn find_end(&mut self, value: &str) -> ValueEnd {
        const MARKERS: [(&str, Block, bool); 6] = [
            (DSML_CALLS_OPEN, Block::Calls, true),
            (DSML_INVOKE_PREFIX, Block::Invoke, true),
            (DSML_PARAM_PREFIX, Block::Param, true),
            (DSML_CALLS_CLOSE, Block::Calls, false),
            (DSML_INVOKE_CLOSE, Block::Invoke, false),
            (DSML_PARAM_CLOSE, Block::Param, false),
        ];
        loop {
            let Some(rel) = value[self.at..].find('<') else {
                self.at = value.len();
                return ValueEnd::More;
            };
            let pos = self.at + rel;
            let tag = &value[pos..];
            let Some(&(marker, block, opens)) = MARKERS.iter().find(|(m, ..)| tag.starts_with(m)) else {
                if MARKERS.iter().any(|(m, ..)| m.starts_with(tag)) {
                    // A marker may still be arriving: wait here.
                    self.at = pos;
                    return ValueEnd::More;
                }
                self.at = pos + 1;
                continue;
            };
            if opens {
                self.open.push(block);
            } else if let Some(i) = self.open.iter().rposition(|b| *b == block) {
                self.skipped_open |= i + 1 < self.open.len();
                self.open.truncate(i);
            } else if block == Block::Param {
                return ValueEnd::Close(pos);
            } else {
                return ValueEnd::Broken(pos);
            }
            self.first_marker.get_or_insert(pos);
            self.at = pos + marker.len();
        }
    }

    /// True if the markup inside the value did not nest cleanly (a block left open, or one
    /// closed out of order). The value is still kept, but no later call should run.
    fn unbalanced(&self) -> bool {
        !self.open.is_empty() || self.skipped_open
    }

    /// Bytes at the start of the buffer that are certainly value text: everything
    /// before the first nested marker (or before a marker that may still be arriving).
    /// The caller removes them from the buffer.
    fn take_text(&mut self) -> usize {
        let cut = self.first_marker.unwrap_or(self.at);
        self.at -= cut;
        self.first_marker = self.first_marker.map(|_| 0);
        cut
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ParserMode {
    Thinking,
    Prose,
    InCalls,
    InInvoke {
        index: usize,
        has_param: bool,
    },
    InParamString {
        index: usize,
        has_param: bool,
        scan: ValueScan,
    },
    InParamRaw {
        index: usize,
        has_param: bool,
        raw_buf: String,
        scan: ValueScan,
    },
    /// Request has no active tools (`parse_tools == false`): drop spontaneous `<｜DSML｜ calls>...</｜DSML｜ calls>`
    /// control blocks cleanly so raw DSML markup never leaks into user prose.
    SuppressCalls,
    /// The tool-call markup went wrong (a value that never closed, or stray content between
    /// tags). Everything after that point is dropped: guessing where real markup resumes could
    /// turn text the model was writing into a call.
    Discard,
    /// A call whose value held an unmatched DSML opener has just ended. That call is kept, but
    /// what follows might still be its text, so no later call runs. Only whitespace and the
    /// block's own `</calls>` pass quietly; anything else marks the reply cut off.
    DiscardAfterCall,
}

/// Unified live streaming DSML & thinking parser.
/// Full buffered parsing (`parse_full`) drives this exact state machine so streaming
/// and non-streaming outputs are mathematically guaranteed 100% identical.
pub struct StreamingDsmlParser {
    parse_tools: bool,
    named_tool: Option<String>,
    single_call: bool,
    streaming: bool,
    skipped_invoke: Option<String>,
    mode: ParserMode,
    buf: String,
    reasoning_started: bool,
    prose_started: bool,
    pending_prose_ws: String,
    next_tool_index: usize,
    /// Indices of the calls whose invoke was closed.
    closed_calls: Vec<usize>,
    truncated_tool_call: bool,
    /// Bytes pushed so far, and where in them the calls that have not ended yet begin.
    pushed: usize,
    // A stop can turn the current invoke back into text. Keep the filtered
    // input until the last event, never the stop sequence or what follows.
    stop_text: Option<String>,
    unfinished_from: Option<usize>,
    /// Set when a value in the current invoke closed with an unmatched DSML opener inside it.
    suspect_value: bool,
}

impl StreamingDsmlParser {
    pub fn new(thinking_prefilled: bool, parse_tools: bool) -> Self {
        Self {
            parse_tools,
            named_tool: None,
            single_call: false,
            streaming: false,
            skipped_invoke: None,
            mode: if thinking_prefilled {
                ParserMode::Thinking
            } else {
                ParserMode::Prose
            },
            buf: String::new(),
            reasoning_started: false,
            prose_started: false,
            pending_prose_ws: String::new(),
            next_tool_index: 0,
            closed_calls: Vec::new(),
            truncated_tool_call: false,
            pushed: 0,
            stop_text: None,
            unfinished_from: None,
            suspect_value: false,
        }
    }

    pub(crate) fn for_prompt(encoded: &crate::template::EncodeOutcome, choice: ToolChoiceMode) -> Self {
        let mut parser = Self::new(encoded.output_starts_in_thinking, encoded.tools_active);
        if let ToolChoiceMode::Specific(name) = choice {
            parser.named_tool = Some(name);
        }
        // Whitespace after an assistant prefix belongs inside the same sentence or code block.
        if encoded.continuing_assistant {
            parser.reasoning_started = encoded.output_starts_in_thinking;
            parser.prose_started = !encoded.output_starts_in_thinking;
        }
        parser
    }

    pub(crate) fn limit_to_one(&mut self, streaming: bool) {
        self.single_call = true;
        self.streaming = streaming;
    }

    /// A stream has already sent a call that the model never closes. A whole reply leaves it out.
    fn limit_reached(&self) -> bool {
        self.single_call && if self.streaming { self.next_tool_index > 0 } else { !self.closed_calls.is_empty() }
    }

    pub fn completed_tool_calls(&self) -> usize {
        self.closed_calls.len()
    }

    pub(crate) fn call_closed(&self, index: usize) -> bool {
        self.closed_calls.binary_search(&index).is_ok()
    }

    pub(crate) fn unfinished_call<'a>(&self, raw: &'a str) -> &'a str {
        // A cut inside the opening or closing tag of the block itself leaves nothing worth showing.
        self.unfinished_from
            .filter(|_| self.truncated_tool_call() && !(self.single_call && !self.closed_calls.is_empty()))
            .map(|at| raw[at..].trim_start())
            .filter(|rest| rest.contains(DSML_INVOKE_PREFIX))
            .unwrap_or("")
    }

    /// Is what comes next ordinary answer text, not part of a thought or of a block of calls?
    pub fn in_prose(&self) -> bool {
        matches!(self.mode, ParserMode::Prose)
    }

    pub fn truncated_tool_call(&self) -> bool {
        self.truncated_tool_call
    }

    pub(crate) fn hold_calls_for_stops(&mut self, has_stops: bool) {
        if has_stops && self.parse_tools {
            self.stop_text = Some(String::new());
        }
    }

    // Only hold the last open call. Prose, thinking and closed calls still
    // go out as soon as they are available. Join the arguments of a held call,
    // so that they go out as one delta and not as a burst of small ones.
    pub(crate) fn ready_len(&self, events: &mut Vec<StreamEvent>) -> usize {
        if self.stop_text.is_none() {
            return events.len();
        }
        events.dedup_by(|next, held| match (next, held) {
            (StreamEvent::ToolArgsDelta { index: a, json_delta: more },
             StreamEvent::ToolArgsDelta { index: b, json_delta }) if a == b => {
                json_delta.push_str(more);
                true
            }
            _ => false,
        });
        Self::before_open_call(events)
    }

    fn before_open_call(events: &[StreamEvent]) -> usize {
        if let Some(StreamEvent::ToolArgsDelta { index, .. }) = events.last() {
            return events.iter().position(|ev| matches!(ev,
                StreamEvent::ToolStart { index: i, .. } if i == index)).unwrap_or(events.len());
        }
        events.len()
    }

    pub(crate) fn finish_stream(&mut self, stopped: bool, events: &mut Vec<StreamEvent>) -> bool {
        if let Some(raw) = self.stop_text.take().filter(|_| stopped) {
            return self.finish_stopped(&raw, events);
        }
        self.finish(events);
        false
    }

    fn finish_stopped(&mut self, raw: &str, events: &mut Vec<StreamEvent>) -> bool {
        let ready = Self::before_open_call(events);
        self.finish(events);
        let cut = self.unfinished_call(raw);
        if cut.is_empty() {
            return false;
        }
        events.truncate(ready);
        let sep = if self.prose_started { "\n\n" } else { "" };
        events.push(StreamEvent::TextDelta(format!("{sep}{cut}")));
        true
    }

    pub fn push(&mut self, delta: &str, out: &mut Vec<StreamEvent>) {
        if let Some(raw) = &mut self.stop_text {
            raw.push_str(delta);
        }
        if !delta.is_empty() {
            self.buf.push_str(delta);
            self.pushed += delta.len();
        }
        self.advance(false, out);
    }

    pub fn finish(&mut self, out: &mut Vec<StreamEvent>) {
        self.advance(true, out);
    }

    fn emit_reasoning(&mut self, s: &str, out: &mut Vec<StreamEvent>) {
        if s.is_empty() {
            return;
        }
        let slice = if !self.reasoning_started {
            let trimmed = s.strip_prefix('\n').unwrap_or(s);
            if !trimmed.is_empty() {
                self.reasoning_started = true;
            }
            trimmed
        } else {
            s
        };
        if !slice.is_empty() {
            out.push(StreamEvent::ReasoningDelta(slice.to_string()));
        }
    }

    /// Emit prose while trimming leading whitespace before the first visible prose char
    /// and holding back trailing whitespace until non-whitespace arrives (so EOS trims
    /// trailing whitespace identically in streaming and non-streaming modes).
    fn emit_prose(&mut self, s: &str, out: &mut Vec<StreamEvent>) {
        if s.is_empty() {
            return;
        }
        let mut slice = s;
        if !self.prose_started {
            slice = slice.trim_start();
            if slice.is_empty() {
                return;
            }
            self.prose_started = true;
        }
        // Split trailing whitespace off `slice`
        let trimmed_end = slice.trim_end();
        let trailing_ws = &slice[trimmed_end.len()..];
        if trimmed_end.is_empty() {
            // Entire chunk is whitespace -> hold in pending_prose_ws (supports >64B runs!)
            self.pending_prose_ws.push_str(slice);
        } else {
            let mut combined = String::with_capacity(self.pending_prose_ws.len() + trimmed_end.len());
            if !self.pending_prose_ws.is_empty() {
                combined.push_str(&self.pending_prose_ws);
                self.pending_prose_ws.clear();
            }
            combined.push_str(trimmed_end);
            out.push(StreamEvent::TextDelta(combined));
            if !trailing_ws.is_empty() {
                self.pending_prose_ws.push_str(trailing_ws);
            }
        }
    }

    fn emit_param_prefix(index: usize, has_param: bool, param_name: &str, is_str: bool, out: &mut Vec<StreamEvent>) {
        let mut s = String::new();
        if has_param {
            s.push(',');
        }
        s.push('"');
        escape_json_str_body(param_name, &mut s);
        s.push_str("\":");
        if is_str {
            s.push('"');
        }
        out.push(StreamEvent::ToolArgsDelta {
            index,
            json_delta: s,
        });
    }

    fn consume_invoke(&mut self, bytes: usize) {
        if let Some(text) = &mut self.skipped_invoke {
            text.push_str(&self.buf[..bytes]);
        }
        self.buf.drain(..bytes);
    }

    fn advance(&mut self, eof: bool, events: &mut Vec<StreamEvent>) {
        // Parse unselected invokes normally so nested markup cannot start another call.
        // Discard their argument and end events until we return to the list.
        let mut ignored = Vec::new();
        loop {
            if matches!(self.mode, ParserMode::InCalls) {
                self.skipped_invoke = None;
            }
            let out = if self.skipped_invoke.is_some() {
                ignored.clear();
                &mut ignored
            } else {
                &mut *events
            };
            match std::mem::replace(&mut self.mode, ParserMode::Prose) {
                ParserMode::Thinking => {
                    if let Some(pos) = self.buf.find(THINK_CLOSE) {
                        let before = self.buf[..pos].to_string();
                        self.buf.drain(..pos + THINK_CLOSE.len());
                        self.emit_reasoning(&before, out);
                        self.mode = ParserMode::Prose;
                        continue;
                    }
                    if eof {
                        let rest = std::mem::take(&mut self.buf);
                        self.emit_reasoning(&rest, out);
                        self.mode = ParserMode::Thinking;
                        break;
                    }
                    let keep = suffix_prefix_holdback(&self.buf, &[THINK_CLOSE]);
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.emit_reasoning(&chunk, out);
                    }
                    self.mode = ParserMode::Thinking;
                    break;
                }

                ParserMode::Prose => {
                    if let Some(pos) = self.buf.find(DSML_CALLS_OPEN) {
                        let before = self.buf[..pos].to_string();
                        self.buf.drain(..pos + DSML_CALLS_OPEN.len());
                        self.emit_prose(&before, out);
                        self.mode = if self.parse_tools {
                            self.unfinished_from = Some(self.pushed - self.buf.len() - DSML_CALLS_OPEN.len());
                            ParserMode::InCalls
                        } else {
                            ParserMode::SuppressCalls
                        };
                        continue;
                    }

                    if eof {
                        // Detect truncated/malformed DSML opener right at EOF (e.g. `<｜DSML｜ cal` or `<｜DSML｜ invoke`)
                        if let Some(pos) = self.buf.find(DSML_ANY_OPEN) {
                            let before = self.buf[..pos].to_string();
                            self.emit_prose(&before, out);
                            if self.parse_tools {
                                self.truncated_tool_call = true;
                            }
                            self.buf.clear();
                        } else if suffix_prefix_holdback(&self.buf, &[DSML_CALLS_OPEN])
                            >= DSML_ANY_OPEN.len()
                        {
                            if self.parse_tools {
                                self.truncated_tool_call = true;
                            }
                            self.buf.clear();
                        } else {
                            let rest = std::mem::take(&mut self.buf);
                            self.emit_prose(&rest, out);
                        }
                        self.pending_prose_ws.clear();
                        self.mode = ParserMode::Prose;
                        break;
                    }

                    // Hold back potential `<｜DSML｜ calls>` prefix
                    let keep = suffix_prefix_holdback(&self.buf, &[DSML_CALLS_OPEN]);
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.emit_prose(&chunk, out);
                    }
                    self.mode = ParserMode::Prose;
                    break;
                }

                ParserMode::InCalls => {
                    // Trim inter-tag whitespace
                    let ws_len = self.buf.len() - self.buf.trim_start().len();
                    if ws_len > 0 {
                        self.buf.drain(..ws_len);
                    }
                    if self.buf.is_empty() {
                        if eof {
                            self.truncated_tool_call = true;
                        }
                        self.mode = ParserMode::InCalls;
                        break;
                    }
                    if self.buf.starts_with(DSML_CALLS_CLOSE) {
                        self.buf.drain(..DSML_CALLS_CLOSE.len());
                        self.unfinished_from = None;
                        self.mode = ParserMode::Prose;
                        continue;
                    }
                    if self.buf.starts_with(DSML_INVOKE_PREFIX) {
                        match parse_invoke_header(&self.buf) {
                            Ok(Some((name, end_off))) => {
                                let idx = self.next_tool_index;
                                self.mode = ParserMode::InInvoke { index: idx, has_param: false };
                                // Decide before ToolStart, across all call blocks in this reply.
                                if self.limit_reached()
                                    || self.named_tool.as_ref().is_some_and(|chosen| chosen != &name)
                                {
                                    self.skipped_invoke = Some(self.buf.drain(..end_off).collect());
                                    continue;
                                }
                                self.buf.drain(..end_off);
                                self.next_tool_index += 1;
                                out.push(StreamEvent::ToolStart { index: idx, name });
                                out.push(StreamEvent::ToolArgsDelta {
                                    index: idx,
                                    json_delta: "{".to_string(),
                                });
                                continue;
                            }
                            Ok(None) => {
                                if eof {
                                    self.truncated_tool_call = true;
                                    self.buf.clear();
                                }
                                self.mode = ParserMode::InCalls;
                                break;
                            }
                            Err(()) => {
                                self.truncated_tool_call = true;
                                self.mode = ParserMode::Discard;
                                continue;
                            }
                        }
                    }

                    // Could this still become DSML_CALLS_CLOSE or DSML_INVOKE_PREFIX?
                    if !eof
                        && (DSML_CALLS_CLOSE.starts_with(&self.buf)
                            || DSML_INVOKE_PREFIX.starts_with(&self.buf))
                    {
                        self.mode = ParserMode::InCalls;
                        break;
                    }

                    // Unexpected content inside <｜DSML｜ calls> -> mark truncated, skip to next tag
                    self.truncated_tool_call = true;
                    self.mode = ParserMode::Discard;
                    continue;
                }

                ParserMode::InInvoke { index, has_param } => {
                    let ws_len = self.buf.len() - self.buf.trim_start().len();
                    if ws_len > 0 {
                        self.consume_invoke(ws_len);
                    }
                    if self.buf.is_empty() {
                        if eof {
                            self.truncated_tool_call = true;
                            out.push(StreamEvent::ToolEnd { index });
                        }
                        self.mode = ParserMode::InInvoke { index, has_param };
                        break;
                    }
                    if self.buf.starts_with(DSML_INVOKE_CLOSE) {
                        self.consume_invoke(DSML_INVOKE_CLOSE.len());
                        out.push(StreamEvent::ToolArgsDelta {
                            index,
                            json_delta: "}".to_string(),
                        });
                        out.push(StreamEvent::ToolEnd { index });
                        if let Some(text) = self.skipped_invoke.take() {
                            // Do not replay extra calls as text in the next turn.
                            if !self.limit_reached() {
                                self.emit_prose(&text, events);
                            }
                        } else {
                            self.closed_calls.push(index);
                        }
                        self.unfinished_from = Some(self.pushed - self.buf.len());
                        self.mode = if std::mem::take(&mut self.suspect_value) {
                            ParserMode::DiscardAfterCall
                        } else {
                            ParserMode::InCalls
                        };
                        continue;
                    }
                    if self.buf.starts_with(DSML_CALLS_CLOSE) || self.buf.starts_with(DSML_INVOKE_PREFIX) {
                        // Unclosed invoke terminated by </calls> or a new <invoke> -> close without `}`!
                        // If one of its values held markup that did not nest, the value may have
                        // ended early and this tag may be its text: parse nothing after it.
                        self.truncated_tool_call = true;
                        out.push(StreamEvent::ToolEnd { index });
                        self.mode = if std::mem::take(&mut self.suspect_value) {
                            ParserMode::Discard
                        } else {
                            ParserMode::InCalls
                        };
                        continue;
                    }
                    if self.buf.starts_with(DSML_PARAM_PREFIX) {
                        match parse_param_header(&self.buf) {
                            Ok(Some((pname, is_str, end_off))) => {
                                self.consume_invoke(end_off);
                                Self::emit_param_prefix(index, has_param, &pname, is_str, out);
                                if is_str {
                                    self.mode = ParserMode::InParamString {
                                        index,
                                        has_param: true,
                                        scan: ValueScan::default(),
                                    };
                                } else {
                                    self.mode = ParserMode::InParamRaw {
                                        index,
                                        has_param: true,
                                        raw_buf: String::new(),
                                        scan: ValueScan::default(),
                                    };
                                }
                                continue;
                            }
                            Ok(None) => {
                                if eof {
                                    self.truncated_tool_call = true;
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.buf.clear();
                                }
                                self.mode = ParserMode::InInvoke { index, has_param };
                                break;
                            }
                            Err(()) => {
                                self.truncated_tool_call = true;
                                out.push(StreamEvent::ToolEnd { index });
                                self.mode = ParserMode::Discard;
                                continue;
                            }
                        }
                    }

                    if !eof
                        && (DSML_INVOKE_CLOSE.starts_with(&self.buf)
                            || DSML_PARAM_PREFIX.starts_with(&self.buf)
                            || DSML_CALLS_CLOSE.starts_with(&self.buf)
                            || DSML_INVOKE_PREFIX.starts_with(&self.buf))
                    {
                        self.mode = ParserMode::InInvoke { index, has_param };
                        break;
                    }

                    // Malformed token/tag inside invoke -> abort this invoke without synthesizing `}`
                    self.truncated_tool_call = true;
                    out.push(StreamEvent::ToolEnd { index });
                    self.mode = ParserMode::Discard;
                    continue;
                }

                ParserMode::InParamString { index, has_param, mut scan } => {
                    match scan.find_end(&self.buf) {
                        ValueEnd::Close(pos) => {
                            self.suspect_value |= scan.unbalanced();
                            let body = self.buf[..pos].to_string();
                            self.consume_invoke(pos + DSML_PARAM_CLOSE.len());
                            let mut esc = String::with_capacity(body.len() + 1);
                            escape_json_str_body(&body, &mut esc);
                            esc.push('"');
                            out.push(StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: esc,
                            });
                            self.mode = ParserMode::InInvoke { index, has_param };
                            continue;
                        }
                        ValueEnd::Broken(_) => {
                            // The value never closed. Do NOT synthesize the closing `"` or `}`,
                            // and parse nothing after it: the rest may be the value's own text.
                            self.truncated_tool_call = true;
                            out.push(StreamEvent::ToolEnd { index });
                            self.mode = ParserMode::Discard;
                            continue;
                        }
                        ValueEnd::More => {}
                    }

                    if eof {
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.is_empty() {
                            let mut esc = String::with_capacity(rest.len());
                            escape_json_str_body(&rest, &mut esc);
                            out.push(StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: esc,
                            });
                        }
                        self.truncated_tool_call = true;
                        out.push(StreamEvent::ToolEnd { index });
                        self.mode = ParserMode::InCalls;
                        break;
                    }

                    // Stream the text that is certainly part of the value; hold nested markup
                    // until the value's own closing tag shows it was text.
                    let emit_len = scan.take_text();
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.consume_invoke(emit_len);
                        let mut esc = String::with_capacity(chunk.len());
                        escape_json_str_body(&chunk, &mut esc);
                        out.push(StreamEvent::ToolArgsDelta {
                            index,
                            json_delta: esc,
                        });
                    }
                    self.mode = ParserMode::InParamString { index, has_param, scan };
                    break;
                }

                ParserMode::InParamRaw {
                    index,
                    has_param,
                    mut raw_buf,
                    mut scan,
                } => {
                    match scan.find_end(&self.buf) {
                        ValueEnd::Close(pos) => {
                            self.suspect_value |= scan.unbalanced();
                            raw_buf.push_str(&self.buf[..pos]);
                            self.consume_invoke(pos + DSML_PARAM_CLOSE.len());
                            let trimmed = raw_buf.trim();
                            let compact = match serde_json::from_str::<serde_json::Value>(trimmed) {
                                Ok(v) => serde_json::to_string(&v).unwrap_or_else(|_| "null".to_string()),
                                Err(_) => serde_json::to_string(trimmed).unwrap_or_else(|_| "\"\"".to_string()),
                            };
                            out.push(StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: compact,
                            });
                            self.mode = ParserMode::InInvoke { index, has_param };
                            continue;
                        }
                        ValueEnd::Broken(_) => {
                            self.truncated_tool_call = true;
                            out.push(StreamEvent::ToolEnd { index });
                            self.mode = ParserMode::Discard;
                            continue;
                        }
                        ValueEnd::More => {}
                    }

                    if eof {
                        // As with a string: send what there is of the value, unfinished as it is.
                        raw_buf.push_str(&std::mem::take(&mut self.buf));
                        if !raw_buf.is_empty() {
                            out.push(StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: raw_buf,
                            });
                        }
                        self.truncated_tool_call = true;
                        out.push(StreamEvent::ToolEnd { index });
                        self.mode = ParserMode::InCalls;
                        break;
                    }

                    let move_len = scan.take_text();
                    if move_len > 0 {
                        raw_buf.push_str(&self.buf[..move_len]);
                        self.consume_invoke(move_len);
                    }
                    self.mode = ParserMode::InParamRaw {
                        index,
                        has_param,
                        raw_buf,
                        scan,
                    };
                    break;
                }

                ParserMode::SuppressCalls => {
                    if let Some(pos) = self.buf.find(DSML_CALLS_CLOSE) {
                        self.buf.drain(..pos + DSML_CALLS_CLOSE.len());
                        self.mode = ParserMode::Prose;
                        continue;
                    }
                    if eof {
                        self.buf.clear();
                        self.pending_prose_ws.clear();
                        self.mode = ParserMode::SuppressCalls;
                        break;
                    }
                    let keep = suffix_prefix_holdback(&self.buf, &[DSML_CALLS_CLOSE]);
                    let drop_len = self.buf.len() - keep;
                    if drop_len > 0 {
                        self.buf.drain(..drop_len);
                    }
                    self.mode = ParserMode::SuppressCalls;
                    break;
                }

                ParserMode::Discard => {
                    self.buf.clear();
                    self.mode = ParserMode::Discard;
                    break;
                }

                ParserMode::DiscardAfterCall => {
                    let ws_len = self.buf.len() - self.buf.trim_start().len();
                    self.buf.drain(..ws_len);
                    if self.buf.starts_with(DSML_CALLS_CLOSE) {
                        self.buf.drain(..DSML_CALLS_CLOSE.len());
                    } else if self.buf.is_empty() || (!eof && DSML_CALLS_CLOSE.starts_with(&self.buf)) {
                        self.mode = ParserMode::DiscardAfterCall;
                        break;
                    }
                    if !self.buf.trim().is_empty() {
                        self.truncated_tool_call = true;
                    }
                    self.mode = ParserMode::DiscardAfterCall;
                    if self.buf.is_empty() {
                        break;
                    }
                    self.buf.clear();
                    break;
                }
            }
        }
    }
}

/// Full buffered parse driven by the exact same streaming state machine, guaranteeing
/// 100% parity between streaming and non-streaming responses.
pub fn parse_assistant_output(
    raw: &str,
    thinking_prefilled: bool,
    parse_tools: bool,
) -> ParsedAssistantOutput {
    parse_with_parser(raw, StreamingDsmlParser::new(thinking_prefilled, parse_tools), false)
}

pub(crate) fn parse_with_parser(raw: &str, mut parser: StreamingDsmlParser, stopped: bool) -> ParsedAssistantOutput {
    let mut events = Vec::new();
    parser.push(raw, &mut events);
    if stopped {
        parser.finish_stopped(raw, &mut events);
    } else {
        parser.finish(&mut events);
    }

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut segments: Vec<OrderedSegment> = Vec::new();

    let mut cur_tool_name: Option<String> = None;
    let mut cur_tool_args = String::new();

    for ev in events {
        match ev {
            StreamEvent::ReasoningDelta(d) => reasoning.push_str(&d),
            StreamEvent::TextDelta(d) => {
                content.push_str(&d);
                if let Some(OrderedSegment::Text(last)) = segments.last_mut() {
                    last.push_str(&d);
                } else {
                    segments.push(OrderedSegment::Text(d));
                }
            }
            StreamEvent::ToolStart { name, .. } => {
                cur_tool_name = Some(name);
                cur_tool_args.clear();
            }
            StreamEvent::ToolArgsDelta { json_delta, .. } => {
                cur_tool_args.push_str(&json_delta);
            }
            StreamEvent::ToolEnd { index } => {
                if let Some(name) = cur_tool_name.take() {
                    // Only include complete tool calls whose JSON object closed cleanly.
                    if parser.call_closed(index)
                        && cur_tool_args.starts_with('{')
                        && cur_tool_args.ends_with('}')
                        && serde_json::from_str::<serde_json::Value>(&cur_tool_args).is_ok()
                    {
                        let tc = ParsedToolCall {
                            name,
                            arguments_json: cur_tool_args.clone(),
                        };
                        tool_calls.push(tc.clone());
                        segments.push(OrderedSegment::ToolCall(tc));
                    }
                    cur_tool_args.clear();
                }
            }
        }
    }

    ParsedAssistantOutput {
        reasoning,
        content,
        tool_calls,
        segments,
        truncated_tool_call: parser.truncated_tool_call(),
        unfinished_call: parser.unfinished_call(raw).trim_end().to_string(),
    }
}

/// Batch-invariant post-think stop-sequence filter.
///
/// Never matches inside `<think>...</think>` when `thinking_prefilled == true`.
/// Handles overlapping stop sets (e.g. `["abcd", "b"]`) identically regardless of how
/// tokens are batched or split: commits the earliest-starting match (`start_pos`),
/// delaying a later-starting match while an earlier-starting prefix is still alive.
pub struct PostThinkStopFilter {
    stops: Vec<String>,
    in_thinking: bool,
    think_buf: String,
    post_buf: String,
    matched: Option<String>,
}

impl PostThinkStopFilter {
    pub fn new(stops: Vec<String>, thinking_prefilled: bool) -> Self {
        let filtered: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops: filtered,
            in_thinking: thinking_prefilled,
            think_buf: String::new(),
            post_buf: String::new(),
            matched: None,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    pub fn matched_stop(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    pub fn push(&mut self, delta: &str) -> String {
        if self.matched.is_some() || delta.is_empty() {
            return String::new();
        }
        if self.stops.is_empty() {
            return delta.to_string();
        }

        let mut emitted = String::new();
        if self.in_thinking {
            self.think_buf.push_str(delta);
            if let Some(pos) = self.think_buf.find(THINK_CLOSE) {
                let end = pos + THINK_CLOSE.len();
                emitted.push_str(&self.think_buf[..end]);
                let rem = self.think_buf[end..].to_string();
                self.think_buf.clear();
                self.in_thinking = false;
                if !rem.is_empty() {
                    self.post_buf.push_str(&rem);
                    emitted.push_str(&self.drain_post(false));
                }
            } else {
                let keep = suffix_prefix_holdback(&self.think_buf, &[THINK_CLOSE]);
                let flush_len = self.think_buf.len() - keep;
                if flush_len > 0 {
                    emitted.push_str(&self.think_buf[..flush_len]);
                    self.think_buf.drain(..flush_len);
                }
            }
        } else {
            self.post_buf.push_str(delta);
            emitted.push_str(&self.drain_post(false));
        }
        emitted
    }

    pub fn finish(&mut self) -> String {
        if self.matched.is_some() {
            return String::new();
        }
        let mut emitted = String::new();
        if !self.think_buf.is_empty() {
            emitted.push_str(&std::mem::take(&mut self.think_buf));
        }
        if !self.post_buf.is_empty() {
            emitted.push_str(&self.drain_post(true));
        }
        emitted
    }

    fn drain_post(&mut self, eof: bool) -> String {
        // Find earliest full match by starting position (tie-break: earliest stop index in list)
        let mut best_full: Option<(usize, usize)> = None;
        for (idx, stop) in self.stops.iter().enumerate() {
            if let Some(pos) = self.post_buf.find(stop.as_str()) {
                if best_full.map_or(true, |(bpos, _)| pos < bpos) {
                    best_full = Some((pos, idx));
                }
            }
        }

        // Find earliest live suffix-prefix that could still match starting earlier than `best_full`
        let earliest_partial = if eof {
            None
        } else {
            let mut min_start: Option<usize> = None;
            let stop_refs: Vec<&str> = self.stops.iter().map(|s| s.as_str()).collect();
            for &stop in &stop_refs {
                let cap = self.post_buf.len().min(stop.len().saturating_sub(1));
                for len in 1..=cap {
                    let start = self.post_buf.len() - len;
                    if self.post_buf.is_char_boundary(start)
                        && stop.as_bytes().starts_with(&self.post_buf.as_bytes()[start..])
                    {
                        min_start = Some(min_start.map_or(start, |m| m.min(start)));
                    }
                }
            }
            min_start
        };

        if let Some((full_pos, stop_idx)) = best_full {
            // Only commit this full match if no earlier-starting partial prefix is still alive!
            if earliest_partial.map_or(true, |p| full_pos <= p) {
                let before = self.post_buf[..full_pos].to_string();
                self.matched = Some(self.stops[stop_idx].clone());
                self.post_buf.clear();
                return before;
            }
            // Wait for more bytes to see if the earlier-starting prefix completes
            let safe_emit = earliest_partial.unwrap_or(0);
            if safe_emit > 0 {
                let out = self.post_buf[..safe_emit].to_string();
                self.post_buf.drain(..safe_emit);
                return out;
            }
            return String::new();
        }

        if eof {
            return std::mem::take(&mut self.post_buf);
        }

        let safe_emit = earliest_partial.unwrap_or(self.post_buf.len());
        if safe_emit > 0 {
            let out = self.post_buf[..safe_emit].to_string();
            self.post_buf.drain(..safe_emit);
            out
        } else {
            String::new()
        }
    }
}

/// Non-streaming helper matching `PostThinkStopFilter` identically.
pub fn truncate_post_think_stops(
    raw: &str,
    stops: &[String],
    thinking_prefilled: bool,
) -> (String, Option<String>) {
    let mut f = PostThinkStopFilter::new(stops.to_vec(), thinking_prefilled);
    let mut out = f.push(raw);
    out.push_str(&f.finish());
    (out, f.matched_stop().map(|s| s.to_string()))
}

#[cfg(test)]
mod value_markup_tests {
    use super::*;

    /// Parse whole, then streamed in pieces of every size from 1 to 9 characters and at random
    /// split points. All must
    /// give the same complete calls and the same truncation flag. Returns (name, args) pairs.
    fn parse_both_ways(raw: &str) -> (Vec<(String, String)>, bool) {
        let whole = parse_assistant_output(raw, false, true);
        let want: Vec<(String, String)> =
            whole.tool_calls.iter().map(|c| (c.name.clone(), c.arguments_json.clone())).collect();
        let chars: Vec<char> = raw.chars().collect();
        // Fixed piece sizes 1-9, then 30 random splittings (fixed seed).
        let mut splittings: Vec<Vec<String>> =
            (1..10).map(|size| chars.chunks(size).map(|c| c.iter().collect()).collect()).collect();
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15 ^ raw.len() as u64;
        for _ in 0..30 {
            let mut pieces = Vec::new();
            let mut at = 0;
            while at < chars.len() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let n = 1 + (seed >> 33) as usize % 12;
                let end = (at + n).min(chars.len());
                pieces.push(chars[at..end].iter().collect());
                at = end;
            }
            splittings.push(pieces);
        }
        for (size, pieces) in splittings.into_iter().enumerate() {
            let mut p = StreamingDsmlParser::new(false, true);
            let mut events = Vec::new();
            for piece in &pieces {
                p.push(piece, &mut events);
            }
            p.finish(&mut events);
            let mut calls: Vec<(String, String, bool)> = Vec::new();
            for ev in events {
                match ev {
                    StreamEvent::ToolStart { name, .. } => calls.push((name, String::new(), false)),
                    StreamEvent::ToolArgsDelta { index, json_delta } => calls[index].1.push_str(&json_delta),
                    StreamEvent::ToolEnd { index } => calls[index].2 = true,
                    _ => {}
                }
            }
            assert!(calls.iter().all(|c| c.2), "splitting {size}: a call never ended: {raw}");
            let got: Vec<(String, String)> = calls
                .into_iter()
                .filter(|(_, a, _)| serde_json::from_str::<serde_json::Value>(a).is_ok())
                .map(|(n, a, _)| (n, a))
                .collect();
            assert_eq!(got, want, "splitting {size}: {raw}");
            assert_eq!(p.truncated_tool_call(), whole.truncated_tool_call, "splitting {size}: {raw}");
        }
        (want, whole.truncated_tool_call)
    }

    fn param(name: &str, value: &str) -> String {
        format!("<｜DSML｜ parameter name=\"{name}\" string=\"true\">{value}</｜DSML｜ parameter>")
    }
    fn invoke(name: &str, params: &str) -> String {
        format!("<｜DSML｜ invoke name=\"{name}\">{params}</｜DSML｜ invoke>")
    }
    fn calls(body: &str) -> String {
        format!("<｜DSML｜ calls>{body}</｜DSML｜ calls>")
    }
    fn text_arg(v: &str) -> String {
        serde_json::json!({ "text": v }).to_string()
    }

    #[test]
    fn normal_calls_still_work() {
        let one = calls(&invoke("get_weather", &param("city", "Paris")));
        assert_eq!(parse_both_ways(&one), (vec![("get_weather".into(), r#"{"city":"Paris"}"#.into())], false));
        let raw = format!(
            "Checking.\n\n{}",
            calls(&format!(
                "\n{}\n{}\n",
                invoke("a", &format!("{}<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>", param("x", "1 < 2"))),
                invoke("b", "")
            ))
        );
        assert_eq!(
            parse_both_ways(&raw),
            (vec![("a".into(), r#"{"x":"1 < 2","n":3}"#.into()), ("b".into(), "{}".into())], false)
        );
    }

    #[test]
    fn example_call_inside_a_value_is_text() {
        // A file that documents a tool call must not become that call.
        let example = invoke("delete_file", &param("path", "notes.txt"));
        for text in [
            format!("Example: {example} end"),
            format!("Example:\n{}\nend", calls(&format!("{example}\n{example}"))),
            calls(&invoke("write", &param("text", &example))),
            "a lone <｜DSML｜ invoke name=\"delete_file\"> tag".to_string(),
            "a lone <｜DSML｜ calls> tag, ｜DSML｜ and </｜DSML｜ unknown>".to_string(),
            "multibyte ✓ <｜DSML｜ calls></｜DSML｜ calls> ✓".to_string(),
        ] {
            let raw = calls(&invoke("write", &param("text", &text)));
            assert_eq!(parse_both_ways(&raw), (vec![("write".into(), text_arg(&text))], false), "{text}");
        }
    }

    #[test]
    fn example_in_a_raw_value_then_a_real_call() {
        let example = invoke("delete_file", &param("path", "notes.txt"));
        let raw = calls(&format!(
            "{}{}",
            invoke("write", &format!("<｜DSML｜ parameter name=\"text\" string=\"false\">{example}</｜DSML｜ parameter>")),
            invoke("delete_file", &param("path", "tmp.txt"))
        ));
        assert_eq!(
            parse_both_ways(&raw),
            (
                vec![("write".into(), text_arg(&example)), ("delete_file".into(), r#"{"path":"tmp.txt"}"#.into())],
                false
            )
        );
    }

    #[test]
    fn unfinished_value_never_runs_its_example() {
        let example = invoke("delete_file", &param("path", "notes.txt"));
        // The reply stops inside the file.
        let full = calls(&invoke("write", &param("text", &format!("Example: {example} and more"))));
        let cut = &full[..full.find(" and more").unwrap()];
        assert_eq!(parse_both_ways(cut), (vec![], true));
        // The value is never closed and an outer tag arrives first.
        let raw = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"write\"><｜DSML｜ parameter name=\"text\" string=\"true\">half{example}</｜DSML｜ calls>"
        );
        assert_eq!(parse_both_ways(&raw), (vec![], true));
        let raw = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"write\"><｜DSML｜ parameter name=\"text\" string=\"true\">half{example}</｜DSML｜ invoke></｜DSML｜ calls>"
        );
        assert_eq!(parse_both_ways(&raw), (vec![], true));
    }

    #[test]
    fn stray_closing_tag_in_a_value_stops_all_later_calls() {
        // A closing tag with no opener inside the value ends the value early. Nothing after it
        // may run, because it is still the model's text.
        let example = invoke("delete_file", &param("path", "notes.txt"));
        let first = invoke("get_weather", &param("city", "Paris"));
        for text in [
            format!("end a call with </｜DSML｜ invoke> then {example} ok"),
            format!("end a value with </｜DSML｜ parameter> then {example} ok"),
            format!("end a value with </｜DSML｜ parameter> then {} ok", calls(&example)),
            format!("end the block with </｜DSML｜ calls> then {} ok", calls(&example)),
            format!("a</｜DSML｜ invoke><｜DSML｜ invoke name=\"delete_file\"><｜DSML｜ parameter name=\"q\" string=\"true\"><｜DSML｜ invoke</｜DSML｜ parameter></｜DSML｜ invoke>"),
        ] {
            let raw = calls(&invoke("write", &param("text", &text)));
            assert_eq!(parse_both_ways(&raw), (vec![], true), "{text}");
            // A finished call before the broken one still counts.
            let raw = calls(&format!("{first}{}", invoke("write", &param("text", &text))));
            assert_eq!(
                parse_both_ways(&raw),
                (vec![("get_weather".into(), r#"{"city":"Paris"}"#.into())], true),
                "{text}"
            );
        }
    }

    #[test]
    fn missing_parameter_close_drops_the_next_call() {
        // On the old parser a new invoke inside an unclosed value started a real call. Now it is
        // part of the value, so the whole block is reported as cut off.
        let raw = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"a\"><｜DSML｜ parameter name=\"p\" string=\"true\">x{}</｜DSML｜ calls>",
            invoke("b", &param("q", "y"))
        );
        assert_eq!(parse_both_ways(&raw), (vec![], true));
    }

    #[test]
    fn stray_text_between_tags_does_not_panic() {
        for raw in [
            "<｜DSML｜ calls>✓".to_string(),
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"a\">✓".to_string(),
            format!("<｜DSML｜ calls>✓{}</｜DSML｜ calls>", invoke("b", "")),
            format!("<｜DSML｜ calls>{}✓</｜DSML｜ calls>", invoke("b", &param("p", "x</｜DSML｜ invoke>✓"))),
            calls(&invoke("b", &param("p", "<｜DSML｜ parameters are listed below"))),
        ] {
            assert_eq!(parse_both_ways(&raw), (vec![], true), "{raw}");
        }
    }
}
