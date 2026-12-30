use crate::config::{is_loopback_url, ProviderConfig, ProviderKind};
use crate::state::{ChatMessage, Role};
use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const DISCOVER_READ_TIMEOUT: Duration = Duration::from_secs(15);
const MIN_FIRST_TOKEN_TIMEOUT_SECS: u64 = 15;
const OPEN_THINK_TAG: &str = "<think>";
const CLOSE_THINK_TAG: &str = "</think>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmStreamEvent {
    RouteResolved {
        provider: String,
        rule: crate::routing::RoutingRule,
    },
    Fallback {
        from_provider: String,
        to_provider: String,
        reason: String,
    },
    ModelResolved(String),
    ConversationId(String),
    ReasoningDelta(String),
    ContentDelta(String),
    Done,
    Error(String),
}

pub struct RoutedStreamRequest {
    pub config: crate::config::Config,
    pub env_cache: Arc<crate::routing::EnvProbeCache>,
    pub manual_provider: String,
    pub manual_model: Option<String>,
    pub agy_conversation_id: Option<String>,
    pub messages: Vec<ChatMessage>,
}

#[derive(Clone, Default)]
pub struct StreamAbortHandle {
    aborted: Arc<AtomicBool>,
    handle: Arc<Mutex<Option<tokio::task::AbortHandle>>>,
}

impl std::fmt::Debug for StreamAbortHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamAbortHandle")
            .field("aborted", &self.aborted.load(Ordering::SeqCst))
            .finish()
    }
}

impl StreamAbortHandle {
    fn new() -> Self {
        Self {
            aborted: Arc::new(AtomicBool::new(false)),
            handle: Arc::new(Mutex::new(None)),
        }
    }

    fn attach(&self, abort_handle: tokio::task::AbortHandle) {
        if let Ok(mut guard) = self.handle.lock() {
            if self.aborted.load(Ordering::SeqCst) {
                abort_handle.abort();
            } else {
                *guard = Some(abort_handle);
            }
        }
    }

    pub fn abort(&self) {
        self.aborted.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.handle.lock() {
            if let Some(h) = guard.take() {
                h.abort();
            }
        }
    }

    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }
}

#[derive(Debug, Deserialize)]
struct ModelsListResponse {
    #[serde(default)]
    data: Vec<ModelEntry>,
    #[serde(default)]
    models: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
}

#[derive(Debug, Serialize)]
struct ChatCompletionsRequest<'a> {
    model: &'a str,
    stream: bool,
    messages: Vec<WireChatMessage<'a>>,
}

#[derive(Debug, Serialize)]
struct WireChatMessage<'a> {
    role: &'static str,
    content: &'a str,
}

/// Discovers available model IDs for either an OpenAI-compatible HTTP endpoint or `agy models`.
pub async fn discover_models(provider: &ProviderConfig) -> Result<Vec<String>> {
    match provider.kind {
        ProviderKind::Openai => discover_openai_models(provider).await,
        ProviderKind::Agy => discover_agy_models(provider).await,
    }
}

async fn discover_openai_models(provider: &ProviderConfig) -> Result<Vec<String>> {
    let base = provider.base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return Err(anyhow!("provider base_url is empty"));
    }
    let url = format!("{base}/models");

    let read_timeout = Duration::from_secs(
        provider
            .first_token_timeout_secs
            .clamp(5, DISCOVER_READ_TIMEOUT.as_secs()),
    );
    let client = build_http_client(base, read_timeout)?;

    let mut req = client.get(&url);
    if let Some(api_key) = provider.resolved_api_key() {
        req = req.bearer_auth(api_key);
    }

    let resp = req
        .send()
        .await
        .with_context(|| format!("failed connecting to {url}"))?;

    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!(
            "GET {url} returned HTTP {status}: {}",
            extract_error_message(&body, status)
        ));
    }

    let parsed: ModelsListResponse = resp
        .json()
        .await
        .with_context(|| format!("failed parsing JSON from {url}"))?;

    let entries = if !parsed.data.is_empty() {
        parsed.data
    } else {
        parsed.models
    };

    let models: Vec<String> = entries
        .into_iter()
        .filter_map(|m| {
            let id = if !m.id.trim().is_empty() {
                m.id.trim().to_string()
            } else if !m.name.trim().is_empty() {
                m.name.trim().to_string()
            } else {
                return None;
            };
            Some(id)
        })
        .collect();

    Ok(models)
}

fn resolve_agy_bin(provider: &ProviderConfig) -> &str {
    let trimmed = provider.agy_bin.trim();
    if trimmed.is_empty() {
        "agy"
    } else {
        trimmed
    }
}

async fn discover_agy_models(provider: &ProviderConfig) -> Result<Vec<String>> {
    let bin = resolve_agy_bin(provider);
    let mut cmd = tokio::process::Command::new(bin);
    cmd.arg("models")
        .env_remove("DRI_PRIME")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let output = tokio::time::timeout(DISCOVER_READ_TIMEOUT, cmd.output())
        .await
        .map_err(|_| {
            anyhow!(
                "timed out running `{bin} models` after {}s",
                DISCOVER_READ_TIMEOUT.as_secs()
            )
        })?
        .with_context(|| format!("failed running `{bin} models`"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let msg = stderr.trim();
        return Err(anyhow!(
            "`{bin} models` exited with {}: {}",
            output.status,
            if msg.is_empty() {
                "no error output"
            } else {
                msg
            }
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(parse_agy_models_output(&stdout))
}

/// Parses `agy models` stdout, stripping `\r` spinner updates and extracting unique model IDs.
pub(crate) fn parse_agy_models_output(stdout: &str) -> Vec<String> {
    let mut models = Vec::new();
    for raw_line in stdout.split('\n') {
        let line = match raw_line.rsplit_once('\r') {
            Some((_, after)) => after,
            None => raw_line,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(token) = trimmed.split_whitespace().next() else {
            continue;
        };
        if !token.is_empty()
            && token.chars().any(|c| c.is_ascii_alphanumeric())
            && token
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':'))
            && !models.iter().any(|existing| existing == token)
        {
            models.push(token.to_string());
        }
    }
    models
}

enum AttemptOutcome {
    Completed,
    FailedBeforeOutput(String),
    FailedAfterOutput,
    Aborted,
}

async fn run_provider_attempt(
    provider: ProviderConfig,
    model_override: Option<String>,
    preferred_model_patterns: &[String],
    agy_conversation_id: Option<String>,
    messages: Vec<ChatMessage>,
    aborted_flag: &AtomicBool,
    outer_emit: &mut (dyn FnMut(LlmStreamEvent) + Send),
) -> AttemptOutcome {
    let mut saw_output = false;
    let mut saw_done = false;
    let mut captured_error: Option<String> = None;
    let mut pending_conv_id: Option<String> = None;

    let mut attempt_emit = |ev: LlmStreamEvent| {
        if aborted_flag.load(Ordering::SeqCst) {
            return;
        }
        match ev {
            LlmStreamEvent::ConversationId(cid) => {
                if saw_output {
                    outer_emit(LlmStreamEvent::ConversationId(cid));
                } else {
                    pending_conv_id = Some(cid);
                }
            }
            LlmStreamEvent::ReasoningDelta(_) | LlmStreamEvent::ContentDelta(_) => {
                saw_output = true;
                if let Some(cid) = pending_conv_id.take() {
                    outer_emit(LlmStreamEvent::ConversationId(cid));
                }
                outer_emit(ev);
            }
            LlmStreamEvent::Done => {
                saw_done = true;
                if let Some(cid) = pending_conv_id.take() {
                    outer_emit(LlmStreamEvent::ConversationId(cid));
                }
                outer_emit(LlmStreamEvent::Done);
            }
            LlmStreamEvent::Error(msg) => {
                if saw_output {
                    outer_emit(LlmStreamEvent::Error(msg));
                } else {
                    captured_error = Some(msg);
                }
            }
            other => outer_emit(other),
        }
    };

    match provider.kind {
        ProviderKind::Agy => {
            run_agy_stream(
                provider,
                model_override,
                agy_conversation_id,
                messages,
                &mut attempt_emit,
            )
            .await;
        }
        ProviderKind::Openai => {
            run_openai_chat_stream(
                provider,
                model_override,
                preferred_model_patterns,
                messages,
                &mut attempt_emit,
            )
            .await;
        }
    }

    if aborted_flag.load(Ordering::SeqCst) {
        AttemptOutcome::Aborted
    } else if saw_done {
        AttemptOutcome::Completed
    } else if let Some(err) = captured_error {
        if saw_output {
            AttemptOutcome::FailedAfterOutput
        } else {
            AttemptOutcome::FailedBeforeOutput(err)
        }
    } else if saw_output {
        AttemptOutcome::FailedAfterOutput
    } else {
        AttemptOutcome::FailedBeforeOutput("Provider ended stream without output".to_string())
    }
}

/// Spawns a routed chat stream that resolves network/power routing rules before streaming,
/// automatically falling back to other configured providers if a provider fails before emitting output.
pub fn spawn_routed_chat_stream(
    rt: &tokio::runtime::Handle,
    req: RoutedStreamRequest,
    callback: Box<dyn Fn(LlmStreamEvent) + Send + Sync + 'static>,
) -> StreamAbortHandle {
    let abort_ctrl = StreamAbortHandle::new();
    let aborted_flag = Arc::clone(&abort_ctrl.aborted);

    let join_handle = rt.spawn(async move {
        let mut emit = |ev: LlmStreamEvent| {
            if !aborted_flag.load(Ordering::SeqCst) {
                callback(ev);
            }
        };

        let env = if req.config.routing.enabled {
            req.env_cache.detect(&req.config.routing).await
        } else {
            crate::routing::EnvState {
                online: true,
                power: crate::routing::PowerSource::Unknown,
            }
        };
        let decision = crate::routing::resolve_route(
            &req.config,
            env,
            &req.manual_provider,
            req.manual_model.as_deref(),
        );

        let mut attempts = Vec::new();
        attempts.push(crate::routing::ProviderCandidate {
            provider_name: decision.provider_name.clone(),
            model_override: decision.model_override.clone(),
            preferred_model_patterns: decision.preferred_model_patterns.clone(),
        });
        attempts.extend(crate::routing::resolve_fallback_candidates(
            &req.config,
            env,
            &decision,
        ));

        let mut failures: Vec<(String, String)> = Vec::new();

        for (idx, candidate) in attempts.into_iter().enumerate() {
            if aborted_flag.load(Ordering::SeqCst) {
                return;
            }
            if idx > 0 {
                if let Some((from_provider, reason)) = failures.last() {
                    emit(LlmStreamEvent::Fallback {
                        from_provider: from_provider.clone(),
                        to_provider: candidate.provider_name.clone(),
                        reason: reason.clone(),
                    });
                }
            }
            emit(LlmStreamEvent::RouteResolved {
                provider: candidate.provider_name.clone(),
                rule: decision.rule,
            });

            let provider = req.config.get_provider(&candidate.provider_name);
            let conv_id = if provider.kind == ProviderKind::Agy {
                req.agy_conversation_id.clone()
            } else {
                None
            };

            match run_provider_attempt(
                provider,
                candidate.model_override,
                &candidate.preferred_model_patterns,
                conv_id,
                req.messages.clone(),
                &aborted_flag,
                &mut emit,
            )
            .await
            {
                AttemptOutcome::Completed
                | AttemptOutcome::FailedAfterOutput
                | AttemptOutcome::Aborted => return,
                AttemptOutcome::FailedBeforeOutput(err) => {
                    tracing::warn!(
                        "LLM provider '{}' failed before output: {}",
                        candidate.provider_name,
                        err
                    );
                    failures.push((candidate.provider_name, err));
                }
            }
        }

        if !aborted_flag.load(Ordering::SeqCst) && !failures.is_empty() {
            let msg = if failures.len() == 1 {
                failures[0].1.clone()
            } else {
                let details = failures
                    .iter()
                    .map(|(name, err)| format!("- {name}: {err}"))
                    .collect::<Vec<_>>()
                    .join("\n");
                format!("All providers failed:\n{details}")
            };
            emit(LlmStreamEvent::Error(msg));
        }
    });

    abort_ctrl.attach(join_handle.abort_handle());
    abort_ctrl
}

/// Spawns an asynchronous streaming task on `rt` for `provider`,
/// delivering `LlmStreamEvent`s to `callback` and returning a `StreamAbortHandle`.
pub fn spawn_chat_stream(
    rt: &tokio::runtime::Handle,
    provider: ProviderConfig,
    model_override: Option<String>,
    messages: Vec<ChatMessage>,
    callback: Box<dyn Fn(LlmStreamEvent) + Send + Sync + 'static>,
) -> StreamAbortHandle {
    let abort_ctrl = StreamAbortHandle::new();
    let aborted_flag = Arc::clone(&abort_ctrl.aborted);

    let join_handle = rt.spawn(async move {
        let mut emit = |ev: LlmStreamEvent| {
            if !aborted_flag.load(Ordering::SeqCst) {
                callback(ev);
            }
        };

        match provider.kind {
            ProviderKind::Agy => {
                run_agy_stream(provider, model_override, None, messages, &mut emit).await;
            }
            ProviderKind::Openai => {
                run_openai_chat_stream(provider, model_override, &[], messages, &mut emit).await;
            }
        }
    });

    abort_ctrl.attach(join_handle.abort_handle());
    abort_ctrl
}

async fn run_openai_chat_stream(
    provider: ProviderConfig,
    model_override: Option<String>,
    preferred_model_patterns: &[String],
    messages: Vec<ChatMessage>,
    emit: &mut (dyn FnMut(LlmStreamEvent) + Send),
) {
    // 1. Resolve target model ("auto" or empty -> discover and select preferred model from /models)
    let requested_model = model_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| provider.model.trim());

    let resolved_model =
        if requested_model.is_empty() || requested_model.eq_ignore_ascii_case("auto") {
            match discover_models(&provider).await {
                Ok(models) => {
                    match crate::routing::select_preferred_model(&models, preferred_model_patterns)
                    {
                        Some(chosen) => {
                            emit(LlmStreamEvent::ModelResolved(chosen.clone()));
                            chosen
                        }
                        None => {
                            emit(LlmStreamEvent::Error(
                                "Provider /models endpoint returned no models".to_string(),
                            ));
                            return;
                        }
                    }
                }
                Err(err) => {
                    emit(LlmStreamEvent::Error(format!(
                        "Model discovery failed: {err}"
                    )));
                    return;
                }
            }
        } else {
            requested_model.to_string()
        };

    // 2. Build OpenAI /chat/completions request body
    let mut wire_messages = Vec::with_capacity(messages.len() + 1);
    if !provider.system_prompt.trim().is_empty() {
        wire_messages.push(WireChatMessage {
            role: "system",
            content: &provider.system_prompt,
        });
    }

    for msg in &messages {
        if msg.llm_content.trim().is_empty() {
            continue;
        }
        let role = match msg.role {
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        wire_messages.push(WireChatMessage {
            role,
            content: &msg.llm_content,
        });
    }

    let req_body = ChatCompletionsRequest {
        model: &resolved_model,
        stream: true,
        messages: wire_messages,
    };

    // 3. Send POST {base_url}/chat/completions with connect & first-token/chunk read timeouts
    let base = provider.base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        emit(LlmStreamEvent::Error(
            "Provider base_url is empty".to_string(),
        ));
        return;
    }
    let url = format!("{base}/chat/completions");
    let read_timeout = Duration::from_secs(
        provider
            .first_token_timeout_secs
            .max(MIN_FIRST_TOKEN_TIMEOUT_SECS),
    );

    let client = match build_http_client(base, read_timeout) {
        Ok(c) => c,
        Err(err) => {
            emit(LlmStreamEvent::Error(format!(
                "Failed building HTTP client: {err}"
            )));
            return;
        }
    };

    let mut req = client
        .post(&url)
        .header("Accept", "text/event-stream")
        .json(&req_body);
    if let Some(api_key) = provider.resolved_api_key() {
        req = req.bearer_auth(api_key);
    }

    let resp = match tokio::time::timeout(read_timeout, req.send()).await {
        Ok(Ok(r)) => r,
        Ok(Err(err)) => {
            emit(LlmStreamEvent::Error(format!("LLM request failed: {err}")));
            return;
        }
        Err(_) => {
            emit(LlmStreamEvent::Error(format!(
                "Timed out waiting {}s for response from {url}",
                read_timeout.as_secs()
            )));
            return;
        }
    };

    // 4. Handle non-2xx HTTP status
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        emit(LlmStreamEvent::Error(format!(
            "HTTP {status}: {}",
            extract_error_message(&body, status)
        )));
        return;
    }

    // 5. Incrementally consume SSE byte stream across arbitrary TCP/UTF-8 chunk boundaries
    let mut byte_stream = resp.bytes_stream();
    let mut parser = SseStreamParser::new();

    loop {
        let next_item = match tokio::time::timeout(read_timeout, byte_stream.next()).await {
            Ok(item) => item,
            Err(_) => {
                emit(LlmStreamEvent::Error(format!(
                    "Stream stalled for {}s waiting for next token chunk",
                    read_timeout.as_secs()
                )));
                return;
            }
        };

        match next_item {
            Some(Ok(chunk)) => {
                if parser.feed_bytes(&chunk, emit) {
                    return;
                }
            }
            Some(Err(err)) => {
                emit(LlmStreamEvent::Error(format!("Stream read error: {err}")));
                return;
            }
            None => {
                // 6. Clean EOF without explicit `data: [DONE]`
                parser.finish_eof(emit);
                return;
            }
        }
    }
}

/// Builds the single `-p` prompt passed to `agy` from provider instructions and chat history.
pub(crate) fn build_agy_prompt(
    provider: &ProviderConfig,
    messages: &[ChatMessage],
    has_conversation_id: bool,
) -> String {
    let non_empty: Vec<&ChatMessage> = messages
        .iter()
        .filter(|m| !m.llm_content.trim().is_empty())
        .collect();

    if has_conversation_id {
        return non_empty
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map(|m| m.llm_content.trim().to_string())
            .unwrap_or_default();
    }

    if non_empty.is_empty() {
        return String::new();
    }

    let sys = provider.system_prompt.trim();
    let body = if non_empty.len() == 1 && non_empty[0].role == Role::User {
        non_empty[0].llm_content.trim().to_string()
    } else {
        non_empty
            .iter()
            .map(|m| {
                let label = match m.role {
                    Role::User => "User",
                    Role::Assistant => "Assistant",
                };
                format!("{label}:\n{}", m.llm_content.trim())
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    };

    if sys.is_empty() {
        body
    } else {
        format!("<instructions>\n{sys}\n</instructions>\n\n{body}")
    }
}

async fn run_agy_stream(
    provider: ProviderConfig,
    model_override: Option<String>,
    conversation_id: Option<String>,
    messages: Vec<ChatMessage>,
    emit: &mut (dyn FnMut(LlmStreamEvent) + Send),
) {
    let requested_model = model_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .or_else(|| {
            let m = provider.model.trim();
            (!m.is_empty() && !m.eq_ignore_ascii_case("auto")).then_some(m)
        })
        .map(str::to_string);

    if let Some(ref model) = requested_model {
        emit(LlmStreamEvent::ModelResolved(model.clone()));
    }

    let conv_id = conversation_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let prompt = build_agy_prompt(&provider, &messages, conv_id.is_some());
    if prompt.trim().is_empty() {
        emit(LlmStreamEvent::Error("Prompt is empty".to_string()));
        return;
    }

    let bin = resolve_agy_bin(&provider);
    let mut cmd = tokio::process::Command::new(bin);
    cmd.arg("-p")
        .arg(&prompt)
        .args(["--output-format", "stream-json"]);
    if provider.agy_disable_slash_commands {
        cmd.arg("--disable-slash-commands");
    }
    if let Some(ref model) = requested_model {
        cmd.args(["--model", model]);
    }
    if let Some(ref cid) = conv_id {
        cmd.args(["--conversation", cid]);
    }
    for arg in &provider.agy_extra_args {
        if !arg.trim().is_empty() {
            cmd.arg(arg);
        }
    }
    cmd.env_remove("DRI_PRIME")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            emit(LlmStreamEvent::Error(format!(
                "Failed spawning `{bin}`: {err}"
            )));
            return;
        }
    };

    let Some(stdout) = child.stdout.take() else {
        emit(LlmStreamEvent::Error(format!(
            "`{bin}` stdout pipe unavailable"
        )));
        let _ = child.kill().await;
        let _ = child.wait().await;
        return;
    };

    let stderr_task = child.stderr.take().map(|stderr| {
        tokio::spawn(async move {
            let mut buf = Vec::new();
            let mut limited = stderr.take(4096);
            let _ = limited.read_to_end(&mut buf).await;
            let mut rest = limited.into_inner();
            let mut sink = tokio::io::sink();
            let _ = tokio::io::copy(&mut rest, &mut sink).await;
            String::from_utf8_lossy(&buf).trim().to_string()
        })
    });

    let read_timeout = Duration::from_secs(
        provider
            .first_token_timeout_secs
            .max(MIN_FIRST_TOKEN_TIMEOUT_SECS),
    );
    let mut lines = tokio::io::BufReader::new(stdout).lines();
    let mut parser = AgyStreamParser::new();

    let mut parser_emit = |ev: LlmStreamEvent| {
        if let LlmStreamEvent::ModelResolved(ref reported) = ev {
            if requested_model.as_deref() == Some(reported.as_str()) {
                return;
            }
        }
        emit(ev);
    };

    loop {
        let next_line = match tokio::time::timeout(read_timeout, lines.next_line()).await {
            Ok(Ok(line)) => line,
            Ok(Err(err)) => {
                emit(LlmStreamEvent::Error(format!(
                    "Failed reading `{bin}` stdout: {err}"
                )));
                let _ = child.kill().await;
                let _ = child.wait().await;
                if let Some(t) = stderr_task {
                    t.abort();
                }
                return;
            }
            Err(_) => {
                emit(LlmStreamEvent::Error(format!(
                    "Timed out waiting {}s for `{bin}` output",
                    read_timeout.as_secs()
                )));
                let _ = child.kill().await;
                let _ = child.wait().await;
                if let Some(t) = stderr_task {
                    t.abort();
                }
                return;
            }
        };

        match next_line {
            Some(line) => {
                if parser.process_line(&line, &mut parser_emit) {
                    break;
                }
            }
            None => break,
        }
    }

    if parser.finished {
        let _ = child.wait().await;
        if let Some(t) = stderr_task {
            let _ = t.await;
        }
        return;
    }

    let status = child.wait().await;
    let stderr_summary = match stderr_task {
        Some(t) => t.await.unwrap_or_default(),
        None => String::new(),
    };

    match status {
        Ok(exit_status) if !exit_status.success() => {
            for ev in parser.think_filter.flush() {
                parser_emit(ev);
            }
            let detail = if stderr_summary.is_empty() {
                format!("`{bin}` exited with {exit_status}")
            } else {
                format!("`{bin}` exited with {exit_status}: {stderr_summary}")
            };
            emit(LlmStreamEvent::Error(detail));
        }
        Ok(_) => {
            for ev in parser.think_filter.flush() {
                parser_emit(ev);
            }
            emit(LlmStreamEvent::Done);
        }
        Err(err) => {
            for ev in parser.think_filter.flush() {
                parser_emit(ev);
            }
            emit(LlmStreamEvent::Error(format!(
                "Failed waiting for `{bin}`: {err}"
            )));
        }
    }
}

/// Incremental NDJSON parser for `agy -p --output-format stream-json`.
#[derive(Debug, Default)]
pub(crate) struct AgyStreamParser {
    think_filter: ThinkTagFilter,
    saw_content: bool,
    emitted_conv_id: bool,
    emitted_model: bool,
    finished: bool,
}

impl AgyStreamParser {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn emit_conv_id(&mut self, candidate: Option<&str>, emit: &mut dyn FnMut(LlmStreamEvent)) {
        if self.emitted_conv_id {
            return;
        }
        if let Some(cid) = candidate.map(str::trim).filter(|s| !s.is_empty()) {
            self.emitted_conv_id = true;
            emit(LlmStreamEvent::ConversationId(cid.to_string()));
        }
    }

    /// Processes a single NDJSON line from `agy`. Returns `true` once a terminal `result`/`error` event is processed.
    pub(crate) fn process_line(
        &mut self,
        line: &str,
        emit: &mut dyn FnMut(LlmStreamEvent),
    ) -> bool {
        if self.finished {
            return true;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return false;
        }

        let val: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!("Skipping non-JSON line from agy: {err}");
                return false;
            }
        };

        let event_name = val.get("event").and_then(|v| v.as_str()).unwrap_or("");
        match event_name {
            "init" => {
                let init = val.get("init").unwrap_or(&serde_json::Value::Null);
                let conv = val
                    .get("conversation_id")
                    .and_then(|v| v.as_str())
                    .or_else(|| init.get("conversation_id").and_then(|v| v.as_str()));
                self.emit_conv_id(conv, emit);

                if !self.emitted_model {
                    if let Some(model) = init.get("model").and_then(|v| v.as_str()) {
                        let m = model.trim();
                        if !m.is_empty() {
                            self.emitted_model = true;
                            emit(LlmStreamEvent::ModelResolved(m.to_string()));
                        }
                    }
                }
                false
            }
            "step_update" => {
                let su = val.get("step_update").unwrap_or(&serde_json::Value::Null);
                let conv = su
                    .get("conversation_id")
                    .and_then(|v| v.as_str())
                    .or_else(|| val.get("conversation_id").and_then(|v| v.as_str()));
                self.emit_conv_id(conv, emit);

                for key in ["thinking_delta", "reasoning_delta", "thought_delta"] {
                    if let Some(delta) = su.get(key).and_then(|v| v.as_str()) {
                        if !delta.is_empty() {
                            emit(LlmStreamEvent::ReasoningDelta(delta.to_string()));
                        }
                    }
                }

                let step_type = su.get("step_type").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(text_delta) = su.get("text_delta").and_then(|v| v.as_str()) {
                    if !text_delta.is_empty() {
                        if matches!(
                            step_type.to_ascii_lowercase().as_str(),
                            "thinking" | "thought" | "reasoning"
                        ) {
                            emit(LlmStreamEvent::ReasoningDelta(text_delta.to_string()));
                        } else if !step_type.eq_ignore_ascii_case("user_input") {
                            self.saw_content = true;
                            for ev in self.think_filter.push(text_delta) {
                                emit(ev);
                            }
                        }
                    }
                }
                false
            }
            "result" => {
                let res = val.get("result").unwrap_or(&serde_json::Value::Null);
                let conv = res
                    .get("conversation_id")
                    .and_then(|v| v.as_str())
                    .or_else(|| val.get("conversation_id").and_then(|v| v.as_str()));
                self.emit_conv_id(conv, emit);

                let status = res.get("status").and_then(|v| v.as_str()).unwrap_or("");
                if !status.is_empty() && !status.eq_ignore_ascii_case("SUCCESS") {
                    let err_msg = extract_agy_error(res)
                        .or_else(|| extract_agy_error(&val))
                        .unwrap_or_else(|| status.to_string());
                    for ev in self.think_filter.flush() {
                        emit(ev);
                    }
                    emit(LlmStreamEvent::Error(err_msg));
                    self.finished = true;
                    return true;
                }

                if !self.saw_content {
                    if let Some(response) = res.get("response").and_then(|v| v.as_str()) {
                        if !response.is_empty() {
                            self.saw_content = true;
                            for ev in self.think_filter.push(response) {
                                emit(ev);
                            }
                        }
                    }
                }
                for ev in self.think_filter.flush() {
                    emit(ev);
                }
                emit(LlmStreamEvent::Done);
                self.finished = true;
                true
            }
            "error" => {
                let err_msg = extract_agy_error(&val)
                    .unwrap_or_else(|| "Unknown error from agy".to_string());
                for ev in self.think_filter.flush() {
                    emit(ev);
                }
                emit(LlmStreamEvent::Error(err_msg));
                self.finished = true;
                true
            }
            _ => false,
        }
    }
}

fn extract_agy_error(obj: &serde_json::Value) -> Option<String> {
    for key in ["error", "message"] {
        if let Some(v) = obj.get(key) {
            if let Some(s) = v.as_str() {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            } else if let Some(msg) = v.get("message").and_then(|m| m.as_str()) {
                let trimmed = msg.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

fn build_http_client(base_url: &str, read_timeout: Duration) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(read_timeout);

    if is_loopback_url(base_url) {
        builder = builder.no_proxy();
    }

    builder.build().context("reqwest Client::build failed")
}

fn extract_error_message(body: &str, status: reqwest::StatusCode) -> String {
    let trimmed = body.trim();
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(msg) = val
            .get("error")
            .and_then(|e| e.get("message").and_then(|m| m.as_str()).or_else(|| e.as_str()))
        {
            if !msg.trim().is_empty() {
                return msg.trim().to_string();
            }
        }
    }
    if !trimmed.is_empty() {
        trimmed.chars().take(400).collect()
    } else {
        status
            .canonical_reason()
            .unwrap_or("request failed")
            .to_string()
    }
}

/// Incremental SSE parser that buffers raw bytes until newline boundaries
/// (preserving split multi-byte UTF-8 sequences) and routes reasoning/content deltas.
struct SseStreamParser {
    raw_buf: Vec<u8>,
    multiline_data: String,
    think_filter: ThinkTagFilter,
    finished: bool,
}

impl SseStreamParser {
    fn new() -> Self {
        Self {
            raw_buf: Vec::new(),
            multiline_data: String::new(),
            think_filter: ThinkTagFilter::new(),
            finished: false,
        }
    }

    /// Feeds an arbitrary TCP byte chunk. Returns `true` once `[DONE]` or a fatal SSE error is emitted.
    fn feed_bytes(&mut self, bytes: &[u8], emit: &mut dyn FnMut(LlmStreamEvent)) -> bool {
        if self.finished {
            return true;
        }
        self.raw_buf.extend_from_slice(bytes);

        while let Some(nl_pos) = self.raw_buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = self.raw_buf.drain(..=nl_pos).collect();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if self.process_line(&line, emit) {
                self.finished = true;
                return true;
            }
        }

        false
    }

    fn finish_eof(&mut self, emit: &mut dyn FnMut(LlmStreamEvent)) {
        if self.finished {
            return;
        }

        if !self.raw_buf.is_empty() {
            let mut tail = std::mem::take(&mut self.raw_buf);
            if tail.last() == Some(&b'\r') {
                tail.pop();
            }
            let line = String::from_utf8_lossy(&tail);
            if self.process_line(&line, emit) {
                self.finished = true;
                return;
            }
        }

        if !self.multiline_data.is_empty() {
            let pending = std::mem::take(&mut self.multiline_data);
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&pending) {
                if self.process_json_value(&val, emit) {
                    self.finished = true;
                    return;
                }
            }
        }

        for ev in self.think_filter.flush() {
            emit(ev);
        }
        self.finished = true;
        emit(LlmStreamEvent::Done);
    }

    fn process_line(&mut self, line: &str, emit: &mut dyn FnMut(LlmStreamEvent)) -> bool {
        if line.is_empty() {
            if !self.multiline_data.is_empty() {
                let pending = std::mem::take(&mut self.multiline_data);
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&pending) {
                    return self.process_json_value(&val, emit);
                }
            }
            return false;
        }

        if line.starts_with(':') {
            return false;
        }

        let Some(rest) = line.strip_prefix("data:") else {
            return false;
        };

        let payload = rest.trim();
        if payload.is_empty() {
            return false;
        }

        if payload == "[DONE]" {
            if !self.multiline_data.is_empty() {
                let pending = std::mem::take(&mut self.multiline_data);
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&pending) {
                    if self.process_json_value(&val, emit) {
                        return true;
                    }
                }
            }
            for ev in self.think_filter.flush() {
                emit(ev);
            }
            emit(LlmStreamEvent::Done);
            return true;
        }

        if self.multiline_data.is_empty() {
            match serde_json::from_str::<serde_json::Value>(payload) {
                Ok(val) => self.process_json_value(&val, emit),
                Err(_) => {
                    self.multiline_data.push_str(payload);
                    false
                }
            }
        } else {
            self.multiline_data.push('\n');
            self.multiline_data.push_str(payload);
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&self.multiline_data) {
                self.multiline_data.clear();
                return self.process_json_value(&val, emit);
            }
            false
        }
    }

    fn process_json_value(
        &mut self,
        val: &serde_json::Value,
        emit: &mut dyn FnMut(LlmStreamEvent),
    ) -> bool {
        if val.get("choices").is_none() {
            if let Some(err_val) = val.get("error") {
                let msg = err_val
                    .get("message")
                    .and_then(|v| v.as_str())
                    .or_else(|| err_val.as_str())
                    .unwrap_or("Unknown streaming error from LLM provider");
                for ev in self.think_filter.flush() {
                    emit(ev);
                }
                emit(LlmStreamEvent::Error(msg.to_string()));
                return true;
            }
        }

        if let Some(delta) = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
            .and_then(|choice| choice.get("delta"))
        {
            if let Some(reasoning) = delta
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    delta
                        .get("reasoning")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                })
            {
                emit(LlmStreamEvent::ReasoningDelta(reasoning.to_string()));
            }

            if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
                if !content.is_empty() {
                    for ev in self.think_filter.push(content) {
                        emit(ev);
                    }
                }
            }
        }

        false
    }
}

/// Streaming `<think>...</think>` state machine that splits inline reasoning tags
/// even when `<think>` or `</think>` are fractured across arbitrary token/chunk boundaries.
#[derive(Debug, Default)]
pub struct ThinkTagFilter {
    in_think: bool,
    buf: String,
}

impl ThinkTagFilter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, chunk: &str) -> Vec<LlmStreamEvent> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.buf.push_str(chunk);

        loop {
            if self.buf.is_empty() {
                break;
            }
            let target_tag = if self.in_think {
                CLOSE_THINK_TAG
            } else {
                OPEN_THINK_TAG
            };

            if let Some(pos) = self.buf.find(target_tag) {
                if pos > 0 {
                    let before = self.buf[..pos].to_string();
                    self.push_event(&before, &mut out);
                }
                self.buf.drain(..pos + target_tag.len());
                self.in_think = !self.in_think;
            } else {
                let keep = longest_proper_prefix_suffix(&self.buf, target_tag);
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    let text = self.buf[..emit_len].to_string();
                    self.buf.drain(..emit_len);
                    self.push_event(&text, &mut out);
                }
                break;
            }
        }

        out
    }

    pub fn flush(&mut self) -> Vec<LlmStreamEvent> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let remaining = std::mem::take(&mut self.buf);
            self.push_event(&remaining, &mut out);
        }
        out
    }

    fn push_event(&self, text: &str, out: &mut Vec<LlmStreamEvent>) {
        if text.is_empty() {
            return;
        }
        if self.in_think {
            out.push(LlmStreamEvent::ReasoningDelta(text.to_string()));
        } else {
            out.push(LlmStreamEvent::ContentDelta(text.to_string()));
        }
    }
}

/// Returns the byte length `k` (`1..tag.len()`) of the longest suffix of `s`
/// that matches `&tag[..k]`, or `0` if no non-empty proper prefix matches.
fn longest_proper_prefix_suffix(s: &str, tag: &str) -> usize {
    let s_bytes = s.as_bytes();
    let tag_bytes = tag.as_bytes();
    let max_k = tag_bytes.len().saturating_sub(1).min(s_bytes.len());
    for k in (1..=max_k).rev() {
        if s_bytes.ends_with(&tag_bytes[..k]) {
            return k;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn discovers_models_resolves_auto_and_streams_reasoning_and_split_think_tags() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("authorization", "Bearer secret-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [
                    { "id": "qwen3-14b-instruct", "object": "model" },
                    { "id": "llama-3.3-70b", "object": "model" }
                ]
            })))
            .mount(&server)
            .await;

        let sse_body = concat!(
            ": keep-alive\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"api-thought-1 \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"api-thought-2\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"<thi\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"nk>tag-thought</th\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"ink>Hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Denrei!\"}}]}\n\n",
            "data: [DONE]\n\n"
        );

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("authorization", "Bearer secret-key"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_raw(sse_body.as_bytes().to_vec(), "text/event-stream"),
            )
            .mount(&server)
            .await;

        let provider = ProviderConfig {
            base_url: format!("{}/v1/", server.uri()),
            model: "auto".to_string(),
            api_key: "secret-key".to_string(),
            api_key_env: String::new(),
            first_token_timeout_secs: 30,
            system_prompt: "You are concise.".to_string(),
            ..ProviderConfig::default()
        };

        // Test discover_models directly
        let discovered = discover_models(&provider).await.unwrap();
        assert_eq!(discovered, vec!["qwen3-14b-instruct", "llama-3.3-70b"]);

        // Test spawn_chat_stream with "auto" model resolution + trailing empty assistant placeholder
        let messages = vec![
            ChatMessage::new_user("Hi".to_string(), "<context></context>\n\nHi".to_string()),
            ChatMessage::new_assistant(),
        ];

        let (tx, mut rx) = mpsc::unbounded_channel();
        let _abort = spawn_chat_stream(
            &tokio::runtime::Handle::current(),
            provider,
            None,
            messages,
            Box::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );

        let mut events = Vec::new();
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("stream timed out")
        {
            let is_done = matches!(ev, LlmStreamEvent::Done | LlmStreamEvent::Error(_));
            events.push(ev);
            if is_done {
                break;
            }
        }

        assert_eq!(
            events,
            vec![
                LlmStreamEvent::ModelResolved("qwen3-14b-instruct".to_string()),
                LlmStreamEvent::ReasoningDelta("api-thought-1 ".to_string()),
                LlmStreamEvent::ReasoningDelta("api-thought-2".to_string()),
                LlmStreamEvent::ReasoningDelta("tag-thought".to_string()),
                LlmStreamEvent::ContentDelta("Hello ".to_string()),
                LlmStreamEvent::ContentDelta("Denrei!".to_string()),
                LlmStreamEvent::Done,
            ]
        );

        // Verify request payload excluded the empty placeholder assistant message
        let requests = server.received_requests().await.unwrap();
        let chat_req = requests
            .iter()
            .find(|r| r.url.path() == "/v1/chat/completions")
            .expect("expected POST /v1/chat/completions");
        let sent_json: serde_json::Value = serde_json::from_slice(&chat_req.body).unwrap();
        assert_eq!(sent_json["model"], "qwen3-14b-instruct");
        assert_eq!(sent_json["stream"], true);
        let sent_msgs = sent_json["messages"].as_array().unwrap();
        assert_eq!(sent_msgs.len(), 2);
        assert_eq!(sent_msgs[0]["role"], "system");
        assert_eq!(sent_msgs[1]["role"], "user");
    }

    #[test]
    fn handles_arbitrary_utf8_byte_splits_and_tricky_think_tags() {
        let mut parser = SseStreamParser::new();
        let mut events = Vec::new();

        let raw_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"<th<think>🦀伝令</think>Vec<T> <\"}}]}\n\n",
        );
        let bytes = raw_sse.as_bytes();

        // Feed 3 bytes at a time, slicing straight through multi-byte UTF-8 characters (🦀 and 伝令)
        for chunk in bytes.chunks(3) {
            assert!(!parser.feed_bytes(chunk, &mut |ev| events.push(ev)));
        }
        parser.finish_eof(&mut |ev| events.push(ev));

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut saw_done = false;
        for ev in events {
            match ev {
                LlmStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                LlmStreamEvent::ContentDelta(c) => content.push_str(&c),
                LlmStreamEvent::Done => saw_done = true,
                other => panic!("unexpected event: {other:?}"),
            }
        }

        assert_eq!(reasoning, "🦀伝令");
        assert_eq!(content, "<thVec<T> <");
        assert!(saw_done);
    }

    #[tokio::test]
    async fn abort_handle_stops_active_slow_stream() {
        let server = MockServer::start().await;

        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"late token\"}}]}\n\n",
            "data: [DONE]\n\n"
        );

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(5))
                    .set_body_raw(sse_body.as_bytes().to_vec(), "text/event-stream"),
            )
            .mount(&server)
            .await;

        let provider = ProviderConfig {
            base_url: format!("{}/v1", server.uri()),
            model: "local-fast".to_string(),
            api_key: String::new(),
            api_key_env: String::new(),
            first_token_timeout_secs: 30,
            system_prompt: String::new(),
            ..ProviderConfig::default()
        };

        let messages = vec![
            ChatMessage::new_user("Ping".to_string(), "Ping".to_string()),
            ChatMessage::new_assistant(),
        ];

        let collected = Arc::new(Mutex::new(Vec::new()));
        let collected_cb = Arc::clone(&collected);

        let start = std::time::Instant::now();
        let abort_handle = spawn_chat_stream(
            &tokio::runtime::Handle::current(),
            provider,
            None,
            messages,
            Box::new(move |ev| {
                collected_cb.lock().unwrap().push(ev);
            }),
        );

        tokio::time::sleep(Duration::from_millis(60)).await;
        abort_handle.abort();
        assert!(abort_handle.is_aborted());

        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(collected.lock().unwrap().is_empty());
    }

    #[test]
    fn parses_agy_models_output_with_spinner_prefixes_and_columns() {
        let raw = "\r⠋ Fetching available models...\r⠙ Fetching available models...\rgemini-4-neon-high             Gemini 4 Neon (High)\n\
                   gemini-4-hydrogen-low          Gemini 4 Hydrogen (Low)\n\
                   claude-4.5-sonnet:thinking     Claude 4.5 Sonnet\n\
                   gemini-4-neon-high             Gemini 4 Neon (High)\n\
                   \r\n   \n";
        assert_eq!(
            parse_agy_models_output(raw),
            vec![
                "gemini-4-neon-high",
                "gemini-4-hydrogen-low",
                "claude-4.5-sonnet:thinking",
            ]
        );
    }

    #[test]
    fn agy_stream_parser_handles_real_ndjson_thinking_split_tags_fallback_and_errors() {
        // 1. Streaming deltas with init, user_input, thinking, split <think> tags, and result
        let mut parser = AgyStreamParser::new();
        let mut events = Vec::new();
        let lines = [
            "not valid json at all",
            r#"{"event":"init","conversation_id":"conv-1","init":{"model":"gemini-4-hydrogen-low"}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":0,"state":"DONE","step_type":"user_input","text_delta":"skip me"}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":1,"state":"ACTIVE","step_type":"thinking","text_delta":"step-think "}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":2,"state":"ACTIVE","step_type":"agent_response","thinking_delta":"field-think ","text_delta":"<thi"}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":2,"state":"ACTIVE","step_type":"agent_response","text_delta":"nk>inline</th"}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"conv-1","step_index":2,"state":"ACTIVE","step_type":"agent_response","text_delta":"ink>ok"}}"#,
            r#"{"event":"result","result":{"conversation_id":"conv-1","status":"SUCCESS","response":"ok\n"}}"#,
        ];
        for (idx, line) in lines.iter().enumerate() {
            let finished = parser.process_line(line, &mut |ev| events.push(ev));
            assert_eq!(finished, idx + 1 == lines.len());
        }
        assert_eq!(
            events,
            vec![
                LlmStreamEvent::ConversationId("conv-1".to_string()),
                LlmStreamEvent::ModelResolved("gemini-4-hydrogen-low".to_string()),
                LlmStreamEvent::ReasoningDelta("step-think ".to_string()),
                LlmStreamEvent::ReasoningDelta("field-think ".to_string()),
                LlmStreamEvent::ReasoningDelta("inline".to_string()),
                LlmStreamEvent::ContentDelta("ok".to_string()),
                LlmStreamEvent::Done,
            ]
        );

        // 2. Fallback to result.response when no agent_response deltas were streamed
        let mut fallback_parser = AgyStreamParser::new();
        let mut fallback_events = Vec::new();
        assert!(!fallback_parser.process_line(
            r#"{"event":"init","conversation_id":"conv-2","init":{"model":"gemini-4-neon-high"}}"#,
            &mut |ev| fallback_events.push(ev),
        ));
        assert!(fallback_parser.process_line(
            r#"{"event":"result","result":{"conversation_id":"conv-2","status":"SUCCESS","response":"final answer"}}"#,
            &mut |ev| fallback_events.push(ev),
        ));
        assert_eq!(
            fallback_events,
            vec![
                LlmStreamEvent::ConversationId("conv-2".to_string()),
                LlmStreamEvent::ModelResolved("gemini-4-neon-high".to_string()),
                LlmStreamEvent::ContentDelta("final answer".to_string()),
                LlmStreamEvent::Done,
            ]
        );

        // 3. Error status on result
        let mut err_parser = AgyStreamParser::new();
        let mut err_events = Vec::new();
        assert!(err_parser.process_line(
            r#"{"event":"result","result":{"conversation_id":"conv-3","status":"ERROR","error":"quota exceeded"}}"#,
            &mut |ev| err_events.push(ev),
        ));
        assert_eq!(
            err_events,
            vec![
                LlmStreamEvent::ConversationId("conv-3".to_string()),
                LlmStreamEvent::Error("quota exceeded".to_string()),
            ]
        );
    }

    #[test]
    fn builds_agy_prompt_for_single_resumed_and_multiturn_histories() {
        let mut provider = ProviderConfig::default_agy();
        provider.system_prompt = "Be concise.".to_string();

        // Single-turn with system_prompt
        let single = vec![
            ChatMessage::new_user("Hi".to_string(), "<context/>\n\nHi".to_string()),
            ChatMessage::new_assistant(),
        ];
        assert_eq!(
            build_agy_prompt(&provider, &single, false),
            "<instructions>\nBe concise.\n</instructions>\n\n<context/>\n\nHi"
        );

        // Resumed conversation only sends the latest user message
        let multi = vec![
            ChatMessage::new_user("First".to_string(), "First".to_string()),
            ChatMessage {
                role: Role::Assistant,
                display_text: "Reply".to_string(),
                llm_content: "Reply".to_string(),
                reasoning: String::new(),
                thinking_duration: None,
                thinking_started_at: None,
                error: None,
            },
            ChatMessage::new_user("Second".to_string(), "  Second  ".to_string()),
            ChatMessage::new_assistant(),
        ];
        assert_eq!(build_agy_prompt(&provider, &multi, true), "Second");

        // Multi-turn without existing conversation formats full transcript
        assert_eq!(
            build_agy_prompt(&provider, &multi, false),
            "<instructions>\nBe concise.\n</instructions>\n\nUser:\nFirst\n\nAssistant:\nReply\n\nUser:\nSecond"
        );
    }

    #[tokio::test]
    async fn runs_agy_stream_end_to_end_with_mock_script() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let args_log = dir.path().join("args.txt");
        let script_path = dir.path().join("mock-agy.sh");

        let script = format!(
            "#!/bin/sh\n\
             printf '%s\\n' \"$@\" > \"{}\"\n\
             printf '%s\\n' '{{\"event\":\"init\",\"conversation_id\":\"conv-new\",\"init\":{{\"model\":\"gemini-4-hydrogen-low\"}}}}'\n\
             printf '%s\\n' '{{\"event\":\"step_update\",\"step_update\":{{\"conversation_id\":\"conv-new\",\"step_index\":0,\"state\":\"DONE\",\"step_type\":\"user_input\"}}}}'\n\
             printf '%s\\n' '{{\"event\":\"step_update\",\"step_update\":{{\"conversation_id\":\"conv-new\",\"step_index\":1,\"state\":\"ACTIVE\",\"step_type\":\"thinking\",\"text_delta\":\"plan \"}}}}'\n\
             printf '%s\\n' '{{\"event\":\"step_update\",\"step_update\":{{\"conversation_id\":\"conv-new\",\"step_index\":2,\"state\":\"ACTIVE\",\"step_type\":\"agent_response\",\"text_delta\":\"ok\"}}}}'\n\
             printf '%s\\n' '{{\"event\":\"result\",\"result\":{{\"conversation_id\":\"conv-new\",\"status\":\"SUCCESS\",\"response\":\"ok\\n\"}}}}'\n",
            args_log.display()
        );
        std::fs::write(&script_path, script).unwrap();
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();

        let provider = ProviderConfig {
            kind: ProviderKind::Agy,
            model: "auto".to_string(),
            system_prompt: "Be concise.".to_string(),
            agy_bin: script_path.to_string_lossy().to_string(),
            agy_disable_slash_commands: true,
            agy_extra_args: vec!["--sandbox".to_string()],
            ..ProviderConfig::default()
        };

        let messages = vec![
            ChatMessage::new_user("Hi".to_string(), "Follow up".to_string()),
            ChatMessage::new_assistant(),
        ];

        let mut events = Vec::new();
        run_agy_stream(
            provider,
            Some("gemini-4-hydrogen-low".to_string()),
            Some("conv-prev".to_string()),
            messages,
            &mut |ev| events.push(ev),
        )
        .await;

        assert_eq!(
            events,
            vec![
                LlmStreamEvent::ModelResolved("gemini-4-hydrogen-low".to_string()),
                LlmStreamEvent::ConversationId("conv-new".to_string()),
                LlmStreamEvent::ReasoningDelta("plan ".to_string()),
                LlmStreamEvent::ContentDelta("ok".to_string()),
                LlmStreamEvent::Done,
            ]
        );

        let recorded_args: Vec<String> = std::fs::read_to_string(&args_log)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(
            recorded_args,
            vec![
                "-p",
                "Follow up",
                "--output-format",
                "stream-json",
                "--disable-slash-commands",
                "--model",
                "gemini-4-hydrogen-low",
                "--conversation",
                "conv-prev",
                "--sandbox",
            ]
        );
    }

    #[tokio::test]
    async fn openai_auto_model_selection_uses_preferred_model_patterns() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [
                    { "id": "gemini-2.5-flash", "object": "model" },
                    { "id": "qwen3-14b-instruct", "object": "model" }
                ]
            })))
            .mount(&server)
            .await;

        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_raw(sse_body.as_bytes().to_vec(), "text/event-stream"),
            )
            .mount(&server)
            .await;

        let provider = ProviderConfig {
            base_url: format!("{}/v1", server.uri()),
            model: "auto".to_string(),
            first_token_timeout_secs: 30,
            system_prompt: String::new(),
            ..ProviderConfig::default()
        };
        let patterns = vec!["qwen".to_string(), "gemma".to_string()];
        let messages = vec![ChatMessage::new_user("Hi".to_string(), "Hi".to_string())];

        let mut events = Vec::new();
        run_openai_chat_stream(provider, None, &patterns, messages, &mut |ev| {
            events.push(ev);
        })
        .await;

        assert_eq!(
            events,
            vec![
                LlmStreamEvent::ModelResolved("qwen3-14b-instruct".to_string()),
                LlmStreamEvent::ContentDelta("hi".to_string()),
                LlmStreamEvent::Done,
            ]
        );
    }

    async fn collect_routed_events(
        config: crate::config::Config,
        manual_provider: &str,
        manual_model: Option<String>,
        messages: Vec<ChatMessage>,
    ) -> Vec<LlmStreamEvent> {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let _abort = spawn_routed_chat_stream(
            &tokio::runtime::Handle::current(),
            RoutedStreamRequest {
                config,
                env_cache: Arc::new(crate::routing::EnvProbeCache::new()),
                manual_provider: manual_provider.to_string(),
                manual_model,
                agy_conversation_id: None,
                messages,
            },
            Box::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );

        let mut events = Vec::new();
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("routed stream timed out")
        {
            let is_terminal = matches!(ev, LlmStreamEvent::Done | LlmStreamEvent::Error(_));
            events.push(ev);
            if is_terminal {
                break;
            }
        }
        events
    }

    async fn closed_loopback_base_url() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        format!("http://{addr}/v1")
    }

    #[tokio::test]
    async fn routed_stream_falls_back_from_unreachable_local_to_agy() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script_path = dir.path().join("mock-agy.sh");
        let script = "#!/bin/sh\n\
             printf '%s\\n' '{\"event\":\"init\",\"conversation_id\":\"conv-fb\",\"init\":{\"model\":\"gemini-4-hydrogen-low\"}}'\n\
             printf '%s\\n' '{\"event\":\"step_update\",\"step_update\":{\"conversation_id\":\"conv-fb\",\"step_index\":1,\"state\":\"ACTIVE\",\"step_type\":\"agent_response\",\"text_delta\":\"fallback ok\"}}'\n\
             printf '%s\\n' '{\"event\":\"result\",\"result\":{\"conversation_id\":\"conv-fb\",\"status\":\"SUCCESS\",\"response\":\"fallback ok\"}}'\n";
        std::fs::write(&script_path, script).unwrap();
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();

        let dead_url = closed_loopback_base_url().await;
        let toml = format!(
            r#"
            default_provider = "local"

            [routing]
            enabled = false
            fallback_enabled = true

            [providers.local]
            kind = "openai"
            base_url = "{dead_url}"
            model = "auto"

            [providers.agy]
            kind = "agy"
            model = "gemini-4-hydrogen-low"
            agy_bin = "{}"
            "#,
            script_path.display()
        );
        let cfg = crate::config::Config::from_toml_str(&toml).unwrap();
        let messages = vec![
            ChatMessage::new_user("Hello".to_string(), "Hello".to_string()),
            ChatMessage::new_assistant(),
        ];

        let events = collect_routed_events(cfg, "local", None, messages).await;
        assert!(matches!(
            events.first(),
            Some(LlmStreamEvent::RouteResolved { provider, .. }) if provider == "local"
        ));
        assert!(events.iter().any(|ev| matches!(
            ev,
            LlmStreamEvent::Fallback { from_provider, to_provider, .. }
                if from_provider == "local" && to_provider == "agy"
        )));
        assert!(events.iter().any(|ev| matches!(
            ev,
            LlmStreamEvent::RouteResolved { provider, .. } if provider == "agy"
        )));
        assert!(events.contains(&LlmStreamEvent::ModelResolved(
            "gemini-4-hydrogen-low".to_string()
        )));
        assert!(events.contains(&LlmStreamEvent::ConversationId("conv-fb".to_string())));
        assert!(events.contains(&LlmStreamEvent::ContentDelta("fallback ok".to_string())));
        assert_eq!(events.last(), Some(&LlmStreamEvent::Done));
        assert!(!events
            .iter()
            .any(|ev| matches!(ev, LlmStreamEvent::Error(_))));
    }

    #[tokio::test]
    async fn routed_stream_falls_back_from_http_503_local_to_secondary_openai() {
        let broken_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(503).set_body_string("router down"))
            .mount(&broken_server)
            .await;

        let ok_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [{ "id": "backup-model", "object": "model" }]
            })))
            .mount(&ok_server)
            .await;
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"from backup\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_raw(sse_body.as_bytes().to_vec(), "text/event-stream"),
            )
            .mount(&ok_server)
            .await;

        let toml = format!(
            r#"
            default_provider = "local"

            [routing]
            enabled = false
            fallback_enabled = true
            fallback_providers = ["backup"]

            [providers.local]
            kind = "openai"
            base_url = "{}/v1"
            model = "auto"

            [providers.backup]
            kind = "openai"
            base_url = "{}/v1"
            model = "auto"
            "#,
            broken_server.uri(),
            ok_server.uri()
        );
        let cfg = crate::config::Config::from_toml_str(&toml).unwrap();
        let messages = vec![
            ChatMessage::new_user("Ping".to_string(), "Ping".to_string()),
            ChatMessage::new_assistant(),
        ];

        let events = collect_routed_events(cfg, "local", None, messages).await;
        assert!(events.iter().any(|ev| matches!(
            ev,
            LlmStreamEvent::Fallback { from_provider, to_provider, .. }
                if from_provider == "local" && to_provider == "backup"
        )));
        assert!(events.contains(&LlmStreamEvent::ModelResolved("backup-model".to_string())));
        assert!(events.contains(&LlmStreamEvent::ContentDelta("from backup".to_string())));
        assert_eq!(events.last(), Some(&LlmStreamEvent::Done));
    }

    #[tokio::test]
    async fn routed_stream_falls_back_from_failing_agy_to_local() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script_path = dir.path().join("fail-agy.sh");
        let script = "#!/bin/sh\n\
             printf '%s\\n' '{\"event\":\"init\",\"conversation_id\":\"conv-dead\",\"init\":{\"model\":\"gemini-4-hydrogen-low\"}}'\n\
             echo 'agy offline' >&2\n\
             exit 1\n";
        std::fs::write(&script_path, script).unwrap();
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();

        let ok_server = MockServer::start().await;
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"local ok\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_raw(sse_body.as_bytes().to_vec(), "text/event-stream"),
            )
            .mount(&ok_server)
            .await;

        let toml = format!(
            r#"
            default_provider = "agy"

            [routing]
            enabled = false
            fallback_enabled = true
            fallback_providers = ["local"]

            [providers.agy]
            kind = "agy"
            model = "gemini-4-hydrogen-low"
            agy_bin = "{}"

            [providers.local]
            kind = "openai"
            base_url = "{}/v1"
            model = "qwen3-8b"
            "#,
            script_path.display(),
            ok_server.uri()
        );
        let cfg = crate::config::Config::from_toml_str(&toml).unwrap();
        let messages = vec![
            ChatMessage::new_user("Hi".to_string(), "Hi".to_string()),
            ChatMessage::new_assistant(),
        ];

        let events = collect_routed_events(cfg, "agy", None, messages).await;
        assert!(events.iter().any(|ev| matches!(
            ev,
            LlmStreamEvent::Fallback { from_provider, to_provider, .. }
                if from_provider == "agy" && to_provider == "local"
        )));
        assert!(!events
            .iter()
            .any(|ev| matches!(ev, LlmStreamEvent::ConversationId(id) if id == "conv-dead")));
        assert!(events.contains(&LlmStreamEvent::ContentDelta("local ok".to_string())));
        assert_eq!(events.last(), Some(&LlmStreamEvent::Done));
    }

    #[tokio::test]
    async fn routed_stream_does_not_fallback_after_partial_output() {
        let primary_server = MockServer::start().await;
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial \"}}]}\n\n",
            "data: {\"error\":{\"message\":\"upstream reset\"}}\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_raw(sse_body.as_bytes().to_vec(), "text/event-stream"),
            )
            .mount(&primary_server)
            .await;

        let backup_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&backup_server)
            .await;

        let toml = format!(
            r#"
            default_provider = "local"

            [routing]
            enabled = false
            fallback_enabled = true
            fallback_providers = ["backup"]

            [providers.local]
            kind = "openai"
            base_url = "{}/v1"
            model = "qwen3-8b"

            [providers.backup]
            kind = "openai"
            base_url = "{}/v1"
            model = "backup-model"
            "#,
            primary_server.uri(),
            backup_server.uri()
        );
        let cfg = crate::config::Config::from_toml_str(&toml).unwrap();
        let messages = vec![
            ChatMessage::new_user("Hi".to_string(), "Hi".to_string()),
            ChatMessage::new_assistant(),
        ];

        let events = collect_routed_events(cfg, "local", None, messages).await;
        assert!(events.contains(&LlmStreamEvent::ContentDelta("partial ".to_string())));
        assert_eq!(
            events.last(),
            Some(&LlmStreamEvent::Error("upstream reset".to_string()))
        );
        assert!(!events
            .iter()
            .any(|ev| matches!(ev, LlmStreamEvent::Fallback { .. })));
        assert!(backup_server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn routed_stream_reports_combined_error_when_all_providers_fail() {
        let dead_url = closed_loopback_base_url().await;
        let toml = format!(
            r#"
            default_provider = "local"

            [routing]
            enabled = false
            fallback_enabled = true
            fallback_providers = ["agy"]

            [providers.local]
            kind = "openai"
            base_url = "{dead_url}"
            model = "auto"

            [providers.agy]
            kind = "agy"
            model = "gemini-4-hydrogen-low"
            agy_bin = "/nonexistent-denrei-agy-bin"
            "#
        );
        let cfg = crate::config::Config::from_toml_str(&toml).unwrap();
        let messages = vec![
            ChatMessage::new_user("Hi".to_string(), "Hi".to_string()),
            ChatMessage::new_assistant(),
        ];

        let events = collect_routed_events(cfg, "local", None, messages).await;
        match events.last() {
            Some(LlmStreamEvent::Error(msg)) => {
                assert!(msg.starts_with("All providers failed:\n"), "got: {msg}");
                assert!(msg.contains("- local:"), "got: {msg}");
                assert!(msg.contains("- agy:"), "got: {msg}");
            }
            other => panic!("expected combined Error, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn routed_stream_respects_fallback_enabled_false() {
        let dead_url = closed_loopback_base_url().await;
        let backup_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&backup_server)
            .await;

        let toml = format!(
            r#"
            default_provider = "local"

            [routing]
            enabled = false
            fallback_enabled = false
            fallback_providers = ["backup"]

            [providers.local]
            kind = "openai"
            base_url = "{dead_url}"
            model = "auto"

            [providers.backup]
            kind = "openai"
            base_url = "{}/v1"
            model = "backup-model"
            "#,
            backup_server.uri()
        );
        let cfg = crate::config::Config::from_toml_str(&toml).unwrap();
        let messages = vec![
            ChatMessage::new_user("Hi".to_string(), "Hi".to_string()),
            ChatMessage::new_assistant(),
        ];

        let events = collect_routed_events(cfg, "local", None, messages).await;
        assert!(!events
            .iter()
            .any(|ev| matches!(ev, LlmStreamEvent::Fallback { .. })));
        assert!(matches!(events.last(), Some(LlmStreamEvent::Error(_))));
        assert!(backup_server.received_requests().await.unwrap().is_empty());
    }
}
