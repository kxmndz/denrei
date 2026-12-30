use crate::audio::{AudioRecorder, WaveformMeter};
use crate::config::{
    config_dir, init_theme_files, runtime_socket_path, Config, ProviderKind, ThemePalette,
};
use crate::context::{capture_desktop_context, copy_to_clipboard, read_clipboard_text};
use crate::inject::inject_text;
use crate::ipc::{
    bind_listener, read_client_command, write_client_response, IpcCommand, IpcResponse,
};
use crate::llm::{
    discover_models, spawn_routed_chat_stream, LlmStreamEvent, RoutedStreamRequest,
    StreamAbortHandle,
};
use crate::markdown::extract_code_blocks;
use crate::routing::{
    detect_env_state_fast, detect_power_source, resolve_route, select_preferred_model,
    EnvProbeCache, EnvState, RouteDecision, RoutingRule,
};
use crate::state::{Effect, OverlayPhase, Role, StateEvent, StateMachine};
use crate::stt::SttWorker;
use crate::ui::input::TextEditor;
use crate::ui::render::{rgba_to_wl_argb8888, RenderModel, Renderer};
use anyhow::{Context as AnyhowContext, Result};
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState, Region},
    delegate_compositor, delegate_keyboard, delegate_layer, delegate_output, delegate_pointer,
    delegate_registry, delegate_seat, delegate_shm,
    output::{OutputHandler, OutputState},
    reexports::{
        calloop::{
            channel, generic::Generic, EventLoop, Interest, LoopHandle, Mode, PostAction,
        },
        calloop_wayland_source::WaylandSource,
    },
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    seat::{
        keyboard::{KeyEvent, KeyboardHandler, Keysym, Modifiers},
        pointer::{PointerEvent, PointerEventKind, PointerHandler},
        Capability, SeatHandler, SeatState,
    },
    shell::{
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
            LayerSurfaceConfigure,
        },
        WaylandSurface,
    },
    shm::{slot::SlotPool, Shm, ShmHandler},
};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wayland_client::{
    globals::registry_queue_init,
    protocol::{wl_keyboard, wl_output, wl_pointer, wl_seat, wl_shm, wl_surface},
    Connection, Dispatch, QueueHandle, WEnum,
};
use wayland_protocols::ext::background_effect::v1::client::{
    ext_background_effect_manager_v1::{self, ExtBackgroundEffectManagerV1},
    ext_background_effect_surface_v1::{self, ExtBackgroundEffectSurfaceV1},
};
use wayland_protocols::wp::fractional_scale::v1::client::{
    wp_fractional_scale_manager_v1::{self, WpFractionalScaleManagerV1},
    wp_fractional_scale_v1::{self, WpFractionalScaleV1},
};
use wayland_protocols::wp::viewporter::client::{
    wp_viewport::{self, WpViewport},
    wp_viewporter::{self, WpViewporter},
};

const INITIAL_POOL_BYTES: usize = 1280 * 1024 * 4;
const ANIM_TICK_MS: u64 = 33;
const TOAST_DURATION: Duration = Duration::from_millis(2500);

enum DaemonEvent {
    HoldTimerFired(u64),
    AnimTick,
    TranscriptionResult(Result<String>),
    LlmEvent {
        stream_gen: u64,
        event: LlmStreamEvent,
    },
    ModelsDiscovered {
        provider: String,
        models: Vec<String>,
    },
    EnvStateUpdated(EnvState),
    StatusProbeComplete {
        env: EnvState,
        stream: UnixStream,
    },
    ConfigOrThemeReloaded {
        config: Option<Config>,
        theme: Option<ThemePalette>,
    },
    Notify(String),
    ClearToast(u64),
}

struct SocketCleanupGuard(PathBuf);

impl Drop for SocketCleanupGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct OverlaySurface {
    // Extension objects must be destroyed before the layer surface / wl_surface.
    bg_effect: Option<ExtBackgroundEffectSurfaceV1>,
    fractional_scale: Option<WpFractionalScaleV1>,
    viewport: Option<WpViewport>,
    layer: LayerSurface,
    configured: bool,
    current_size: (u32, u32),
    last_interactivity: KeyboardInteractivity,
    last_blur_size: Option<(u32, u32)>,
}

impl Drop for OverlaySurface {
    fn drop(&mut self) {
        if let Some(bg) = self.bg_effect.take() {
            bg.destroy();
        }
        if let Some(fs) = self.fractional_scale.take() {
            fs.destroy();
        }
        if let Some(vp) = self.viewport.take() {
            vp.destroy();
        }
    }
}

struct AppState {
    conn: Connection,
    registry_state: RegistryState,
    compositor: CompositorState,
    output_state: OutputState,
    seat_state: SeatState,
    shm: Shm,
    layer_shell: LayerShell,
    fractional_scale_mgr: Option<WpFractionalScaleManagerV1>,
    viewporter: Option<WpViewporter>,
    bg_effect_mgr: Option<ExtBackgroundEffectManagerV1>,
    bg_blur_supported: bool,

    pool: SlotPool,
    overlay: Option<OverlaySurface>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    pointer: Option<wl_pointer::WlPointer>,
    modifiers: Modifiers,
    scale_factor: f64,
    needs_redraw: bool,

    loop_handle: LoopHandle<'static, AppState>,
    event_tx: channel::Sender<DaemonEvent>,
    rt: tokio::runtime::Handle,

    config: Config,
    sm: StateMachine,
    editor: TextEditor,
    renderer: Renderer,
    waveform: WaveformMeter,
    recorder: Option<AudioRecorder>,
    stt: SttWorker,
    llm_abort: Option<StreamAbortHandle>,
    llm_stream_gen: u64,
    fallback_provider: Option<String>,
    last_audio_error: Option<String>,

    active_provider: String,
    effective_provider: String,
    active_rule: RoutingRule,
    model_override: Option<String>,
    resolved_model: Option<String>,
    discovered_models: Vec<String>,
    env_cache: Arc<EnvProbeCache>,
    env_state: EnvState,
    agy_conversation_id: Option<String>,
    agy_conversation_gen: u64,

    scroll_y: f32,
    max_scroll_y: f32,
    toast_seq: u64,
    anim_active: Arc<AtomicBool>,
    anim_gen: Arc<AtomicU64>,
}

pub fn run_daemon(
    config: Config,
    theme: ThemePalette,
    rt: tokio::runtime::Handle,
) -> Result<()> {
    let conn = Connection::connect_to_env().context("failed connecting to Wayland display")?;
    let (globals, event_queue) =
        registry_queue_init::<AppState>(&conn).context("failed querying Wayland globals")?;
    let qh = event_queue.handle();

    let compositor = CompositorState::bind(&globals, &qh)
        .context("wl_compositor Wayland global is not available")?;
    let layer_shell = LayerShell::bind(&globals, &qh)
        .context("zwlr_layer_shell_v1 Wayland global is not available")?;
    let shm = Shm::bind(&globals, &qh).context("wl_shm Wayland global is not available")?;

    let fractional_scale_mgr = globals
        .bind::<WpFractionalScaleManagerV1, _, _>(&qh, 1..=1, ())
        .ok();
    let viewporter = globals.bind::<WpViewporter, _, _>(&qh, 1..=1, ()).ok();
    let bg_effect_mgr = globals
        .bind::<ExtBackgroundEffectManagerV1, _, _>(&qh, 1..=1, ())
        .ok();

    let pool = SlotPool::new(INITIAL_POOL_BYTES, &shm)
        .context("failed creating Wayland SHM slot pool")?;

    let socket_path = runtime_socket_path();
    let listener = bind_listener(&socket_path)?;
    let _socket_guard = SocketCleanupGuard(socket_path.clone());

    let mut event_loop: EventLoop<AppState> =
        EventLoop::try_new().map_err(|e| anyhow::anyhow!("failed creating calloop: {e}"))?;
    let loop_handle = event_loop.handle();
    let loop_signal = event_loop.get_signal();

    WaylandSource::new(conn.clone(), event_queue)
        .insert(loop_handle.clone())
        .map_err(|e| anyhow::anyhow!("failed inserting WaylandSource into calloop: {e}"))?;

    let (event_tx, event_rx) = channel::channel::<DaemonEvent>();
    loop_handle
        .insert_source(event_rx, |event, _, state| match event {
            channel::Event::Msg(msg) => state.on_daemon_event(msg),
            channel::Event::Closed => {}
        })
        .map_err(|e| anyhow::anyhow!("failed inserting daemon event channel: {e}"))?;

    loop_handle
        .insert_source(
            Generic::new(listener, Interest::READ, Mode::Level),
            |_readiness, listener, state| {
                loop {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            match read_client_command(&mut stream) {
                                Ok(IpcCommand::Status) => {
                                    state.handle_status_ipc(stream);
                                }
                                Ok(cmd) => {
                                    let resp = state.handle_ipc_command(cmd);
                                    if let Err(err) = write_client_response(&mut stream, &resp) {
                                        tracing::debug!("Failed writing IPC response: {err}");
                                    }
                                }
                                Err(err) => {
                                    let _ = write_client_response(
                                        &mut stream,
                                        &IpcResponse::Error {
                                            message: err.to_string(),
                                        },
                                    );
                                }
                            }
                        }
                        Err(ref err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                        Err(ref err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(err) => {
                            tracing::warn!("IPC listener accept error: {err}");
                            break;
                        }
                    }
                }
                Ok(PostAction::Continue)
            },
        )
        .map_err(|e| anyhow::anyhow!("failed inserting IPC listener into calloop: {e}"))?;

    let _watcher = spawn_config_and_theme_watcher(&rt, event_tx.clone());
    spawn_shutdown_signal_listener(&rt, loop_signal);

    let active_provider = config.default_provider.clone();
    let env_cache = Arc::new(EnvProbeCache::new());
    let env_state = detect_env_state_fast();
    let initial_decision = resolve_route(&config, env_state, &config.default_provider, None);
    let renderer = Renderer::new(config.ui.clone(), theme);
    let sm = StateMachine::new(config.hold_threshold_ms);
    let stt = SttWorker::spawn();

    let mut app = AppState {
        conn,
        registry_state: RegistryState::new(&globals),
        compositor,
        output_state: OutputState::new(&globals, &qh),
        seat_state: SeatState::new(&globals, &qh),
        shm,
        layer_shell,
        fractional_scale_mgr,
        viewporter,
        bg_effect_mgr,
        bg_blur_supported: true,

        pool,
        overlay: None,
        keyboard: None,
        pointer: None,
        modifiers: Modifiers::default(),
        scale_factor: 1.0,
        needs_redraw: false,

        loop_handle,
        event_tx,
        rt,

        config,
        sm,
        editor: TextEditor::new(),
        renderer,
        waveform: WaveformMeter::new(),
        recorder: None,
        stt,
        llm_abort: None,
        llm_stream_gen: 0,
        fallback_provider: None,
        last_audio_error: None,

        active_provider,
        effective_provider: initial_decision.provider_name.clone(),
        active_rule: initial_decision.rule,
        model_override: None,
        resolved_model: None,
        discovered_models: Vec::new(),
        env_cache,
        env_state,
        agy_conversation_id: None,
        agy_conversation_gen: 0,

        scroll_y: f32::MAX,
        max_scroll_y: 0.0,
        toast_seq: 0,
        anim_active: Arc::new(AtomicBool::new(false)),
        anim_gen: Arc::new(AtomicU64::new(0)),
    };

    // Silently pre-populate model list for the effective provider if reachable.
    app.spawn_discover_models(&app.effective_provider.clone());
    app.refresh_env_state_async();

    tracing::info!(
        "Denrei daemon listening on {} (provider={}, fractional_scale={}, viewporter={}, blur={})",
        socket_path.display(),
        app.active_provider,
        app.fractional_scale_mgr.is_some(),
        app.viewporter.is_some(),
        app.bg_effect_mgr.is_some()
    );

    event_loop
        .run(None, &mut app, |state| {
            state.flush_and_redraw(&qh);
        })
        .map_err(|e| anyhow::anyhow!("calloop event loop exited with error: {e}"))?;

    Ok(())
}

impl AppState {
    fn handle_ipc_command(&mut self, cmd: IpcCommand) -> IpcResponse {
        let now = Instant::now();
        let event = match cmd {
            IpcCommand::Press { mode } => {
                self.refresh_env_state_async();
                StateEvent::Press { mode, now }
            }
            IpcCommand::Release => StateEvent::Release { now },
            IpcCommand::Toggle { mode } => {
                self.refresh_env_state_async();
                StateEvent::Toggle { mode, now }
            }
            IpcCommand::Prompt => {
                self.refresh_env_state_async();
                self.editor.clear();
                self.scroll_y = f32::MAX;
                self.max_scroll_y = 0.0;
                StateEvent::OpenPrompt
            }
            IpcCommand::Dictate => StateEvent::OpenDictate { now },
            IpcCommand::Cancel => StateEvent::Cancel,
            IpcCommand::Status => {
                let env = EnvState {
                    online: self.env_state.online,
                    power: detect_power_source(),
                };
                let decision = self.route_decision_for_env(env);
                return self.format_status_response(&decision, env);
            }
        };

        self.handle_state_event(event);

        IpcResponse::Ok {
            phase: self.sm.phase.name().to_string(),
            message: None,
        }
    }

    fn on_daemon_event(&mut self, event: DaemonEvent) {
        match event {
            DaemonEvent::HoldTimerFired(press_seq) => {
                self.handle_state_event(StateEvent::HoldTimerFired {
                    press_seq,
                    now: Instant::now(),
                });
            }
            DaemonEvent::AnimTick => {
                if is_animated_phase(&self.sm.phase) && self.sm.phase.is_visible() {
                    self.needs_redraw = true;
                }
            }
            DaemonEvent::TranscriptionResult(res) => match res {
                Ok(text) => {
                    if text.trim().is_empty() {
                        tracing::info!("Transcription returned empty text; dismissing overlay");
                    }
                    self.handle_state_event(StateEvent::TranscriptionComplete {
                        text,
                        now: Instant::now(),
                    });
                }
                Err(err) => {
                    tracing::warn!("Transcription failed: {err}");
                    self.handle_state_event(StateEvent::TranscriptionError {
                        message: err.to_string(),
                    });
                }
            },
            DaemonEvent::LlmEvent { stream_gen, event } => {
                if stream_gen != self.llm_stream_gen {
                    return;
                }
                match event {
                    LlmStreamEvent::RouteResolved { provider, rule } => {
                        if provider != self.effective_provider {
                            self.discovered_models.clear();
                        }
                        self.effective_provider = provider;
                        self.active_rule = rule;
                        if self.sm.phase.is_visible() {
                            self.needs_redraw = true;
                        }
                    }
                    LlmStreamEvent::Fallback {
                        from_provider,
                        to_provider,
                        reason,
                    } => {
                        tracing::warn!(
                            "LLM provider fallback: {from_provider} -> {to_provider} ({reason})"
                        );
                        self.fallback_provider = Some(to_provider.clone());
                        self.effective_provider = to_provider.clone();
                        self.resolved_model = None;
                        self.discovered_models.clear();
                        self.show_toast(format!("{from_provider} unavailable → {to_provider}"));
                    }
                    LlmStreamEvent::ModelResolved(model) => {
                        self.resolved_model = Some(model);
                        if self.sm.phase.is_visible() {
                            self.needs_redraw = true;
                        }
                    }
                    LlmStreamEvent::ConversationId(conv_id) => {
                        self.agy_conversation_id = Some(conv_id);
                        self.agy_conversation_gen = self.sm.conversation_gen;
                    }
                    LlmStreamEvent::ReasoningDelta(delta) => {
                        self.handle_state_event(StateEvent::LlmReasoningDelta {
                            delta,
                            now: Instant::now(),
                        });
                    }
                    LlmStreamEvent::ContentDelta(delta) => {
                        self.handle_state_event(StateEvent::LlmContentDelta {
                            delta,
                            now: Instant::now(),
                        });
                    }
                    LlmStreamEvent::Done => {
                        self.llm_abort = None;
                        if self.config.get_provider(&self.effective_provider).kind
                            != ProviderKind::Agy
                        {
                            self.agy_conversation_id = None;
                        }
                        self.handle_state_event(StateEvent::LlmDone {
                            now: Instant::now(),
                        });
                    }
                    LlmStreamEvent::Error(message) => {
                        self.llm_abort = None;
                        tracing::warn!(
                            "LLM stream error (provider={}): {message}",
                            self.effective_provider
                        );
                        self.handle_state_event(StateEvent::LlmError {
                            message,
                            now: Instant::now(),
                        });
                    }
                }
            }
            DaemonEvent::ModelsDiscovered { provider, models } => {
                if provider == self.effective_provider {
                    self.discovered_models = models;
                    if self.sm.phase.is_visible() {
                        self.needs_redraw = true;
                    }
                }
            }
            DaemonEvent::EnvStateUpdated(env) => {
                self.apply_env_state(env);
            }
            DaemonEvent::StatusProbeComplete { env, mut stream } => {
                let decision = self.apply_env_state(env);
                let resp = self.format_status_response(&decision, env);
                if let Err(err) = write_client_response(&mut stream, &resp) {
                    tracing::debug!("Failed writing status IPC response: {err}");
                }
            }
            DaemonEvent::ConfigOrThemeReloaded { config, theme } => {
                if let Some(new_cfg) = config {
                    let margin_changed = new_cfg.ui.top_margin != self.config.ui.top_margin;
                    self.sm.hold_threshold_ms = new_cfg.hold_threshold_ms;
                    self.renderer.set_ui(new_cfg.ui.clone());

                    if !new_cfg.providers.contains_key(&self.active_provider) {
                        self.active_provider = new_cfg.default_provider.clone();
                        self.model_override = None;
                        self.resolved_model = None;
                        self.discovered_models.clear();
                    }
                    self.fallback_provider = None;
                    if margin_changed {
                        if let Some(overlay) = &self.overlay {
                            overlay.layer.set_margin(new_cfg.ui.top_margin, 0, 0, 0);
                            overlay.layer.commit();
                        }
                    }
                    self.config = new_cfg;

                    let decision = self.current_route_decision();
                    self.active_rule = decision.rule;
                    if decision.provider_name != self.effective_provider {
                        self.effective_provider = decision.provider_name;
                        self.resolved_model = None;
                        self.discovered_models.clear();
                    }
                    if self.config.get_provider(&self.effective_provider).kind != ProviderKind::Agy
                    {
                        self.agy_conversation_id = None;
                    }
                    self.refresh_env_state_async();
                    self.spawn_discover_models(&self.effective_provider.clone());
                }
                if let Some(new_theme) = theme {
                    self.renderer.set_theme(new_theme);
                }
                if self.sm.phase.is_visible() {
                    self.needs_redraw = true;
                }
            }
            DaemonEvent::Notify(msg) => {
                self.show_toast(msg);
            }
            DaemonEvent::ClearToast(seq) => {
                if self.toast_seq == seq && self.sm.status_toast.is_some() {
                    self.sm.status_toast = None;
                    if self.sm.phase.is_visible() {
                        self.needs_redraw = true;
                    }
                }
            }
        }
    }

    fn handle_state_event(&mut self, event: StateEvent) {
        let was_prompt_bar = matches!(self.sm.phase, OverlayPhase::PromptBar);
        let effects = self.sm.handle(event);
        if !was_prompt_bar && matches!(self.sm.phase, OverlayPhase::PromptBar) && self.sm.messages.is_empty() {
            self.editor.clear();
            self.scroll_y = f32::MAX;
            self.max_scroll_y = 0.0;
        }
        self.execute_effects(effects);
        self.sync_animation_ticker();
    }

    fn execute_effects(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            match effect {
                Effect::SnapshotContext => {
                    self.sm.context = capture_desktop_context(&self.config.context);
                }
                Effect::StartAudioCapture => {
                    if let Some(prev) = self.recorder.take() {
                        prev.discard();
                    }
                    match AudioRecorder::start(self.waveform.clone(), self.config.max_record_secs) {
                        Ok(rec) => {
                            self.last_audio_error = None;
                            self.recorder = Some(rec);
                        }
                        Err(err) => {
                            tracing::warn!("Failed starting audio capture: {err}");
                            let msg = format!("Mic error: {err}");
                            self.last_audio_error = Some(msg.clone());
                            self.show_toast(msg);
                        }
                    }
                }
                Effect::DiscardAudioCapture => {
                    if let Some(rec) = self.recorder.take() {
                        rec.discard();
                    }
                }
                Effect::ScheduleHoldTimer {
                    press_seq,
                    delay_ms,
                } => {
                    let tx = self.event_tx.clone();
                    self.rt.spawn(async move {
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        let _ = tx.send(DaemonEvent::HoldTimerFired(press_seq));
                    });
                }
                Effect::StopAudioAndTranscribe => {
                    let Some(rec) = self.recorder.take() else {
                        let msg = self
                            .last_audio_error
                            .take()
                            .unwrap_or_else(|| "Audio input stream was not active".to_string());
                        let _ = self
                            .event_tx
                            .send(DaemonEvent::TranscriptionResult(Err(anyhow::anyhow!(msg))));
                        continue;
                    };
                    let vad_threshold = self.config.stt.vad_rms_threshold;
                    let stt_cfg = self.config.stt.clone();
                    let stt = self.stt.clone();
                    let tx = self.event_tx.clone();
                    std::thread::spawn(move || {
                        let samples = rec.stop_and_collect(vad_threshold);
                        stt.transcribe_async(
                            samples,
                            stt_cfg,
                            Box::new(move |res| {
                                let _ = tx.send(DaemonEvent::TranscriptionResult(res));
                            }),
                        );
                    });
                }
                Effect::ShowOrUpdateOverlay => {
                    self.needs_redraw = true;
                }
                Effect::HideOverlay => {
                    self.hide_overlay();
                }
                Effect::StartLlmStream => {
                    if let Some(prev) = self.llm_abort.take() {
                        prev.abort();
                    }
                    self.llm_stream_gen = self.llm_stream_gen.wrapping_add(1);
                    let stream_gen = self.llm_stream_gen;
                    self.fallback_provider = None;
                    self.resolved_model = None;
                    self.scroll_y = f32::MAX;
                    if self.agy_conversation_gen != self.sm.conversation_gen {
                        self.agy_conversation_id = None;
                    }

                    let tx = self.event_tx.clone();
                    let handle = spawn_routed_chat_stream(
                        &self.rt,
                        RoutedStreamRequest {
                            config: self.config.clone(),
                            env_cache: Arc::clone(&self.env_cache),
                            manual_provider: self.active_provider.clone(),
                            manual_model: self.model_override.clone(),
                            agy_conversation_id: self.agy_conversation_id.clone(),
                            messages: self.sm.messages.clone(),
                        },
                        Box::new(move |event| {
                            let _ = tx.send(DaemonEvent::LlmEvent { stream_gen, event });
                        }),
                    );
                    self.llm_abort = Some(handle);
                }
                Effect::AbortLlmStream => {
                    self.llm_stream_gen = self.llm_stream_gen.wrapping_add(1);
                    if let Some(handle) = self.llm_abort.take() {
                        handle.abort();
                    }
                }
                Effect::InjectDictatedText { text } => {
                    // Ensure overlay is already unmapped & flushed before focus returns.
                    self.hide_overlay();
                    let method = self.config.dictation.inject_method;
                    let trailing_space = self.config.dictation.trailing_space;
                    let target_app = self.sm.context.window_app_id.clone();
                    let tx = self.event_tx.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(25));
                        if let Err(err) =
                            inject_text(&text, method, target_app.as_deref(), trailing_space)
                        {
                            tracing::warn!("Failed injecting dictated text: {err}");
                            let _ = tx.send(DaemonEvent::Notify(format!("Inject failed: {err}")));
                        }
                    });
                }
            }
        }
    }

    fn sync_animation_ticker(&self) {
        if is_animated_phase(&self.sm.phase) {
            if self
                .anim_active
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                let my_gen = self.anim_gen.load(Ordering::SeqCst);
                let active_flag = Arc::clone(&self.anim_active);
                let gen_counter = Arc::clone(&self.anim_gen);
                let tx = self.event_tx.clone();
                self.rt.spawn(async move {
                    let mut interval =
                        tokio::time::interval(Duration::from_millis(ANIM_TICK_MS));
                    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                    interval.tick().await;
                    while active_flag.load(Ordering::SeqCst)
                        && gen_counter.load(Ordering::SeqCst) == my_gen
                    {
                        interval.tick().await;
                        if !active_flag.load(Ordering::SeqCst)
                            || gen_counter.load(Ordering::SeqCst) != my_gen
                        {
                            break;
                        }
                        if tx.send(DaemonEvent::AnimTick).is_err() {
                            break;
                        }
                    }
                });
            }
        } else if self
            .anim_active
            .compare_exchange(true, false, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            self.anim_gen.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn ensure_overlay(&mut self, qh: &QueueHandle<Self>) {
        if self.overlay.is_some() {
            return;
        }

        let wl_surface = self.compositor.create_surface(qh);
        let fractional_scale = self
            .fractional_scale_mgr
            .as_ref()
            .map(|mgr| mgr.get_fractional_scale(&wl_surface, qh, ()));
        let viewport = self
            .viewporter
            .as_ref()
            .map(|vp| vp.get_viewport(&wl_surface, qh, ()));
        let bg_effect = if self.config.ui.backdrop_blur && self.bg_blur_supported {
            self.bg_effect_mgr
                .as_ref()
                .map(|bg| bg.get_background_effect(&wl_surface, qh, ()))
        } else {
            None
        };

        let layer = self.layer_shell.create_layer_surface(
            qh,
            wl_surface,
            Layer::Overlay,
            Some("denrei"),
            None,
        );

        let init_w = self.config.ui.pill_width.max(1);
        let init_h = self.config.ui.pill_height.max(1);
        let interactivity = keyboard_interactivity_for_phase(&self.sm.phase);

        layer.set_anchor(Anchor::TOP);
        layer.set_margin(self.config.ui.top_margin, 0, 0, 0);
        layer.set_exclusive_zone(0);
        layer.set_size(init_w, init_h);
        layer.set_keyboard_interactivity(interactivity);
        layer.commit();

        self.overlay = Some(OverlaySurface {
            bg_effect,
            fractional_scale,
            viewport,
            layer,
            configured: false,
            current_size: (init_w, init_h),
            last_interactivity: interactivity,
            last_blur_size: None,
        });
    }

    fn hide_overlay(&mut self) {
        self.fallback_provider = None;
        if self.overlay.take().is_some() {
            self.modifiers = Modifiers::default();
            self.needs_redraw = false;
            let _ = self.conn.flush();
        }
    }

    fn flush_and_redraw(&mut self, qh: &QueueHandle<Self>) {
        if self.sm.phase.is_visible() {
            if self.overlay.is_none() {
                self.ensure_overlay(qh);
            } else if let Some(overlay) = self.overlay.as_mut() {
                let target_interactivity = keyboard_interactivity_for_phase(&self.sm.phase);
                if overlay.last_interactivity != target_interactivity
                    && !(self.needs_redraw && overlay.configured)
                {
                    overlay.layer.set_keyboard_interactivity(target_interactivity);
                    overlay.last_interactivity = target_interactivity;
                    overlay.layer.commit();
                }
            }

            if self.needs_redraw && self.overlay.as_ref().is_some_and(|o| o.configured) {
                self.draw(qh);
                self.needs_redraw = false;
            }
        } else if self.overlay.is_some() {
            self.hide_overlay();
        }

        let _ = self.conn.flush();
    }

    fn draw(&mut self, qh: &QueueHandle<Self>) {
        let Some(mut overlay) = self.overlay.take() else {
            return;
        };
        if overlay.configured && self.sm.phase.is_visible() {
            self.draw_into_overlay(qh, &mut overlay);
        }
        self.overlay = Some(overlay);
    }

    fn draw_into_overlay(&mut self, qh: &QueueHandle<Self>, overlay: &mut OverlaySurface) {
        let now = Instant::now();
        if let Some((_, created_at)) = &self.sm.status_toast {
            if now.duration_since(*created_at) >= TOAST_DURATION {
                self.sm.status_toast = None;
            }
        }

        let effective_scale = if overlay.viewport.is_some() {
            self.scale_factor
        } else {
            self.scale_factor.round().max(1.0)
        };

        let provider_label = self.active_provider_label();
        let model_label = self.active_model_label();
        let toast = self.sm.status_toast.as_ref().map(|(msg, _)| msg.as_str());
        let waveform = self.waveform.snapshot();

        let frame = self.renderer.render(
            &RenderModel {
                phase: &self.sm.phase,
                messages: &self.sm.messages,
                context: &self.sm.context,
                editor: &self.editor,
                waveform,
                now,
                show_thinking: self.sm.show_thinking,
                toast,
                provider_label: &provider_label,
                model_label: &model_label,
                scroll_y: self.scroll_y,
            },
            effective_scale,
        );

        self.scroll_y = frame.scroll_y;
        self.max_scroll_y = frame.max_scroll_y;

        let phys_w = frame.pixmap.width() as i32;
        let phys_h = frame.pixmap.height() as i32;
        if phys_w <= 0 || phys_h <= 0 {
            return;
        }

        let (buffer, canvas) = match self.pool.create_buffer(
            phys_w,
            phys_h,
            phys_w * 4,
            wl_shm::Format::Argb8888,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::warn!("Failed allocating SHM buffer ({phys_w}x{phys_h}): {err}");
                return;
            }
        };

        rgba_to_wl_argb8888(frame.pixmap.data(), canvas);

        let logical_w = frame.logical_w.max(1);
        let logical_h = frame.logical_h.max(1);

        if (logical_w, logical_h) != overlay.current_size {
            overlay.layer.set_size(logical_w, logical_h);
            overlay.current_size = (logical_w, logical_h);
        }

        if let Some(vp) = &overlay.viewport {
            vp.set_destination(logical_w as i32, logical_h as i32);
        } else {
            overlay
                .layer
                .wl_surface()
                .set_buffer_scale(effective_scale.round().max(1.0) as i32);
        }

        if self.config.ui.backdrop_blur && self.bg_blur_supported {
            if overlay.bg_effect.is_none() {
                if let Some(bg_mgr) = &self.bg_effect_mgr {
                    overlay.bg_effect =
                        Some(bg_mgr.get_background_effect(overlay.layer.wl_surface(), qh, ()));
                    overlay.last_blur_size = None;
                }
            }
            if let Some(bg) = &overlay.bg_effect {
                if overlay.last_blur_size != Some((logical_w, logical_h)) {
                    if let Ok(region) = Region::new(&self.compositor) {
                        region.add(0, 0, logical_w as i32, logical_h as i32);
                        bg.set_blur_region(Some(region.wl_region()));
                    }
                    overlay.last_blur_size = Some((logical_w, logical_h));
                }
            }
        } else if let Some(bg) = &overlay.bg_effect {
            if overlay.last_blur_size.is_some() {
                bg.set_blur_region(None);
                overlay.last_blur_size = None;
            }
        }

        let target_interactivity = keyboard_interactivity_for_phase(&self.sm.phase);
        if overlay.last_interactivity != target_interactivity {
            overlay.layer.set_keyboard_interactivity(target_interactivity);
            overlay.last_interactivity = target_interactivity;
        }
        overlay
            .layer
            .wl_surface()
            .damage_buffer(0, 0, phys_w, phys_h);
        if let Err(err) = buffer.attach_to(overlay.layer.wl_surface()) {
            tracing::warn!("Failed attaching Wayland buffer: {err}");
            return;
        }
        overlay.layer.commit();
    }

    fn on_key_press(&mut self, event: KeyEvent) {
        if !self.sm.phase.is_visible() {
            return;
        }

        match event.keysym {
            Keysym::Escape => {
                self.handle_state_event(StateEvent::Cancel);
                return;
            }
            Keysym::Return | Keysym::KP_Enter => {
                if self.modifiers.shift {
                    self.editor.insert_char('\n');
                    self.needs_redraw = true;
                } else {
                    let text = self.editor.take_text();
                    self.scroll_y = f32::MAX;
                    self.handle_state_event(StateEvent::SubmitText {
                        text,
                        now: Instant::now(),
                    });
                }
                return;
            }
            _ => {}
        }

        if self.modifiers.ctrl {
            match event.keysym {
                Keysym::n | Keysym::N => {
                    self.editor.clear();
                    self.scroll_y = f32::MAX;
                    self.max_scroll_y = 0.0;
                    self.fallback_provider = None;
                    self.handle_state_event(StateEvent::NewConversation);
                }
                Keysym::t | Keysym::T => {
                    self.sm.show_thinking = !self.sm.show_thinking;
                    self.needs_redraw = true;
                }
                Keysym::c | Keysym::C => {
                    if let Some(sel) = self.editor.selected_text().map(str::to_string) {
                        self.copy_text_with_toast(&sel, "Copied selection");
                    } else if self.editor.is_empty() {
                        if let Some(resp) = self.latest_assistant_text().map(str::to_string) {
                            self.copy_text_with_toast(&resp, "Copied response!");
                        } else {
                            self.show_toast("Nothing to copy");
                        }
                    }
                }
                Keysym::Tab | Keysym::ISO_Left_Tab => {
                    self.cycle_provider(self.modifiers.shift || event.keysym == Keysym::ISO_Left_Tab);
                }
                Keysym::v | Keysym::V => {
                    if let Some(clip) = read_clipboard_text(false, 16_000) {
                        self.editor.insert_str(&clip);
                        self.needs_redraw = true;
                    }
                }
                Keysym::x | Keysym::X => {
                    if let Some(sel) = self.editor.selected_text().map(str::to_string) {
                        self.copy_text_with_toast(&sel, "Cut selection");
                        self.editor.delete_selection();
                        self.needs_redraw = true;
                    }
                }
                Keysym::a | Keysym::A => {
                    self.editor.select_all();
                    self.needs_redraw = true;
                }
                Keysym::u | Keysym::U => {
                    self.editor.clear();
                    self.needs_redraw = true;
                }
                Keysym::w | Keysym::W | Keysym::BackSpace => {
                    self.editor.delete_prev_word();
                    self.needs_redraw = true;
                }
                Keysym::Left => {
                    self.editor.move_word_left(self.modifiers.shift);
                    self.needs_redraw = true;
                }
                Keysym::Right => {
                    self.editor.move_word_right(self.modifiers.shift);
                    self.needs_redraw = true;
                }
                Keysym::Home => {
                    self.editor.move_home(self.modifiers.shift);
                    self.needs_redraw = true;
                }
                Keysym::End => {
                    self.editor.move_end(self.modifiers.shift);
                    self.needs_redraw = true;
                }
                _ => {}
            }
            return;
        }

        if self.modifiers.alt {
            match event.keysym {
                Keysym::c | Keysym::C => {
                    if let Some(resp) = self.latest_assistant_text().map(str::to_string) {
                        self.copy_text_with_toast(&resp, "Copied response!");
                    } else {
                        self.show_toast("No response to copy");
                    }
                }
                Keysym::y | Keysym::Y => {
                    if let Some(resp) = self.latest_assistant_text() {
                        let blocks = extract_code_blocks(resp);
                        if let Some((_lang, code)) = blocks.into_iter().last() {
                            self.copy_text_with_toast(&code, "Copied code block!");
                        } else {
                            self.show_toast("No code block found");
                        }
                    } else {
                        self.show_toast("No code block found");
                    }
                }
                Keysym::s | Keysym::S => {
                    if self.sm.context.primary_selection.is_some() {
                        self.sm.context.attach_selection = !self.sm.context.attach_selection;
                    } else if let Some(sel) =
                        read_clipboard_text(true, self.config.context.max_chars)
                    {
                        self.sm.context.primary_selection = Some(sel);
                        self.sm.context.attach_selection = true;
                    } else {
                        self.sm.context.attach_selection = false;
                        self.show_toast("No primary selection");
                    }
                    self.needs_redraw = true;
                }
                Keysym::w | Keysym::W => {
                    self.sm.context.attach_window = !self.sm.context.attach_window;
                    self.needs_redraw = true;
                }
                Keysym::v | Keysym::V => {
                    if self.sm.context.clipboard.is_none() {
                        self.sm.context.clipboard =
                            read_clipboard_text(false, self.config.context.max_chars);
                    }
                    if self.sm.context.clipboard.is_some() {
                        self.sm.context.attach_clipboard = !self.sm.context.attach_clipboard;
                    } else {
                        self.sm.context.attach_clipboard = false;
                        self.show_toast("Clipboard is empty");
                    }
                    self.needs_redraw = true;
                }
                Keysym::m | Keysym::M => {
                    self.cycle_model();
                }
                _ => {}
            }
            return;
        }

        match event.keysym {
            Keysym::BackSpace => {
                self.editor.backspace();
                self.needs_redraw = true;
            }
            Keysym::Delete => {
                self.editor.delete();
                self.needs_redraw = true;
            }
            Keysym::Left => {
                self.editor.move_left(self.modifiers.shift);
                self.needs_redraw = true;
            }
            Keysym::Right => {
                self.editor.move_right(self.modifiers.shift);
                self.needs_redraw = true;
            }
            Keysym::Home => {
                self.editor.move_home(self.modifiers.shift);
                self.needs_redraw = true;
            }
            Keysym::End => {
                self.editor.move_end(self.modifiers.shift);
                self.needs_redraw = true;
            }
            Keysym::Page_Up => {
                self.scroll_by(-180.0);
            }
            Keysym::Page_Down => {
                self.scroll_by(180.0);
            }
            Keysym::Up => {
                self.scroll_by(-40.0);
            }
            Keysym::Down => {
                self.scroll_by(40.0);
            }
            _ => {
                if !self.modifiers.logo {
                    if let Some(utf8) = &event.utf8 {
                        let clean: String = utf8.chars().filter(|ch| !ch.is_control()).collect();
                        if !clean.is_empty() {
                            self.editor.insert_str(&clean);
                            self.needs_redraw = true;
                        }
                    }
                }
            }
        }
    }

    fn scroll_by(&mut self, delta: f32) {
        if self.max_scroll_y <= 0.0 {
            self.scroll_y = f32::MAX;
            return;
        }
        let current = if self.scroll_y.is_infinite() || self.scroll_y >= self.max_scroll_y {
            self.max_scroll_y
        } else {
            self.scroll_y
        };
        let next = (current + delta).clamp(0.0, self.max_scroll_y);
        if next >= self.max_scroll_y - 2.0 {
            self.scroll_y = f32::MAX;
        } else {
            self.scroll_y = next;
        }
        self.needs_redraw = true;
    }

    fn latest_assistant_text(&self) -> Option<&str> {
        self.sm
            .messages
            .iter()
            .rev()
            .find(|m| matches!(m.role, Role::Assistant) && !m.display_text.trim().is_empty())
            .map(|m| m.display_text.as_str())
    }

    fn copy_text_with_toast(&mut self, text: &str, ok_toast: &str) {
        match copy_to_clipboard(text) {
            Ok(()) => self.show_toast(ok_toast),
            Err(err) => self.show_toast(format!("Copy failed: {err}")),
        }
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast_seq = self.toast_seq.wrapping_add(1);
        let seq = self.toast_seq;
        self.sm.status_toast = Some((msg.into(), Instant::now()));
        self.needs_redraw = true;
        let tx = self.event_tx.clone();
        self.rt.spawn(async move {
            tokio::time::sleep(TOAST_DURATION).await;
            let _ = tx.send(DaemonEvent::ClearToast(seq));
        });
    }

    fn handle_status_ipc(&self, stream: UnixStream) {
        let cache = Arc::clone(&self.env_cache);
        let routing_cfg = self.config.routing.clone();
        let tx = self.event_tx.clone();
        self.rt.spawn(async move {
            let env = cache.detect_fresh(&routing_cfg).await;
            let _ = tx.send(DaemonEvent::StatusProbeComplete { env, stream });
        });
    }

    fn route_decision_for_env(&self, env: EnvState) -> RouteDecision {
        resolve_route(
            &self.config,
            env,
            &self.active_provider,
            self.model_override.as_deref(),
        )
    }

    fn apply_env_state(&mut self, env: EnvState) -> RouteDecision {
        self.env_state = env;
        let decision = self.route_decision_for_env(env);
        self.active_rule = decision.rule;
        if decision.provider_name != self.effective_provider {
            self.effective_provider = decision.provider_name.clone();
            self.resolved_model = None;
            self.discovered_models.clear();
            self.spawn_discover_models(&self.effective_provider.clone());
        }
        if self.sm.phase.is_visible() {
            self.needs_redraw = true;
        }
        decision
    }

    fn format_status_response(&self, decision: &RouteDecision, env: EnvState) -> IpcResponse {
        IpcResponse::Ok {
            phase: self.sm.phase.name().to_string(),
            message: Some(format!(
                "provider={} model={} rule={} online={} power={}",
                decision.provider_name,
                self.active_model_label_for_decision(decision),
                decision.rule.as_str(),
                env.online,
                env.power.as_str()
            )),
        }
    }

    fn current_route_decision(&self) -> RouteDecision {
        let env = EnvState {
            online: self.env_state.online,
            power: detect_power_source(),
        };
        self.route_decision_for_env(env)
    }

    fn refresh_env_state_async(&self) {
        let cache = Arc::clone(&self.env_cache);
        let routing_cfg = self.config.routing.clone();
        let tx = self.event_tx.clone();
        self.rt.spawn(async move {
            let env = cache.detect(&routing_cfg).await;
            let _ = tx.send(DaemonEvent::EnvStateUpdated(env));
        });
    }

    fn warn_if_route_locked(&mut self, decision: &RouteDecision) -> bool {
        if !decision.locked {
            return false;
        }
        let msg = match decision.rule {
            RoutingRule::OfflineLocal => {
                format!("Locked by offline rule → {}", decision.provider_name)
            }
            RoutingRule::BatteryAgy => {
                format!("Locked by battery rule → {}", decision.provider_name)
            }
            RoutingRule::Normal => unreachable!(),
        };
        self.show_toast(msg);
        true
    }

    fn active_provider_label(&self) -> String {
        if let Some(ref fb) = self.fallback_provider {
            return format!("{fb} [fallback]");
        }
        let decision = self.current_route_decision();
        match decision.rule {
            RoutingRule::OfflineLocal => format!("{} [offline]", decision.provider_name),
            RoutingRule::BatteryAgy => format!("{} [battery]", decision.provider_name),
            RoutingRule::Normal => decision.provider_name,
        }
    }

    fn active_model_label(&self) -> String {
        if let Some(ref fb) = self.fallback_provider {
            if fb == &self.effective_provider {
                if let Some(m) = &self.resolved_model {
                    return m.clone();
                }
            }
            if let Some(m) = self.config.effective_default_model(fb) {
                return m;
            }
            return "auto".to_string();
        }
        let decision = self.current_route_decision();
        self.active_model_label_for_decision(&decision)
    }

    fn active_model_label_for_decision(&self, decision: &RouteDecision) -> String {
        if decision.provider_name == self.effective_provider {
            if let Some(m) = &self.resolved_model {
                return m.clone();
            }
        }
        if let Some(ref m) = decision.model_override {
            return m.clone();
        }
        if !decision.preferred_model_patterns.is_empty() {
            if let Some(m) =
                select_preferred_model(&self.discovered_models, &decision.preferred_model_patterns)
            {
                return m;
            }
        }
        if let Some(m) = self.config.effective_default_model(&decision.provider_name) {
            return m;
        }
        "auto".to_string()
    }

    fn cycle_provider(&mut self, reverse: bool) {
        let decision = self.current_route_decision();
        if self.warn_if_route_locked(&decision) {
            return;
        }
        let names = self.config.provider_names();
        if names.is_empty() {
            return;
        }
        let cur_idx = names
            .iter()
            .position(|n| n == &self.active_provider)
            .unwrap_or(0);
        let next_idx = if reverse {
            (cur_idx + names.len() - 1) % names.len()
        } else {
            (cur_idx + 1) % names.len()
        };
        self.active_provider = names[next_idx].clone();
        self.fallback_provider = None;
        self.model_override = None;
        self.resolved_model = None;
        self.discovered_models.clear();
        self.agy_conversation_id = None;
        self.effective_provider = self.active_provider.clone();
        let provider = self.active_provider.clone();
        self.spawn_discover_models(&provider);
        self.show_toast(format!("Provider: {provider}"));
    }

    fn cycle_model(&mut self) {
        let decision = self.current_route_decision();
        if self.warn_if_route_locked(&decision) {
            return;
        }
        if self.discovered_models.is_empty() {
            let provider = self.effective_provider.clone();
            self.spawn_discover_models(&provider);
            self.show_toast("Discovering models...");
            return;
        }
        let current = self.active_model_label();
        let next_idx = self
            .discovered_models
            .iter()
            .position(|m| m == &current)
            .map(|i| (i + 1) % self.discovered_models.len())
            .unwrap_or(0);
        let next_model = self.discovered_models[next_idx].clone();
        self.model_override = Some(next_model.clone());
        self.resolved_model = Some(next_model.clone());
        self.show_toast(format!("Model: {next_model}"));
    }

    fn spawn_discover_models(&self, provider_name: &str) {
        let provider_name = provider_name.to_string();
        let provider_cfg = self.config.get_provider(&provider_name);
        let tx = self.event_tx.clone();
        self.rt.spawn(async move {
            match discover_models(&provider_cfg).await {
                Ok(models) if !models.is_empty() => {
                    let _ = tx.send(DaemonEvent::ModelsDiscovered {
                        provider: provider_name,
                        models,
                    });
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!("Model discovery skipped/failed for {provider_name}: {err}");
                }
            }
        });
    }
}

fn is_animated_phase(phase: &OverlayPhase) -> bool {
    matches!(
        phase,
        OverlayPhase::RecordingPill { .. }
            | OverlayPhase::Transcribing { .. }
            | OverlayPhase::StreamingCard
    )
}

fn keyboard_interactivity_for_phase(phase: &OverlayPhase) -> KeyboardInteractivity {
    if phase.needs_exclusive_keyboard() {
        KeyboardInteractivity::Exclusive
    } else {
        KeyboardInteractivity::None
    }
}

fn spawn_config_and_theme_watcher(
    rt: &tokio::runtime::Handle,
    event_tx: channel::Sender<DaemonEvent>,
) -> Option<RecommendedWatcher> {
    let denrei_dir = config_dir();
    let _ = std::fs::create_dir_all(&denrei_dir);
    let umbriel_dir = dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("umbriel");

    let cfg_gen = Arc::new(AtomicU64::new(0));
    let theme_gen = Arc::new(AtomicU64::new(0));
    let noctalia_gen = Arc::new(AtomicU64::new(0));
    let rt_handle = rt.clone();

    let mut watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
        let Ok(ev) = res else {
            return;
        };
        if matches!(ev.kind, EventKind::Access(_)) {
            return;
        }
        for path in &ev.paths {
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            match file_name {
                "config.toml" => {
                    let my_gen = cfg_gen.fetch_add(1, Ordering::SeqCst) + 1;
                    let gen_ref = Arc::clone(&cfg_gen);
                    let tx = event_tx.clone();
                    rt_handle.spawn(async move {
                        tokio::time::sleep(Duration::from_millis(150)).await;
                        if gen_ref.load(Ordering::SeqCst) != my_gen {
                            return;
                        }
                        if let Ok(new_cfg) = Config::load() {
                            let _ = tx.send(DaemonEvent::ConfigOrThemeReloaded {
                                config: Some(new_cfg),
                                theme: None,
                            });
                        }
                    });
                }
                "theme.toml" => {
                    let my_gen = theme_gen.fetch_add(1, Ordering::SeqCst) + 1;
                    let gen_ref = Arc::clone(&theme_gen);
                    let tx = event_tx.clone();
                    rt_handle.spawn(async move {
                        tokio::time::sleep(Duration::from_millis(150)).await;
                        if gen_ref.load(Ordering::SeqCst) != my_gen {
                            return;
                        }
                        let new_theme = ThemePalette::load();
                        let _ = tx.send(DaemonEvent::ConfigOrThemeReloaded {
                            config: None,
                            theme: Some(new_theme),
                        });
                    });
                }
                "noctalia.toml" => {
                    let my_gen = noctalia_gen.fetch_add(1, Ordering::SeqCst) + 1;
                    let gen_ref = Arc::clone(&noctalia_gen);
                    let tx = event_tx.clone();
                    rt_handle.spawn(async move {
                        tokio::time::sleep(Duration::from_millis(300)).await;
                        if gen_ref.load(Ordering::SeqCst) != my_gen {
                            return;
                        }
                        let _ = tokio::task::spawn_blocking(init_theme_files).await;
                        let new_theme = ThemePalette::load();
                        let _ = tx.send(DaemonEvent::ConfigOrThemeReloaded {
                            config: None,
                            theme: Some(new_theme),
                        });
                    });
                }
                _ => {}
            }
        }
    })
    .ok()?;

    if let Err(err) = watcher.watch(&denrei_dir, RecursiveMode::NonRecursive) {
        tracing::warn!(
            "Failed watching config directory {}: {err}",
            denrei_dir.display()
        );
    }
    if umbriel_dir.is_dir() {
        if let Err(err) = watcher.watch(&umbriel_dir, RecursiveMode::NonRecursive) {
            tracing::warn!(
                "Failed watching umbriel directory {}: {err}",
                umbriel_dir.display()
            );
        }
    }

    Some(watcher)
}

fn spawn_shutdown_signal_listener(
    rt: &tokio::runtime::Handle,
    loop_signal: smithay_client_toolkit::reexports::calloop::LoopSignal,
) {
    rt.spawn(async move {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {},
        }
        loop_signal.stop();
    });
}

impl CompositorHandler for AppState {
    fn scale_factor_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        new_factor: i32,
    ) {
        if self.fractional_scale_mgr.is_none() {
            let new_scale = new_factor.max(1) as f64;
            if (self.scale_factor - new_scale).abs() > f64::EPSILON {
                self.scale_factor = new_scale;
                if self.sm.phase.is_visible() {
                    self.needs_redraw = true;
                }
            }
        }
    }

    fn transform_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_transform: wl_output::Transform,
    ) {
    }

    fn frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _time: u32,
    ) {
    }

    fn surface_enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }

    fn surface_leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for AppState {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }

    fn new_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }

    fn update_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }

    fn output_destroyed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }
}

impl LayerShellHandler for AppState {
    fn closed(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _layer: &LayerSurface) {
        self.overlay = None;
        self.handle_state_event(StateEvent::Cancel);
    }

    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        layer: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _serial: u32,
    ) {
        if let Some(overlay) = self.overlay.as_mut() {
            if &overlay.layer == layer {
                let was_configured = overlay.configured;
                let size_changed = configure.new_size.0 > 0
                    && configure.new_size.1 > 0
                    && configure.new_size != overlay.current_size;
                if configure.new_size.0 > 0 && configure.new_size.1 > 0 {
                    overlay.current_size = configure.new_size;
                }
                overlay.configured = true;
                if !was_configured || size_changed {
                    self.needs_redraw = true;
                }
            }
        }
    }
}

impl SeatHandler for AppState {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }

    fn new_seat(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _seat: wl_seat::WlSeat) {}

    fn new_capability(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard && self.keyboard.is_none() {
            match self.seat_state.get_keyboard_with_repeat(
                qh,
                &seat,
                None,
                self.loop_handle.clone(),
                Box::new(|state, _kbd, event| {
                    state.on_key_press(event);
                }),
            ) {
                Ok(kbd) => self.keyboard = Some(kbd),
                Err(err) => tracing::warn!("Failed creating Wayland keyboard: {err}"),
            }
        }

        if capability == Capability::Pointer && self.pointer.is_none() {
            match self.seat_state.get_pointer(qh, &seat) {
                Ok(ptr) => self.pointer = Some(ptr),
                Err(err) => tracing::warn!("Failed creating Wayland pointer: {err}"),
            }
        }
    }

    fn remove_capability(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard {
            if let Some(kbd) = self.keyboard.take() {
                kbd.release();
            }
            self.modifiers = Modifiers::default();
        }
        if capability == Capability::Pointer {
            if let Some(ptr) = self.pointer.take() {
                ptr.release();
            }
        }
    }

    fn remove_seat(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _seat: wl_seat::WlSeat) {}
}

impl KeyboardHandler for AppState {
    fn enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &wl_keyboard::WlKeyboard,
        _surface: &wl_surface::WlSurface,
        _serial: u32,
        _raw: &[u32],
        _keysyms: &[Keysym],
    ) {
    }

    fn leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &wl_keyboard::WlKeyboard,
        _surface: &wl_surface::WlSurface,
        _serial: u32,
    ) {
        self.modifiers = Modifiers::default();
    }

    fn press_key(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &wl_keyboard::WlKeyboard,
        _serial: u32,
        event: KeyEvent,
    ) {
        self.on_key_press(event);
    }

    fn release_key(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &wl_keyboard::WlKeyboard,
        _serial: u32,
        _event: KeyEvent,
    ) {
    }

    fn update_modifiers(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &wl_keyboard::WlKeyboard,
        _serial: u32,
        modifiers: Modifiers,
        _layout: u32,
    ) {
        self.modifiers = modifiers;
    }
}

impl PointerHandler for AppState {
    fn pointer_frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _pointer: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        let Some(overlay) = &self.overlay else {
            return;
        };
        let target_surface = overlay.layer.wl_surface().clone();

        for event in events {
            if event.surface != target_surface {
                continue;
            }
            if let PointerEventKind::Axis { vertical, .. } = event.kind {
                let delta = if vertical.absolute.abs() > f64::EPSILON {
                    vertical.absolute as f32
                } else if vertical.discrete != 0 {
                    (vertical.discrete as f32) * 28.0
                } else {
                    0.0
                };
                if delta.abs() > 0.01 {
                    self.scroll_by(delta);
                }
            }
        }
    }
}

impl ShmHandler for AppState {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl Dispatch<WpFractionalScaleManagerV1, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &WpFractionalScaleManagerV1,
        _event: wp_fractional_scale_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFractionalScaleV1, ()> for AppState {
    fn event(
        state: &mut Self,
        _proxy: &WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            if scale > 0 {
                let new_scale = ((scale as f64) / 120.0).clamp(0.5, 4.0);
                if (state.scale_factor - new_scale).abs() > f64::EPSILON {
                    state.scale_factor = new_scale;
                    if state.sm.phase.is_visible() {
                        state.needs_redraw = true;
                    }
                }
            }
        }
    }
}

impl Dispatch<WpViewporter, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &WpViewporter,
        _event: wp_viewporter::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpViewport, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &WpViewport,
        _event: wp_viewport::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ExtBackgroundEffectManagerV1, ()> for AppState {
    fn event(
        state: &mut Self,
        _proxy: &ExtBackgroundEffectManagerV1,
        event: ext_background_effect_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let ext_background_effect_manager_v1::Event::Capabilities { flags } = event {
            if let WEnum::Value(caps) = flags {
                state.bg_blur_supported =
                    caps.contains(ext_background_effect_manager_v1::Capability::Blur);
            }
        }
    }
}

impl Dispatch<ExtBackgroundEffectSurfaceV1, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &ExtBackgroundEffectSurfaceV1,
        _event: ext_background_effect_surface_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

delegate_compositor!(AppState);
delegate_output!(AppState);
delegate_shm!(AppState);
delegate_seat!(AppState);
delegate_keyboard!(AppState);
delegate_pointer!(AppState);
delegate_layer!(AppState);
delegate_registry!(AppState);

impl ProvidesRegistryState for AppState {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState, SeatState];
}
