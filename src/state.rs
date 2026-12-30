use crate::ipc::TriggerMode;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DesktopContext {
    pub window_app_id: Option<String>,
    pub window_title: Option<String>,
    pub primary_selection: Option<String>,
    pub clipboard: Option<String>,
    pub attach_window: bool,
    pub attach_selection: bool,
    pub attach_clipboard: bool,
}

impl DesktopContext {
    pub fn has_any_attached(&self) -> bool {
        (self.attach_window && (self.window_app_id.is_some() || self.window_title.is_some()))
            || (self.attach_selection && self.primary_selection.is_some())
            || (self.attach_clipboard && self.clipboard.is_some())
    }

    pub fn format_xml_prefix(&self) -> String {
        let mut parts = Vec::new();
        if self.attach_window {
            let app = self.window_app_id.as_deref().unwrap_or("");
            let title = self.window_title.as_deref().unwrap_or("");
            if !app.is_empty() || !title.is_empty() {
                parts.push(format!(
                    "<active_window app=\"{}\" title=\"{}\" />",
                    escape_xml(app),
                    escape_xml(title)
                ));
            }
        }
        if self.attach_selection {
            if let Some(sel) = &self.primary_selection {
                if !sel.trim().is_empty() {
                    parts.push(format!("<selected_text>\n{sel}\n</selected_text>"));
                }
            }
        }
        if self.attach_clipboard {
            if let Some(clip) = &self.clipboard {
                if !clip.trim().is_empty() {
                    parts.push(format!("<clipboard>\n{clip}\n</clipboard>"));
                }
            }
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!("<context>\n{}\n</context>\n\n", parts.join("\n"))
        }
    }
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: Role,
    pub display_text: String,
    pub llm_content: String,
    pub reasoning: String,
    pub thinking_duration: Option<Duration>,
    pub thinking_started_at: Option<Instant>,
    pub error: Option<String>,
}

impl ChatMessage {
    pub fn new_user(display_text: String, llm_content: String) -> Self {
        Self {
            role: Role::User,
            display_text,
            llm_content,
            reasoning: String::new(),
            thinking_duration: None,
            thinking_started_at: None,
            error: None,
        }
    }

    pub fn new_assistant() -> Self {
        Self {
            role: Role::Assistant,
            display_text: String::new(),
            llm_content: String::new(),
            reasoning: String::new(),
            thinking_duration: None,
            thinking_started_at: None,
            error: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReturnTarget {
    Hidden,
    PromptBar,
    ResponseCard,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverlayPhase {
    Hidden,
    PendingPress {
        mode: TriggerMode,
        press_seq: u64,
        pressed_at: Instant,
        return_target: ReturnTarget,
    },
    RecordingPill {
        mode: TriggerMode,
        started_at: Instant,
        hands_free: bool,
        follow_up: bool,
    },
    Transcribing {
        mode: TriggerMode,
        follow_up: bool,
    },
    PromptBar,
    StreamingCard,
    ResponseCard,
}

impl OverlayPhase {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Hidden => "hidden",
            Self::PendingPress { .. } => "pending_press",
            Self::RecordingPill { .. } => "recording",
            Self::Transcribing { .. } => "transcribing",
            Self::PromptBar => "prompt_bar",
            Self::StreamingCard => "streaming",
            Self::ResponseCard => "response",
        }
    }

    pub fn is_visible(&self) -> bool {
        !matches!(self, Self::Hidden | Self::PendingPress { .. })
    }

    pub fn needs_exclusive_keyboard(&self) -> bool {
        matches!(
            self,
            Self::PromptBar | Self::StreamingCard | Self::ResponseCard
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateEvent {
    Press { mode: TriggerMode, now: Instant },
    Release { now: Instant },
    HoldTimerFired { press_seq: u64, now: Instant },
    Toggle { mode: TriggerMode, now: Instant },
    OpenPrompt,
    OpenDictate { now: Instant },
    Cancel,
    NewConversation,
    SubmitText { text: String, now: Instant },
    TranscriptionComplete { text: String, now: Instant },
    TranscriptionError { message: String },
    LlmReasoningDelta { delta: String, now: Instant },
    LlmContentDelta { delta: String, now: Instant },
    LlmDone { now: Instant },
    LlmError { message: String, now: Instant },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    SnapshotContext,
    StartAudioCapture,
    DiscardAudioCapture,
    ScheduleHoldTimer { press_seq: u64, delay_ms: u64 },
    StopAudioAndTranscribe,
    ShowOrUpdateOverlay,
    HideOverlay,
    StartLlmStream,
    AbortLlmStream,
    InjectDictatedText { text: String },
}

pub struct StateMachine {
    pub phase: OverlayPhase,
    pub hold_threshold_ms: u64,
    pub context: DesktopContext,
    pub messages: Vec<ChatMessage>,
    pub conversation_gen: u64,
    pub show_thinking: bool,
    pub status_toast: Option<(String, Instant)>,
    next_press_seq: u64,
}

impl StateMachine {
    pub fn new(hold_threshold_ms: u64) -> Self {
        Self {
            phase: OverlayPhase::Hidden,
            hold_threshold_ms,
            context: DesktopContext::default(),
            messages: Vec::new(),
            conversation_gen: 0,
            show_thinking: false,
            status_toast: None,
            next_press_seq: 1,
        }
    }

    fn clear_messages(&mut self) {
        self.messages.clear();
        self.conversation_gen = self.conversation_gen.wrapping_add(1);
    }

    pub fn handle(&mut self, event: StateEvent) -> Vec<Effect> {
        match event {
            StateEvent::Press { mode, now } => self.on_press(mode, now),
            StateEvent::Release { now } => self.on_release(now),
            StateEvent::HoldTimerFired { press_seq, now } => self.on_hold_timer(press_seq, now),
            StateEvent::Toggle { mode, now } => self.on_toggle(mode, now),
            StateEvent::OpenPrompt => {
                self.clear_messages();
                self.phase = OverlayPhase::PromptBar;
                vec![Effect::SnapshotContext, Effect::ShowOrUpdateOverlay]
            }
            StateEvent::OpenDictate { now } => {
                self.phase = OverlayPhase::RecordingPill {
                    mode: TriggerMode::Dictate,
                    started_at: now,
                    hands_free: true,
                    follow_up: false,
                };
                vec![
                    Effect::SnapshotContext,
                    Effect::StartAudioCapture,
                    Effect::ShowOrUpdateOverlay,
                ]
            }
            StateEvent::Cancel => self.on_cancel(),
            StateEvent::NewConversation => {
                let mut effects = Vec::new();
                if matches!(self.phase, OverlayPhase::StreamingCard) {
                    effects.push(Effect::AbortLlmStream);
                }
                self.clear_messages();
                self.phase = OverlayPhase::PromptBar;
                effects.push(Effect::ShowOrUpdateOverlay);
                effects
            }
            StateEvent::SubmitText { text, now } => self.on_submit_text(text, now),
            StateEvent::TranscriptionComplete { text, now } => {
                self.on_transcription_complete(text, now)
            }
            StateEvent::TranscriptionError { message } => self.on_transcription_error(message),
            StateEvent::LlmReasoningDelta { delta, now } => {
                if matches!(self.phase, OverlayPhase::StreamingCard) {
                    if let Some(last) = self.messages.last_mut() {
                        if last.thinking_started_at.is_none() {
                            last.thinking_started_at = Some(now);
                        }
                        last.reasoning.push_str(&delta);
                    }
                    vec![Effect::ShowOrUpdateOverlay]
                } else {
                    Vec::new()
                }
            }
            StateEvent::LlmContentDelta { delta, now } => {
                if matches!(self.phase, OverlayPhase::StreamingCard) {
                    if let Some(last) = self.messages.last_mut() {
                        if let Some(started) = last.thinking_started_at.take() {
                            last.thinking_duration = Some(now.saturating_duration_since(started));
                        }
                        last.display_text.push_str(&delta);
                        last.llm_content.push_str(&delta);
                    }
                    vec![Effect::ShowOrUpdateOverlay]
                } else {
                    Vec::new()
                }
            }
            StateEvent::LlmDone { now } => {
                if matches!(self.phase, OverlayPhase::StreamingCard) {
                    if let Some(last) = self.messages.last_mut() {
                        if let Some(started) = last.thinking_started_at.take() {
                            last.thinking_duration = Some(now.saturating_duration_since(started));
                        }
                    }
                    self.phase = OverlayPhase::ResponseCard;
                    vec![Effect::ShowOrUpdateOverlay]
                } else {
                    Vec::new()
                }
            }
            StateEvent::LlmError { message, now } => {
                if matches!(self.phase, OverlayPhase::StreamingCard) {
                    if let Some(last) = self.messages.last_mut() {
                        if let Some(started) = last.thinking_started_at.take() {
                            last.thinking_duration = Some(now.saturating_duration_since(started));
                        }
                        last.error = Some(message);
                    }
                    self.phase = OverlayPhase::ResponseCard;
                    vec![Effect::ShowOrUpdateOverlay]
                } else {
                    Vec::new()
                }
            }
        }
    }

    fn alloc_press_seq(&mut self) -> u64 {
        let seq = self.next_press_seq;
        self.next_press_seq += 1;
        seq
    }

    fn on_press(&mut self, mode: TriggerMode, now: Instant) -> Vec<Effect> {
        match &self.phase {
            OverlayPhase::Hidden => {
                let seq = self.alloc_press_seq();
                self.phase = OverlayPhase::PendingPress {
                    mode,
                    press_seq: seq,
                    pressed_at: now,
                    return_target: ReturnTarget::Hidden,
                };
                vec![
                    Effect::SnapshotContext,
                    Effect::StartAudioCapture,
                    Effect::ScheduleHoldTimer {
                        press_seq: seq,
                        delay_ms: self.hold_threshold_ms,
                    },
                ]
            }
            OverlayPhase::PromptBar => {
                let seq = self.alloc_press_seq();
                self.phase = OverlayPhase::PendingPress {
                    mode,
                    press_seq: seq,
                    pressed_at: now,
                    return_target: ReturnTarget::PromptBar,
                };
                vec![
                    Effect::StartAudioCapture,
                    Effect::ScheduleHoldTimer {
                        press_seq: seq,
                        delay_ms: self.hold_threshold_ms,
                    },
                ]
            }
            OverlayPhase::ResponseCard => {
                let seq = self.alloc_press_seq();
                self.phase = OverlayPhase::PendingPress {
                    mode,
                    press_seq: seq,
                    pressed_at: now,
                    return_target: ReturnTarget::ResponseCard,
                };
                vec![
                    Effect::StartAudioCapture,
                    Effect::ScheduleHoldTimer {
                        press_seq: seq,
                        delay_ms: self.hold_threshold_ms,
                    },
                ]
            }
            OverlayPhase::StreamingCard => {
                // Pressing the AI button while streaming aborts stream & lets user dictate follow-up or dismiss
                let seq = self.alloc_press_seq();
                self.phase = OverlayPhase::PendingPress {
                    mode,
                    press_seq: seq,
                    pressed_at: now,
                    return_target: ReturnTarget::ResponseCard,
                };
                vec![
                    Effect::AbortLlmStream,
                    Effect::StartAudioCapture,
                    Effect::ScheduleHoldTimer {
                        press_seq: seq,
                        delay_ms: self.hold_threshold_ms,
                    },
                ]
            }
            OverlayPhase::RecordingPill {
                mode: rec_mode,
                hands_free: true,
                follow_up,
                ..
            } => {
                let rec_mode = *rec_mode;
                let follow_up = *follow_up;
                self.phase = OverlayPhase::Transcribing {
                    mode: rec_mode,
                    follow_up,
                };
                vec![Effect::StopAudioAndTranscribe, Effect::ShowOrUpdateOverlay]
            }
            _ => Vec::new(),
        }
    }

    fn on_hold_timer(&mut self, press_seq: u64, _now: Instant) -> Vec<Effect> {
        if let OverlayPhase::PendingPress {
            mode,
            press_seq: active_seq,
            pressed_at,
            return_target,
        } = &self.phase
        {
            if *active_seq != press_seq {
                return Vec::new();
            }
            let mode = *mode;
            let started_at = *pressed_at;
            let follow_up =
                matches!(return_target, ReturnTarget::ResponseCard) && mode == TriggerMode::Query;
            self.phase = OverlayPhase::RecordingPill {
                mode,
                started_at,
                hands_free: false,
                follow_up,
            };
            return vec![Effect::ShowOrUpdateOverlay];
        }
        Vec::new()
    }

    fn on_release(&mut self, now: Instant) -> Vec<Effect> {
        match &self.phase {
            OverlayPhase::PendingPress {
                mode,
                pressed_at,
                return_target,
                ..
            } => {
                let elapsed = now.saturating_duration_since(*pressed_at);
                let mode = *mode;
                let return_target = return_target.clone();

                if elapsed >= Duration::from_millis(self.hold_threshold_ms) {
                    // Held past threshold even before timer callback fired
                    let follow_up = matches!(return_target, ReturnTarget::ResponseCard)
                        && mode == TriggerMode::Query;
                    self.phase = OverlayPhase::Transcribing { mode, follow_up };
                    return vec![Effect::StopAudioAndTranscribe, Effect::ShowOrUpdateOverlay];
                }

                // Short TAP (< hold_threshold_ms)
                match mode {
                    TriggerMode::Query => match return_target {
                        ReturnTarget::Hidden => {
                            self.clear_messages();
                            self.phase = OverlayPhase::PromptBar;
                            vec![Effect::DiscardAudioCapture, Effect::ShowOrUpdateOverlay]
                        }
                        ReturnTarget::PromptBar | ReturnTarget::ResponseCard => {
                            self.phase = OverlayPhase::Hidden;
                            vec![Effect::DiscardAudioCapture, Effect::HideOverlay]
                        }
                    },
                    TriggerMode::Dictate => {
                        // Tap on Shift+ROG toggles hands-free dictation
                        self.phase = OverlayPhase::RecordingPill {
                            mode: TriggerMode::Dictate,
                            started_at: now,
                            hands_free: true,
                            follow_up: false,
                        };
                        vec![Effect::ShowOrUpdateOverlay]
                    }
                }
            }
            OverlayPhase::RecordingPill {
                mode,
                hands_free: false,
                follow_up,
                ..
            } => {
                let mode = *mode;
                let follow_up = *follow_up;
                self.phase = OverlayPhase::Transcribing { mode, follow_up };
                vec![Effect::StopAudioAndTranscribe, Effect::ShowOrUpdateOverlay]
            }
            _ => Vec::new(),
        }
    }

    fn on_toggle(&mut self, mode: TriggerMode, now: Instant) -> Vec<Effect> {
        if matches!(self.phase, OverlayPhase::Hidden) {
            match mode {
                TriggerMode::Query => {
                    self.clear_messages();
                    self.phase = OverlayPhase::PromptBar;
                    vec![Effect::SnapshotContext, Effect::ShowOrUpdateOverlay]
                }
                TriggerMode::Dictate => {
                    self.phase = OverlayPhase::RecordingPill {
                        mode: TriggerMode::Dictate,
                        started_at: now,
                        hands_free: true,
                        follow_up: false,
                    };
                    vec![
                        Effect::SnapshotContext,
                        Effect::StartAudioCapture,
                        Effect::ShowOrUpdateOverlay,
                    ]
                }
            }
        } else {
            self.on_cancel()
        }
    }

    fn on_cancel(&mut self) -> Vec<Effect> {
        match &self.phase {
            OverlayPhase::Hidden => Vec::new(),
            OverlayPhase::PendingPress { .. } => {
                self.phase = OverlayPhase::Hidden;
                vec![Effect::DiscardAudioCapture, Effect::HideOverlay]
            }
            OverlayPhase::RecordingPill { follow_up, .. } => {
                if *follow_up && !self.messages.is_empty() {
                    self.phase = OverlayPhase::ResponseCard;
                    vec![Effect::DiscardAudioCapture, Effect::ShowOrUpdateOverlay]
                } else {
                    self.phase = OverlayPhase::Hidden;
                    vec![Effect::DiscardAudioCapture, Effect::HideOverlay]
                }
            }
            OverlayPhase::StreamingCard => {
                self.phase = OverlayPhase::ResponseCard;
                vec![Effect::AbortLlmStream, Effect::ShowOrUpdateOverlay]
            }
            OverlayPhase::Transcribing { follow_up, .. } => {
                if *follow_up && !self.messages.is_empty() {
                    self.phase = OverlayPhase::ResponseCard;
                    vec![Effect::ShowOrUpdateOverlay]
                } else {
                    self.phase = OverlayPhase::Hidden;
                    vec![Effect::HideOverlay]
                }
            }
            OverlayPhase::PromptBar | OverlayPhase::ResponseCard => {
                self.phase = OverlayPhase::Hidden;
                vec![Effect::HideOverlay]
            }
        }
    }

    fn on_submit_text(&mut self, text: String, _now: Instant) -> Vec<Effect> {
        if matches!(self.phase, OverlayPhase::RecordingPill { .. }) {
            let (mode, follow_up) = match &self.phase {
                OverlayPhase::RecordingPill {
                    mode, follow_up, ..
                } => (*mode, *follow_up),
                _ => unreachable!(),
            };
            self.phase = OverlayPhase::Transcribing { mode, follow_up };
            return vec![Effect::StopAudioAndTranscribe, Effect::ShowOrUpdateOverlay];
        }

        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return Vec::new();
        }

        let is_first_turn = matches!(self.phase, OverlayPhase::PromptBar) || self.messages.is_empty();
        if matches!(self.phase, OverlayPhase::PromptBar) {
            self.clear_messages();
        }

        let llm_content = if is_first_turn {
            format!("{}{}", self.context.format_xml_prefix(), trimmed)
        } else {
            trimmed.clone()
        };
        self.messages
            .push(ChatMessage::new_user(trimmed, llm_content));
        self.messages.push(ChatMessage::new_assistant());
        self.phase = OverlayPhase::StreamingCard;
        vec![Effect::ShowOrUpdateOverlay, Effect::StartLlmStream]
    }

    fn on_transcription_complete(&mut self, text: String, _now: Instant) -> Vec<Effect> {
        let (mode, follow_up) = match &self.phase {
            OverlayPhase::Transcribing { mode, follow_up } => (*mode, *follow_up),
            _ => return Vec::new(),
        };

        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            if follow_up && !self.messages.is_empty() {
                self.phase = OverlayPhase::ResponseCard;
                return vec![Effect::ShowOrUpdateOverlay];
            }
            self.phase = OverlayPhase::Hidden;
            return vec![Effect::HideOverlay];
        }

        match mode {
            TriggerMode::Dictate => {
                self.phase = OverlayPhase::Hidden;
                vec![
                    Effect::HideOverlay,
                    Effect::InjectDictatedText { text: trimmed },
                ]
            }
            TriggerMode::Query => {
                if !follow_up {
                    self.clear_messages();
                }
                let is_first_turn = self.messages.is_empty();
                let llm_content = if is_first_turn {
                    format!("{}{}", self.context.format_xml_prefix(), trimmed)
                } else {
                    trimmed.clone()
                };
                self.messages
                    .push(ChatMessage::new_user(trimmed, llm_content));
                self.messages.push(ChatMessage::new_assistant());
                self.phase = OverlayPhase::StreamingCard;
                vec![Effect::ShowOrUpdateOverlay, Effect::StartLlmStream]
            }
        }
    }

    fn on_transcription_error(&mut self, message: String) -> Vec<Effect> {
        let (mode, follow_up) = match &self.phase {
            OverlayPhase::Transcribing { mode, follow_up } => (*mode, *follow_up),
            _ => return Vec::new(),
        };
        if !follow_up || mode == TriggerMode::Dictate {
            self.clear_messages();
        }
        let mut assistant = ChatMessage::new_assistant();
        assistant.error = Some(message);
        self.messages.push(assistant);
        self.phase = OverlayPhase::ResponseCard;
        vec![Effect::ShowOrUpdateOverlay]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_tap_opens_prompt_bar_and_discards_preroll_audio() {
        let mut sm = StateMachine::new(200);
        let t0 = Instant::now();

        let eff1 = sm.handle(StateEvent::Press {
            mode: TriggerMode::Query,
            now: t0,
        });
        assert!(eff1.contains(&Effect::SnapshotContext));
        assert!(eff1.contains(&Effect::StartAudioCapture));

        let eff2 = sm.handle(StateEvent::Release {
            now: t0 + Duration::from_millis(85),
        });
        assert_eq!(sm.phase, OverlayPhase::PromptBar);
        assert!(eff2.contains(&Effect::DiscardAudioCapture));
        assert!(eff2.contains(&Effect::ShowOrUpdateOverlay));
    }

    #[test]
    fn hold_records_and_streams_query_then_supports_voice_followup() {
        let mut sm = StateMachine::new(200);
        let t0 = Instant::now();

        sm.handle(StateEvent::Press {
            mode: TriggerMode::Query,
            now: t0,
        });
        sm.handle(StateEvent::HoldTimerFired {
            press_seq: 1,
            now: t0 + Duration::from_millis(200),
        });
        assert!(matches!(
            sm.phase,
            OverlayPhase::RecordingPill {
                mode: TriggerMode::Query,
                follow_up: false,
                ..
            }
        ));

        let eff_rel = sm.handle(StateEvent::Release {
            now: t0 + Duration::from_millis(1800),
        });
        assert!(eff_rel.contains(&Effect::StopAudioAndTranscribe));

        let eff_tr = sm.handle(StateEvent::TranscriptionComplete {
            text: "What is D3cold on PCIe?".to_string(),
            now: t0 + Duration::from_millis(1950),
        });
        assert_eq!(sm.phase, OverlayPhase::StreamingCard);
        assert!(eff_tr.contains(&Effect::StartLlmStream));
        assert_eq!(sm.messages.len(), 2);

        sm.handle(StateEvent::LlmContentDelta {
            delta: "D3cold removes main power.".to_string(),
            now: t0 + Duration::from_millis(2100),
        });
        sm.handle(StateEvent::LlmDone {
            now: t0 + Duration::from_millis(2200),
        });
        assert_eq!(sm.phase, OverlayPhase::ResponseCard);

        // Now hold ROG key again for a voice follow-up!
        let t1 = t0 + Duration::from_secs(4);
        sm.handle(StateEvent::Press {
            mode: TriggerMode::Query,
            now: t1,
        });
        sm.handle(StateEvent::HoldTimerFired {
            press_seq: 2,
            now: t1 + Duration::from_millis(200),
        });
        assert!(matches!(
            sm.phase,
            OverlayPhase::RecordingPill {
                follow_up: true,
                ..
            }
        ));
        sm.handle(StateEvent::Release {
            now: t1 + Duration::from_millis(1200),
        });
        sm.handle(StateEvent::TranscriptionComplete {
            text: "How do I check it on Linux?".to_string(),
            now: t1 + Duration::from_millis(1350),
        });
        assert_eq!(sm.phase, OverlayPhase::StreamingCard);
        assert_eq!(sm.messages.len(), 4);
    }

    #[test]
    fn raw_dictation_hold_injects_text_and_hides() {
        let mut sm = StateMachine::new(200);
        let t0 = Instant::now();

        sm.handle(StateEvent::Press {
            mode: TriggerMode::Dictate,
            now: t0,
        });
        sm.handle(StateEvent::HoldTimerFired {
            press_seq: 1,
            now: t0 + Duration::from_millis(200),
        });
        sm.handle(StateEvent::Release {
            now: t0 + Duration::from_millis(1500),
        });
        let eff = sm.handle(StateEvent::TranscriptionComplete {
            text: "cargo test --release".to_string(),
            now: t0 + Duration::from_millis(1650),
        });
        assert_eq!(sm.phase, OverlayPhase::Hidden);
        assert!(eff.contains(&Effect::InjectDictatedText {
            text: "cargo test --release".to_string()
        }));
    }

    #[test]
    fn esc_first_aborts_active_stream_then_dismisses() {
        let mut sm = StateMachine::new(200);
        let t0 = Instant::now();
        sm.phase = OverlayPhase::PromptBar;
        sm.handle(StateEvent::SubmitText {
            text: "Hello".to_string(),
            now: t0,
        });
        assert_eq!(sm.phase, OverlayPhase::StreamingCard);

        let eff1 = sm.handle(StateEvent::Cancel);
        assert_eq!(sm.phase, OverlayPhase::ResponseCard);
        assert!(eff1.contains(&Effect::AbortLlmStream));

        let eff2 = sm.handle(StateEvent::Cancel);
        assert_eq!(sm.phase, OverlayPhase::Hidden);
        assert!(eff2.contains(&Effect::HideOverlay));
    }

    #[test]
    fn conversation_gen_increments_on_reset_and_persists_on_voice_followup() {
        let mut sm = StateMachine::new(200);
        let t0 = Instant::now();
        assert_eq!(sm.conversation_gen, 0);

        sm.handle(StateEvent::OpenPrompt);
        assert_eq!(sm.conversation_gen, 1);

        sm.handle(StateEvent::SubmitText {
            text: "First question".to_string(),
            now: t0,
        });
        assert_eq!(sm.conversation_gen, 2);

        sm.handle(StateEvent::LlmContentDelta {
            delta: "First answer".to_string(),
            now: t0 + Duration::from_millis(50),
        });
        sm.handle(StateEvent::LlmDone {
            now: t0 + Duration::from_millis(100),
        });
        let gen_after_first_turn = sm.conversation_gen;
        assert_eq!(gen_after_first_turn, 2);

        // Voice follow-up should NOT increment conversation_gen
        let t1 = t0 + Duration::from_secs(1);
        sm.handle(StateEvent::Press {
            mode: TriggerMode::Query,
            now: t1,
        });
        sm.handle(StateEvent::HoldTimerFired {
            press_seq: 1,
            now: t1 + Duration::from_millis(200),
        });
        sm.handle(StateEvent::Release {
            now: t1 + Duration::from_millis(800),
        });
        sm.handle(StateEvent::TranscriptionComplete {
            text: "Follow-up question".to_string(),
            now: t1 + Duration::from_millis(900),
        });
        assert_eq!(sm.conversation_gen, gen_after_first_turn);
        assert_eq!(sm.messages.len(), 4);

        // NewConversation resets messages and increments conversation_gen
        sm.handle(StateEvent::NewConversation);
        assert!(sm.messages.is_empty());
        assert_eq!(sm.conversation_gen, gen_after_first_turn + 1);
    }
}
