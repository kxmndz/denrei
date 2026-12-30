use crate::config::{parse_hex_rgba, ThemePalette, UiConfig};
use crate::ipc::TriggerMode;
use crate::markdown::{parse_markdown, MdBlock, StyledSpan};
use crate::state::{ChatMessage, DesktopContext, OverlayPhase, Role};
use crate::ui::input::TextEditor;
use cosmic_text::{
    Affinity, Attrs, Buffer, Color as CosmicColor, Cursor, Family, FontSystem, LineIter, Metrics,
    Shaping, Style, SwashCache, Weight, Wrap,
};
use std::time::Instant;
use tiny_skia::{
    FillRule, Mask, Paint, Path, PathBuilder, Pixmap, Rect, Stroke, Transform,
};

const OUTER_MARGIN: f32 = 2.0;

pub struct RenderModel<'a> {
    pub phase: &'a OverlayPhase,
    pub messages: &'a [ChatMessage],
    pub context: &'a DesktopContext,
    pub editor: &'a TextEditor,
    pub waveform: [f32; 16],
    pub now: Instant,
    pub show_thinking: bool,
    pub toast: Option<&'a str>,
    pub provider_label: &'a str,
    pub model_label: &'a str,
    pub scroll_y: f32,
}

pub struct Frame {
    pub pixmap: Pixmap,
    pub logical_w: u32,
    pub logical_h: u32,
    pub max_scroll_y: f32,
    pub scroll_y: f32,
}

pub struct Renderer {
    font_system: FontSystem,
    swash_cache: SwashCache,
    ui: UiConfig,
    theme: ThemePalette,
    epoch: Instant,
}

impl Renderer {
    pub fn new(ui: UiConfig, theme: ThemePalette) -> Self {
        Self {
            font_system: FontSystem::new(),
            swash_cache: SwashCache::new(),
            ui,
            theme,
            epoch: Instant::now(),
        }
    }

    pub fn set_theme(&mut self, theme: ThemePalette) {
        self.theme = theme;
    }

    pub fn set_ui(&mut self, ui: UiConfig) {
        self.ui = ui;
    }

    /// Computes the logical size for the phase (and content), then renders at `scale` (e.g. 1.6).
    pub fn render(&mut self, model: &RenderModel, scale: f64) -> Frame {
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };

        match model.phase {
            OverlayPhase::Hidden | OverlayPhase::PendingPress { .. } => Self::render_hidden(),
            OverlayPhase::RecordingPill {
                mode,
                started_at,
                hands_free,
                ..
            } => self.render_pill(
                model,
                scale,
                *mode,
                Some(*started_at),
                *hands_free,
                false,
            ),
            OverlayPhase::Transcribing { mode, .. } => {
                self.render_pill(model, scale, *mode, None, false, true)
            }
            OverlayPhase::PromptBar => self.render_prompt_bar(model, scale),
            OverlayPhase::StreamingCard | OverlayPhase::ResponseCard => {
                let streaming = matches!(model.phase, OverlayPhase::StreamingCard);
                self.render_card(model, scale, streaming)
            }
        }
    }

    fn render_hidden() -> Frame {
        Frame {
            pixmap: Pixmap::new(1, 1).expect("1x1 pixmap allocation"),
            logical_w: 1,
            logical_h: 1,
            max_scroll_y: 0.0,
            scroll_y: 0.0,
        }
    }

    fn bg_alpha(&self) -> u8 {
        (self.ui.opacity.clamp(0.1, 1.0) * 255.0).round() as u8
    }

    fn render_pill(
        &mut self,
        model: &RenderModel,
        scale: f64,
        mode: TriggerMode,
        started_at: Option<Instant>,
        hands_free: bool,
        transcribing: bool,
    ) -> Frame {
        let logical_w = self.ui.pill_width.max(180);
        let logical_h = self.ui.pill_height.max(36);
        let s = scale as f32;
        let mut pixmap = alloc_pixmap(logical_w, logical_h, scale);

        let card_x = OUTER_MARGIN;
        let card_y = OUTER_MARGIN;
        let card_w = logical_w as f32 - OUTER_MARGIN * 2.0;
        let card_h = logical_h as f32 - OUTER_MARGIN * 2.0;
        let radius = (logical_h as f32 - 4.0) * 0.5;

        let bg_color = parse_hex_rgba(&self.theme.surface_container_high, self.bg_alpha());
        let accent_hex = match mode {
            TriggerMode::Query => self.theme.primary.as_str(),
            TriggerMode::Dictate => self.theme.tertiary.as_str(),
        };
        let accent = parse_hex_rgba(accent_hex, 255);

        fill_rounded_rect(&mut pixmap, card_x, card_y, card_w, card_h, radius, bg_color, s, None);
        stroke_rounded_rect(
            &mut pixmap,
            card_x,
            card_y,
            card_w,
            card_h,
            radius,
            1.5,
            accent,
            s,
            None,
        );

        let elapsed = match started_at {
            Some(t) => model.now.saturating_duration_since(t).as_secs_f32(),
            None => model.now.saturating_duration_since(self.epoch).as_secs_f32(),
        };
        let cy = logical_h as f32 * 0.5;

        // Pulsing status dot on the left.
        let pulse = 0.55 + 0.45 * (elapsed * 5.0).sin();
        let dot_alpha = (pulse.clamp(0.15, 1.0) * 255.0).round() as u8;
        let dot_color = if transcribing {
            parse_hex_rgba(accent_hex, dot_alpha)
        } else {
            parse_hex_rgba(&self.theme.error, dot_alpha)
        };
        let dot_cx = card_x + 16.0;
        fill_circle(&mut pixmap, dot_cx, cy, 4.5, dot_color, s, None);

        // 16 symmetric vertical waveform bars (or traveling shimmer while transcribing).
        let wave_x = dot_cx + 13.0;
        let bar_w = 2.5;
        let bar_gap = 2.0;
        let max_bar_h = (card_h - 16.0).max(12.0);
        for i in 0..16 {
            let (level, bar_alpha) = if transcribing {
                let phase = elapsed * 6.0 - (i as f32) * 0.45;
                let wave = (0.5 + 0.5 * phase.sin()).powi(2);
                (0.18 + 0.78 * wave, (130.0 + 125.0 * wave).round() as u8)
            } else {
                (model.waveform[i].clamp(0.0, 1.0), 240)
            };
            let bar_h = 3.0 + level * (max_bar_h - 3.0);
            let bx = wave_x + (i as f32) * (bar_w + bar_gap);
            let by = cy - bar_h * 0.5;
            let bar_color = parse_hex_rgba(accent_hex, bar_alpha);
            fill_rounded_rect(
                &mut pixmap,
                bx,
                by,
                bar_w,
                bar_h,
                bar_w * 0.5,
                bar_color,
                s,
                None,
            );
        }
        let wave_end_x = wave_x + 16.0 * bar_w + 15.0 * bar_gap;

        // Timer on the right during recording.
        let mut right_limit = card_x + card_w - 12.0;
        let timer_font = (self.ui.font_size * 0.86).clamp(11.0, 14.0);
        let timer_lh = (timer_font * 1.3).round();
        if let Some(start) = started_at {
            let secs = model.now.saturating_duration_since(start).as_secs();
            let timer_str = format!("{}:{:02}", secs / 60, secs % 60);
            let timer_color = hex_cosmic(&self.theme.on_surface_variant, 255);
            let attrs = Attrs::new()
                .family(mono_family(&self.ui))
                .color(timer_color);
            let buf = shape_plain(
                &mut self.font_system,
                &timer_str,
                timer_font,
                timer_lh,
                80.0,
                s,
                attrs,
                Wrap::None,
            );
            let (tw, th) = measure_buffer(&buf, s);
            let tx = right_limit - tw;
            let ty = cy - th * 0.5;
            draw_buffer(
                &mut self.font_system,
                &mut self.swash_cache,
                &buf,
                &mut pixmap,
                tx,
                ty,
                s,
                timer_color,
                None,
            );
            right_limit = tx - 8.0;
        }

        // Status label.
        let label = if transcribing {
            "Transcribing…".to_string()
        } else {
            let base = match mode {
                TriggerMode::Query => "Listening…".to_string(),
                TriggerMode::Dictate => match model
                    .context
                    .window_app_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                {
                    Some(app) => format!("Dictating → {}", truncate_chars(app, 14)),
                    None => "Dictating…".to_string(),
                },
            };
            if hands_free {
                format!("{base} · Tap to stop")
            } else {
                base
            }
        };

        let label_x = wave_end_x + 10.0;
        let label_max_w = (right_limit - label_x).max(20.0);
        let label_font = (self.ui.font_size * 0.90).clamp(11.5, 14.5);
        let label_lh = (label_font * 1.3).round();
        let label_color = hex_cosmic(&self.theme.on_surface, 255);
        let label_attrs = Attrs::new()
            .family(sans_family(&self.ui))
            .color(label_color);
        let label_buf = shape_plain(
            &mut self.font_system,
            &label,
            label_font,
            label_lh,
            label_max_w,
            s,
            label_attrs,
            Wrap::None,
        );
        let (_, lh) = measure_buffer(&label_buf, s);
        let clip = PhysRect::from_logical(label_x, card_y, label_max_w, card_h, s);
        draw_buffer(
            &mut self.font_system,
            &mut self.swash_cache,
            &label_buf,
            &mut pixmap,
            label_x,
            cy - lh * 0.5,
            s,
            label_color,
            Some(clip),
        );

        Frame {
            pixmap,
            logical_w,
            logical_h,
            max_scroll_y: 0.0,
            scroll_y: 0.0,
        }
    }

    fn render_prompt_bar(&mut self, model: &RenderModel, scale: f64) -> Frame {
        let logical_w = self.ui.width.max(340);
        let s = scale as f32;

        let card_x = OUTER_MARGIN;
        let card_y = OUTER_MARGIN;
        let card_w = logical_w as f32 - OUTER_MARGIN * 2.0;
        let pad_x = 14.0;
        let pad_y = 12.0;
        let input_pad_x = 12.0;
        let input_pad_y = 10.0;
        let gap_above_footer = 10.0;
        let footer_h = 24.0;

        let input_w = (card_w - 2.0 * pad_x).max(80.0);
        let text_w = (input_w - 2.0 * input_pad_x).max(40.0);
        let font_size = self.ui.font_size;
        let line_height = (font_size * 1.38).round();

        let editor_layout = self.layout_editor(
            model.editor,
            "Ask anything…",
            font_size,
            line_height,
            text_w,
            s,
        );

        let min_h = self.ui.prompt_height.max(84);
        let max_h = 220u32.max(min_h);
        let desired_input_h = editor_layout.total_h.max(line_height) + input_pad_y * 2.0;
        let desired_total_h =
            OUTER_MARGIN * 2.0 + pad_y + desired_input_h + gap_above_footer + footer_h + pad_y;
        let logical_h = (desired_total_h.ceil() as u32).clamp(min_h, max_h);

        let mut pixmap = alloc_pixmap(logical_w, logical_h, scale);
        let card_h = logical_h as f32 - OUTER_MARGIN * 2.0;

        let bg = parse_hex_rgba(&self.theme.surface_container, self.bg_alpha());
        let border = parse_hex_rgba(&self.theme.outline_variant, 255);
        fill_rounded_rect(
            &mut pixmap,
            card_x,
            card_y,
            card_w,
            card_h,
            self.ui.corner_radius,
            bg,
            s,
            None,
        );
        stroke_rounded_rect(
            &mut pixmap,
            card_x,
            card_y,
            card_w,
            card_h,
            self.ui.corner_radius,
            1.0,
            border,
            s,
            None,
        );

        // Input box.
        let input_x = card_x + pad_x;
        let input_y = card_y + pad_y;
        let input_h = (card_h - pad_y * 2.0 - gap_above_footer - footer_h).max(line_height + 12.0);
        let input_bg = parse_hex_rgba(&self.theme.surface_container_low, 255);
        fill_rounded_rect(&mut pixmap, input_x, input_y, input_w, input_h, 12.0, input_bg, s, None);

        let text_x = input_x + input_pad_x;
        let text_y = input_y + input_pad_y;
        let text_viewport_h = (input_h - input_pad_y * 2.0).max(line_height);
        self.draw_editor(
            &mut pixmap,
            &editor_layout,
            text_x,
            text_y,
            text_w,
            text_viewport_h,
            s,
        );

        // Bottom row: context chips on left, model pill + hint/toast on right.
        let row_y = input_y + input_h + gap_above_footer;
        self.draw_prompt_bottom_row(
            &mut pixmap,
            model,
            card_x + pad_x,
            row_y,
            card_w - 2.0 * pad_x,
            footer_h,
            s,
        );

        Frame {
            pixmap,
            logical_w,
            logical_h,
            max_scroll_y: 0.0,
            scroll_y: 0.0,
        }
    }

    fn draw_prompt_bottom_row(
        &mut self,
        pixmap: &mut Pixmap,
        model: &RenderModel,
        row_x: f32,
        row_y: f32,
        row_w: f32,
        row_h: f32,
        s: f32,
    ) {
        let chip_font = (self.ui.font_size * 0.78).clamp(10.5, 12.5);
        let chip_lh = (chip_font * 1.25).round();
        let chip_h = 22.0_f32.min(row_h);
        let chip_cy = row_y + (row_h - chip_h) * 0.5;

        // Measure right side first: model pill + hint/toast.
        let hint_text = model.toast.unwrap_or("⏎ Ask · Esc");
        let hint_color = if model.toast.is_some() {
            hex_cosmic(&self.theme.primary, 255)
        } else {
            hex_cosmic(&self.theme.on_surface_variant, 255)
        };
        let hint_attrs = Attrs::new()
            .family(sans_family(&self.ui))
            .color(hint_color);
        let hint_buf = shape_plain(
            &mut self.font_system,
            hint_text,
            chip_font,
            chip_lh,
            220.0,
            s,
            hint_attrs,
            Wrap::None,
        );
        let (hint_w, hint_th) = measure_buffer(&hint_buf, s);

        let model_label = format!(
            "{} · {}",
            truncate_chars(model.provider_label, 18),
            truncate_chars(model.model_label, 24)
        );
        let model_color = hex_cosmic(&self.theme.on_surface_variant, 255);
        let model_attrs = Attrs::new()
            .family(sans_family(&self.ui))
            .color(model_color);
        let model_buf = shape_plain(
            &mut self.font_system,
            &model_label,
            chip_font,
            chip_lh,
            260.0,
            s,
            model_attrs,
            Wrap::None,
        );
        let (model_tw, model_th) = measure_buffer(&model_buf, s);
        let model_pill_w = model_tw + 14.0;

        let right_end = row_x + row_w;
        let hint_x = right_end - hint_w;
        draw_buffer(
            &mut self.font_system,
            &mut self.swash_cache,
            &hint_buf,
            pixmap,
            hint_x,
            row_y + (row_h - hint_th) * 0.5,
            s,
            hint_color,
            None,
        );

        let model_pill_x = hint_x - 8.0 - model_pill_w;
        if model_pill_x > row_x + 40.0 {
            let pill_bg = parse_hex_rgba(&self.theme.surface_container_highest, 220);
            fill_rounded_rect(
                pixmap,
                model_pill_x,
                chip_cy,
                model_pill_w,
                chip_h,
                7.0,
                pill_bg,
                s,
                None,
            );
            draw_buffer(
                &mut self.font_system,
                &mut self.swash_cache,
                &model_buf,
                pixmap,
                model_pill_x + 7.0,
                chip_cy + (chip_h - model_th) * 0.5,
                s,
                model_color,
                None,
            );
        }

        let left_limit = (model_pill_x - 8.0).max(row_x);
        let chips = collect_context_chips(model.context);
        let mut cx = row_x;

        for (label, attached) in chips {
            let fg_hex = if attached {
                &self.theme.on_secondary_container
            } else {
                &self.theme.on_surface_variant
            };
            let fg = hex_cosmic(fg_hex, 255);
            let attrs = Attrs::new().family(sans_family(&self.ui)).color(fg);
            let buf = shape_plain(
                &mut self.font_system,
                &label,
                chip_font,
                chip_lh,
                220.0,
                s,
                attrs,
                Wrap::None,
            );
            let (tw, th) = measure_buffer(&buf, s);
            let cw = tw + 14.0;
            if cx + cw > left_limit {
                break;
            }
            if attached {
                let bg = parse_hex_rgba(&self.theme.secondary_container, 255);
                fill_rounded_rect(pixmap, cx, chip_cy, cw, chip_h, 7.0, bg, s, None);
            } else {
                let outline = parse_hex_rgba(&self.theme.outline_variant, 255);
                stroke_rounded_rect(pixmap, cx, chip_cy, cw, chip_h, 7.0, 1.0, outline, s, None);
            }
            draw_buffer(
                &mut self.font_system,
                &mut self.swash_cache,
                &buf,
                pixmap,
                cx + 7.0,
                chip_cy + (chip_h - th) * 0.5,
                s,
                fg,
                None,
            );
            cx += cw + 6.0;
        }
    }

    fn render_card(&mut self, model: &RenderModel, scale: f64, streaming: bool) -> Frame {
        let logical_w = self.ui.width.max(360);
        let s = scale as f32;

        let card_x = OUTER_MARGIN;
        let card_y = OUTER_MARGIN;
        let card_w = logical_w as f32 - OUTER_MARGIN * 2.0;
        let pad_x = 16.0;
        let pad_top = 14.0;
        let pad_bottom = 12.0;

        let inner_w = (card_w - 2.0 * pad_x).max(120.0);
        let content_w = (inner_w - 10.0).max(100.0);

        // Follow-up input box layout.
        let editor_font = self.ui.font_size;
        let editor_lh = (editor_font * 1.38).round();
        let editor_pad_x = 12.0;
        let editor_pad_y = 9.0;
        let editor_text_w = (inner_w - 2.0 * editor_pad_x).max(60.0);
        let editor_layout = self.layout_editor(
            model.editor,
            "Ask a follow-up, or hold ROG key…",
            editor_font,
            editor_lh,
            editor_text_w,
            s,
        );
        let max_editor_text_h = editor_lh * 3.0;
        let editor_box_h =
            editor_layout.total_h.clamp(editor_lh, max_editor_text_h) + editor_pad_y * 2.0;

        let divider_gap = 10.0;
        let footer_gap = 8.0;
        let footer_h = 20.0;
        let pinned_bottom_h =
            divider_gap + 1.0 + divider_gap + editor_box_h + footer_gap + footer_h + pad_bottom;

        // Layout conversation messages.
        let conv = self.build_conversation_items(model, content_w, s, streaming);

        let min_h = 200u32;
        let max_h = self.ui.max_height.max(min_h);
        let desired_h =
            (OUTER_MARGIN * 2.0 + pad_top + conv.total_h.max(48.0) + pinned_bottom_h).ceil() as u32;
        let logical_h = desired_h.clamp(min_h, max_h);

        let mut pixmap = alloc_pixmap(logical_w, logical_h, scale);
        let card_h = logical_h as f32 - OUTER_MARGIN * 2.0;

        let bg = parse_hex_rgba(&self.theme.surface_container, self.bg_alpha());
        let border = parse_hex_rgba(&self.theme.outline_variant, 255);
        fill_rounded_rect(
            &mut pixmap,
            card_x,
            card_y,
            card_w,
            card_h,
            self.ui.corner_radius,
            bg,
            s,
            None,
        );
        stroke_rounded_rect(
            &mut pixmap,
            card_x,
            card_y,
            card_w,
            card_h,
            self.ui.corner_radius,
            1.0,
            border,
            s,
            None,
        );

        let viewport_x = card_x + pad_x;
        let viewport_y = card_y + pad_top;
        let viewport_h = (card_h - pad_top - pinned_bottom_h).max(40.0);

        let max_scroll_y = (conv.total_h - viewport_h).max(0.0);
        let used_scroll_y = if model.scroll_y == f32::MAX || model.scroll_y >= max_scroll_y {
            max_scroll_y
        } else {
            model.scroll_y.max(0.0)
        };

        // Draw scrollable conversation clipped to viewport.
        let phys_clip = PhysRect::from_logical(viewport_x, viewport_y, inner_w, viewport_h, s);
        let clip_mask = make_clip_mask(pixmap.width(), pixmap.height(), viewport_x, viewport_y, inner_w, viewport_h, s);
        self.draw_conversation_items(
            &mut pixmap,
            &conv,
            viewport_x,
            viewport_y,
            content_w,
            viewport_h,
            used_scroll_y,
            phys_clip,
            clip_mask.as_ref(),
            s,
        );

        // Scrollbar thumb if content overflows.
        if max_scroll_y > 0.0 && conv.total_h > 0.0 {
            let track_x = card_x + card_w - 8.0;
            let thumb_w = 3.5;
            let thumb_h = ((viewport_h / conv.total_h) * viewport_h).clamp(24.0, viewport_h);
            let frac = used_scroll_y / max_scroll_y;
            let thumb_y = viewport_y + frac * (viewport_h - thumb_h);
            let thumb_color = parse_hex_rgba(&self.theme.outline, 165);
            fill_rounded_rect(
                &mut pixmap,
                track_x,
                thumb_y,
                thumb_w,
                thumb_h,
                thumb_w * 0.5,
                thumb_color,
                s,
                None,
            );
        }

        // Divider above pinned bottom.
        let divider_y = viewport_y + viewport_h + divider_gap;
        fill_rect(
            &mut pixmap,
            card_x + pad_x,
            divider_y,
            inner_w,
            1.0,
            parse_hex_rgba(&self.theme.outline_variant, 180),
            s,
            None,
        );

        // Pinned follow-up TextEditor box.
        let editor_box_x = card_x + pad_x;
        let editor_box_y = divider_y + 1.0 + divider_gap;
        fill_rounded_rect(
            &mut pixmap,
            editor_box_x,
            editor_box_y,
            inner_w,
            editor_box_h,
            12.0,
            parse_hex_rgba(&self.theme.surface_container_low, 255),
            s,
            None,
        );
        self.draw_editor(
            &mut pixmap,
            &editor_layout,
            editor_box_x + editor_pad_x,
            editor_box_y + editor_pad_y,
            editor_text_w,
            (editor_box_h - editor_pad_y * 2.0).max(editor_lh),
            s,
        );

        // Footer hints / toast.
        let footer_y = editor_box_y + editor_box_h + footer_gap;
        self.draw_card_footer(
            &mut pixmap,
            model,
            streaming,
            card_x + pad_x,
            footer_y,
            inner_w,
            footer_h,
            s,
        );

        Frame {
            pixmap,
            logical_w,
            logical_h,
            max_scroll_y,
            scroll_y: used_scroll_y,
        }
    }

    fn draw_card_footer(
        &mut self,
        pixmap: &mut Pixmap,
        model: &RenderModel,
        streaming: bool,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        s: f32,
    ) {
        let font = (self.ui.font_size * 0.78).clamp(10.5, 12.5);
        let lh = (font * 1.25).round();

        let model_label = format!(
            "{} · {}",
            truncate_chars(model.provider_label, 18),
            truncate_chars(model.model_label, 24)
        );
        let model_color = hex_cosmic(&self.theme.on_surface_variant, 220);
        let model_attrs = Attrs::new()
            .family(sans_family(&self.ui))
            .color(model_color);
        let model_buf = shape_plain(
            &mut self.font_system,
            &model_label,
            font,
            lh,
            240.0,
            s,
            model_attrs,
            Wrap::None,
        );
        let (mw, mh) = measure_buffer(&model_buf, s);

        let footer_text = if let Some(toast) = model.toast {
            toast
        } else if streaming {
            "Esc Stop"
        } else {
            "Alt+C Copy · Alt+Y Code · Ctrl+N New · Esc Close"
        };
        let footer_color = if model.toast.is_some() {
            hex_cosmic(&self.theme.primary, 255)
        } else {
            hex_cosmic(&self.theme.on_surface_variant, 255)
        };
        let footer_attrs = Attrs::new()
            .family(sans_family(&self.ui))
            .color(footer_color);
        let max_footer_w = (w - mw - 12.0).max(120.0);
        let footer_buf = shape_plain(
            &mut self.font_system,
            footer_text,
            font,
            lh,
            max_footer_w,
            s,
            footer_attrs,
            Wrap::None,
        );
        let (_, fh) = measure_buffer(&footer_buf, s);
        let clip = PhysRect::from_logical(x, y, max_footer_w, h, s);
        draw_buffer(
            &mut self.font_system,
            &mut self.swash_cache,
            &footer_buf,
            pixmap,
            x,
            y + (h - fh) * 0.5,
            s,
            footer_color,
            Some(clip),
        );

        if w > mw + 160.0 {
            draw_buffer(
                &mut self.font_system,
                &mut self.swash_cache,
                &model_buf,
                pixmap,
                x + w - mw,
                y + (h - mh) * 0.5,
                s,
                model_color,
                None,
            );
        }
    }

    fn build_conversation_items(
        &mut self,
        model: &RenderModel,
        content_w: f32,
        s: f32,
        streaming: bool,
    ) -> ConversationLayout {
        let mut items = Vec::new();
        let mut y = 0.0_f32;
        let base_font = self.ui.font_size;
        let base_lh = (base_font * 1.42).round();
        let small_font = (base_font * 0.80).clamp(10.5, 12.5);
        let small_lh = (small_font * 1.3).round();
        let mut first_user_seen = false;

        for (msg_idx, msg) in model.messages.iter().enumerate() {
            if msg_idx > 0 {
                y += 12.0;
            }

            match msg.role {
                Role::User => {
                    let bubble_pad_x = 12.0;
                    let bubble_pad_y = 8.0;
                    let max_bubble_w = (content_w * 0.86).max(140.0);
                    let max_text_w = (max_bubble_w - 2.0 * bubble_pad_x).max(60.0);

                    let fg = hex_cosmic(&self.theme.on_primary_container, 255);
                    let attrs = Attrs::new().family(sans_family(&self.ui)).color(fg);
                    let buf = shape_plain(
                        &mut self.font_system,
                        &msg.display_text,
                        base_font,
                        base_lh,
                        max_text_w,
                        s,
                        attrs,
                        Wrap::WordOrGlyph,
                    );
                    let (tw, th) = measure_buffer(&buf, s);
                    let bubble_w = (tw + bubble_pad_x * 2.0).clamp(48.0, max_bubble_w);
                    let bubble_h = th.max(base_lh) + bubble_pad_y * 2.0;
                    let bubble_x_off = (content_w - bubble_w).max(0.0);

                    items.push(ConvItem {
                        y,
                        h: bubble_h,
                        kind: ConvKind::UserBubble {
                            x_off: bubble_x_off,
                            w: bubble_w,
                            pad_x: bubble_pad_x,
                            pad_y: bubble_pad_y,
                            buf,
                            fg,
                        },
                    });
                    y += bubble_h;

                    if !first_user_seen {
                        first_user_seen = true;
                        if let Some(summary) = format_attached_summary(model.context) {
                            y += 4.0;
                            let fg_meta = hex_cosmic(&self.theme.on_surface_variant, 230);
                            let meta_attrs =
                                Attrs::new().family(sans_family(&self.ui)).color(fg_meta);
                            let meta_buf = shape_plain(
                                &mut self.font_system,
                                &summary,
                                small_font,
                                small_lh,
                                content_w,
                                s,
                                meta_attrs,
                                Wrap::WordOrGlyph,
                            );
                            let (mw, mh) = measure_buffer(&meta_buf, s);
                            let x_off = (content_w - mw).max(0.0);
                            items.push(ConvItem {
                                y,
                                h: mh,
                                kind: ConvKind::Text {
                                    x_off,
                                    buf: meta_buf,
                                    fg: fg_meta,
                                },
                            });
                            y += mh;
                        }
                    }
                }
                Role::Assistant => {
                    let mut has_content_above = false;

                    if !msg.reasoning.is_empty() {
                        let chip_label = if msg.thinking_started_at.is_some() {
                            "Thinking… · Ctrl+T".to_string()
                        } else if let Some(dur) = msg.thinking_duration {
                            format!("Thinking ({:.1}s) · Ctrl+T", dur.as_secs_f32())
                        } else {
                            "Thinking · Ctrl+T".to_string()
                        };
                        let chip_fg = hex_cosmic(&self.theme.on_surface_variant, 255);
                        let chip_attrs = Attrs::new()
                            .family(sans_family(&self.ui))
                            .color(chip_fg);
                        let chip_buf = shape_plain(
                            &mut self.font_system,
                            &chip_label,
                            small_font,
                            small_lh,
                            content_w,
                            s,
                            chip_attrs,
                            Wrap::None,
                        );
                        let (cw, ch) = measure_buffer(&chip_buf, s);
                        let pill_w = cw + 16.0;
                        let pill_h = (ch + 6.0).max(22.0);
                        items.push(ConvItem {
                            y,
                            h: pill_h,
                            kind: ConvKind::ThinkingChip {
                                w: pill_w,
                                buf: chip_buf,
                                fg: chip_fg,
                            },
                        });
                        y += pill_h;
                        has_content_above = true;

                        if model.show_thinking {
                            y += 6.0;
                            let r_font = (base_font * 0.90).max(11.0);
                            let r_lh = (r_font * 1.38).round();
                            let r_fg = hex_cosmic(&self.theme.on_surface_variant, 235);
                            let r_attrs = Attrs::new()
                                .family(sans_family(&self.ui))
                                .style(Style::Italic)
                                .color(r_fg);
                            let r_buf = shape_plain(
                                &mut self.font_system,
                                &msg.reasoning,
                                r_font,
                                r_lh,
                                content_w,
                                s,
                                r_attrs,
                                Wrap::WordOrGlyph,
                            );
                            let (_, rh) = measure_buffer(&r_buf, s);
                            items.push(ConvItem {
                                y,
                                h: rh,
                                kind: ConvKind::Text {
                                    x_off: 0.0,
                                    buf: r_buf,
                                    fg: r_fg,
                                },
                            });
                            y += rh;
                        }
                    }

                    if !msg.display_text.is_empty() {
                        if has_content_above {
                            y += 8.0;
                        }
                        let blocks = parse_markdown(&msg.display_text);
                        for (b_idx, block) in blocks.iter().enumerate() {
                            if b_idx > 0 {
                                y += 7.0;
                            }
                            y = self.layout_md_block(block, content_w, s, y, &mut items);
                        }
                        has_content_above = true;
                    } else if streaming && msg.reasoning.is_empty() && msg.error.is_none() {
                        let elapsed = model.now.saturating_duration_since(self.epoch).as_secs_f32();
                        let alpha = ((0.45 + 0.55 * (elapsed * 4.5).sin().abs()) * 255.0)
                            .round() as u8;
                        let dot_fg = hex_cosmic(&self.theme.primary, alpha);
                        let attrs = Attrs::new()
                            .family(sans_family(&self.ui))
                            .weight(Weight::BOLD)
                            .color(dot_fg);
                        let buf = shape_plain(
                            &mut self.font_system,
                            "…",
                            base_font * 1.2,
                            base_lh,
                            40.0,
                            s,
                            attrs,
                            Wrap::None,
                        );
                        let (_, th) = measure_buffer(&buf, s);
                        items.push(ConvItem {
                            y,
                            h: th,
                            kind: ConvKind::Text {
                                x_off: 0.0,
                                buf,
                                fg: dot_fg,
                            },
                        });
                        y += th;
                        has_content_above = true;
                    }

                    if let Some(err) = &msg.error {
                        if has_content_above {
                            y += 8.0;
                        }
                        let err_pad_x = 12.0;
                        let err_pad_y = 8.0;
                        let err_fg = hex_cosmic(&self.theme.on_error_container, 255);
                        let attrs = Attrs::new()
                            .family(sans_family(&self.ui))
                            .color(err_fg);
                        let buf = shape_plain(
                            &mut self.font_system,
                            err,
                            base_font,
                            base_lh,
                            (content_w - 2.0 * err_pad_x).max(60.0),
                            s,
                            attrs,
                            Wrap::WordOrGlyph,
                        );
                        let (_, eh) = measure_buffer(&buf, s);
                        let banner_h = eh + err_pad_y * 2.0;
                        items.push(ConvItem {
                            y,
                            h: banner_h,
                            kind: ConvKind::ErrorBanner {
                                w: content_w,
                                pad_x: err_pad_x,
                                pad_y: err_pad_y,
                                buf,
                                fg: err_fg,
                            },
                        });
                        y += banner_h;
                    }
                }
            }
        }

        ConversationLayout { items, total_h: y }
    }

    fn layout_md_block(
        &mut self,
        block: &MdBlock,
        content_w: f32,
        s: f32,
        mut y: f32,
        items: &mut Vec<ConvItem>,
    ) -> f32 {
        let base_font = self.ui.font_size;
        let base_lh = (base_font * 1.42).round();

        match block {
            MdBlock::Heading { level, spans } => {
                let scale_factor = match level {
                    1 => 1.28,
                    2 => 1.15,
                    _ => 1.06,
                };
                let h_font = base_font * scale_factor;
                let h_lh = (h_font * 1.32).round();
                let fg = hex_cosmic(&self.theme.primary, 255);
                let buf = self.shape_md_spans(spans, h_font, h_lh, content_w, s, fg, true, false);
                let (_, bh) = measure_buffer(&buf, s);
                y += 2.0;
                items.push(ConvItem {
                    y,
                    h: bh,
                    kind: ConvKind::Text {
                        x_off: 0.0,
                        buf,
                        fg,
                    },
                });
                y += bh + 2.0;
            }
            MdBlock::Paragraph { spans } => {
                let fg = hex_cosmic(&self.theme.on_surface, 255);
                let buf =
                    self.shape_md_spans(spans, base_font, base_lh, content_w, s, fg, false, false);
                let (_, bh) = measure_buffer(&buf, s);
                items.push(ConvItem {
                    y,
                    h: bh,
                    kind: ConvKind::Text {
                        x_off: 0.0,
                        buf,
                        fg,
                    },
                });
                y += bh;
            }
            MdBlock::ListItem {
                ordered_index,
                depth,
                spans,
            } => {
                let bullet = match ordered_index {
                    Some(idx) => format!("{idx}."),
                    None => "•".to_string(),
                };
                let bullet_x = (*depth as f32) * 16.0 + 4.0;
                let text_x = bullet_x + if ordered_index.is_some() { 20.0 } else { 14.0 };
                let text_w = (content_w - text_x).max(60.0);

                let bullet_fg = hex_cosmic(&self.theme.primary, 255);
                let bullet_attrs = Attrs::new()
                    .family(sans_family(&self.ui))
                    .color(bullet_fg);
                let bullet_buf = shape_plain(
                    &mut self.font_system,
                    &bullet,
                    base_font,
                    base_lh,
                    28.0,
                    s,
                    bullet_attrs,
                    Wrap::None,
                );
                let fg = hex_cosmic(&self.theme.on_surface, 255);
                let text_buf =
                    self.shape_md_spans(spans, base_font, base_lh, text_w, s, fg, false, false);
                let (_, bh) = measure_buffer(&text_buf, s);
                items.push(ConvItem {
                    y,
                    h: bh,
                    kind: ConvKind::ListItem {
                        bullet_x,
                        bullet_buf,
                        bullet_fg,
                        text_x,
                        text_buf,
                        fg,
                    },
                });
                y += bh;
            }
            MdBlock::CodeBlock { lang, code } => {
                let pad_x = 11.0;
                let pad_y = 9.0;
                let code_w = (content_w - 2.0 * pad_x).max(80.0);

                let lang_buf = lang.as_deref().filter(|l| !l.is_empty()).map(|l| {
                    let l_font = (base_font * 0.76).clamp(10.0, 12.0);
                    let l_lh = (l_font * 1.25).round();
                    let l_fg = hex_cosmic(&self.theme.on_surface_variant, 230);
                    let l_attrs = Attrs::new().family(mono_family(&self.ui)).color(l_fg);
                    let buf = shape_plain(
                        &mut self.font_system,
                        l,
                        l_font,
                        l_lh,
                        code_w,
                        s,
                        l_attrs,
                        Wrap::None,
                    );
                    let (_, lh) = measure_buffer(&buf, s);
                    (buf, l_fg, lh)
                });

                let code_font = (base_font * 0.88).max(11.0);
                let code_lh = (code_font * 1.38).round();
                let code_fg = hex_cosmic(&self.theme.on_surface, 255);
                let code_attrs = Attrs::new().family(mono_family(&self.ui)).color(code_fg);
                let code_text = if code.is_empty() { " " } else { code.as_str() };
                let code_buf = shape_plain(
                    &mut self.font_system,
                    code_text,
                    code_font,
                    code_lh,
                    code_w,
                    s,
                    code_attrs,
                    Wrap::WordOrGlyph,
                );
                let (_, ch) = measure_buffer(&code_buf, s);

                let header_h = lang_buf.as_ref().map(|(_, _, lh)| *lh + 6.0).unwrap_or(0.0);
                let box_h = pad_y * 2.0 + header_h + ch;

                items.push(ConvItem {
                    y,
                    h: box_h,
                    kind: ConvKind::CodeBlock {
                        w: content_w,
                        pad_x,
                        pad_y,
                        header_h,
                        lang_buf,
                        code_buf,
                        code_fg,
                    },
                });
                y += box_h;
            }
            MdBlock::Quote { spans } => {
                let text_x = 12.0;
                let text_w = (content_w - text_x).max(60.0);
                let fg = hex_cosmic(&self.theme.on_surface_variant, 255);
                let buf =
                    self.shape_md_spans(spans, base_font, base_lh, text_w, s, fg, false, true);
                let (_, bh) = measure_buffer(&buf, s);
                items.push(ConvItem {
                    y,
                    h: bh,
                    kind: ConvKind::Quote {
                        text_x,
                        buf,
                        fg,
                    },
                });
                y += bh;
            }
            MdBlock::ThematicBreak => {
                y += 4.0;
                items.push(ConvItem {
                    y,
                    h: 1.0,
                    kind: ConvKind::ThematicBreak { w: content_w },
                });
                y += 5.0;
            }
        }
        y
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_conversation_items(
        &mut self,
        pixmap: &mut Pixmap,
        conv: &ConversationLayout,
        vx: f32,
        vy: f32,
        _content_w: f32,
        vh: f32,
        scroll_y: f32,
        phys_clip: PhysRect,
        clip_mask: Option<&Mask>,
        s: f32,
    ) {
        for item in &conv.items {
            let draw_y = vy + item.y - scroll_y;
            if draw_y + item.h < vy || draw_y > vy + vh {
                continue;
            }
            match &item.kind {
                ConvKind::UserBubble {
                    x_off,
                    w,
                    pad_x,
                    pad_y,
                    buf,
                    fg,
                } => {
                    let bg = parse_hex_rgba(&self.theme.primary_container, 255);
                    fill_rounded_rect(
                        pixmap,
                        vx + *x_off,
                        draw_y,
                        *w,
                        item.h,
                        14.0,
                        bg,
                        s,
                        clip_mask,
                    );
                    draw_buffer(
                        &mut self.font_system,
                        &mut self.swash_cache,
                        buf,
                        pixmap,
                        vx + *x_off + *pad_x,
                        draw_y + *pad_y,
                        s,
                        *fg,
                        Some(phys_clip),
                    );
                }
                ConvKind::ThinkingChip { w, buf, fg } => {
                    let bg = parse_hex_rgba(&self.theme.surface_container_high, 240);
                    let border = parse_hex_rgba(&self.theme.outline_variant, 255);
                    fill_rounded_rect(pixmap, vx, draw_y, *w, item.h, 8.0, bg, s, clip_mask);
                    stroke_rounded_rect(
                        pixmap,
                        vx,
                        draw_y,
                        *w,
                        item.h,
                        8.0,
                        1.0,
                        border,
                        s,
                        clip_mask,
                    );
                    let (_, th) = measure_buffer(buf, s);
                    draw_buffer(
                        &mut self.font_system,
                        &mut self.swash_cache,
                        buf,
                        pixmap,
                        vx + 8.0,
                        draw_y + (item.h - th) * 0.5,
                        s,
                        *fg,
                        Some(phys_clip),
                    );
                }
                ConvKind::Text { x_off, buf, fg } => {
                    draw_buffer(
                        &mut self.font_system,
                        &mut self.swash_cache,
                        buf,
                        pixmap,
                        vx + *x_off,
                        draw_y,
                        s,
                        *fg,
                        Some(phys_clip),
                    );
                }
                ConvKind::ListItem {
                    bullet_x,
                    bullet_buf,
                    bullet_fg,
                    text_x,
                    text_buf,
                    fg,
                } => {
                    draw_buffer(
                        &mut self.font_system,
                        &mut self.swash_cache,
                        bullet_buf,
                        pixmap,
                        vx + *bullet_x,
                        draw_y,
                        s,
                        *bullet_fg,
                        Some(phys_clip),
                    );
                    draw_buffer(
                        &mut self.font_system,
                        &mut self.swash_cache,
                        text_buf,
                        pixmap,
                        vx + *text_x,
                        draw_y,
                        s,
                        *fg,
                        Some(phys_clip),
                    );
                }
                ConvKind::CodeBlock {
                    w,
                    pad_x,
                    pad_y,
                    header_h,
                    lang_buf,
                    code_buf,
                    code_fg,
                } => {
                    let bg = parse_hex_rgba(&self.theme.surface_container_lowest, 255);
                    let border = parse_hex_rgba(&self.theme.outline_variant, 180);
                    fill_rounded_rect(pixmap, vx, draw_y, *w, item.h, 10.0, bg, s, clip_mask);
                    stroke_rounded_rect(
                        pixmap,
                        vx,
                        draw_y,
                        *w,
                        item.h,
                        10.0,
                        1.0,
                        border,
                        s,
                        clip_mask,
                    );
                    if let Some((lbuf, lfg, _)) = lang_buf {
                        draw_buffer(
                            &mut self.font_system,
                            &mut self.swash_cache,
                            lbuf,
                            pixmap,
                            vx + *pad_x,
                            draw_y + *pad_y - 1.0,
                            s,
                            *lfg,
                            Some(phys_clip),
                        );
                    }
                    draw_buffer(
                        &mut self.font_system,
                        &mut self.swash_cache,
                        code_buf,
                        pixmap,
                        vx + *pad_x,
                        draw_y + *pad_y + *header_h,
                        s,
                        *code_fg,
                        Some(phys_clip),
                    );
                }
                ConvKind::Quote { text_x, buf, fg } => {
                    let bar_color = parse_hex_rgba(&self.theme.primary, 255);
                    fill_rounded_rect(
                        pixmap,
                        vx + 2.0,
                        draw_y + 2.0,
                        3.0,
                        (item.h - 4.0).max(4.0),
                        1.5,
                        bar_color,
                        s,
                        clip_mask,
                    );
                    draw_buffer(
                        &mut self.font_system,
                        &mut self.swash_cache,
                        buf,
                        pixmap,
                        vx + *text_x,
                        draw_y,
                        s,
                        *fg,
                        Some(phys_clip),
                    );
                }
                ConvKind::ThematicBreak { w } => {
                    let line_color = parse_hex_rgba(&self.theme.outline_variant, 220);
                    fill_rect(pixmap, vx, draw_y, *w, 1.0, line_color, s, clip_mask);
                }
                ConvKind::ErrorBanner {
                    w,
                    pad_x,
                    pad_y,
                    buf,
                    fg,
                } => {
                    let bg = parse_hex_rgba(&self.theme.error_container, 255);
                    fill_rounded_rect(pixmap, vx, draw_y, *w, item.h, 10.0, bg, s, clip_mask);
                    draw_buffer(
                        &mut self.font_system,
                        &mut self.swash_cache,
                        buf,
                        pixmap,
                        vx + *pad_x,
                        draw_y + *pad_y,
                        s,
                        *fg,
                        Some(phys_clip),
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn shape_md_spans(
        &mut self,
        spans: &[StyledSpan],
        font_size: f32,
        line_height: f32,
        max_w: f32,
        s: f32,
        default_fg: CosmicColor,
        force_bold: bool,
        default_italic: bool,
    ) -> Buffer {
        let mut buf = Buffer::new(
            &mut self.font_system,
            Metrics::new((font_size * s).max(1.0), (line_height * s).max(1.0)),
        );
        buf.set_wrap(&mut self.font_system, Wrap::WordOrGlyph);
        buf.set_size(&mut self.font_system, Some((max_w * s).max(1.0)), None);

        let sans = sans_family(&self.ui);
        let mono = mono_family(&self.ui);
        let code_fg = hex_cosmic(&self.theme.tertiary, 255);
        let strike_fg = hex_cosmic(&self.theme.on_surface_variant, 210);

        let owned: Vec<(String, Attrs<'_>)> = spans
            .iter()
            .filter(|sp| !sp.text.is_empty())
            .map(|sp| {
                let mut a = Attrs::new().family(if sp.code { mono } else { sans });
                if force_bold || sp.bold {
                    a = a.weight(Weight::BOLD);
                }
                if default_italic || sp.italic {
                    a = a.style(Style::Italic);
                }
                let color = if sp.code {
                    code_fg
                } else if sp.strikethrough {
                    strike_fg
                } else {
                    default_fg
                };
                a = a.color(color);
                let text = if sp.strikethrough {
                    format!("~{}~", sp.text)
                } else {
                    sp.text.clone()
                };
                (text, a)
            })
            .collect();

        let default_attrs = Attrs::new().family(sans).color(default_fg);
        buf.set_rich_text(
            &mut self.font_system,
            owned.iter().map(|(t, a)| (t.as_str(), *a)),
            default_attrs,
            Shaping::Advanced,
        );
        buf.shape_until_scroll(&mut self.font_system, false);
        buf
    }

    fn layout_editor(
        &mut self,
        editor: &TextEditor,
        placeholder: &str,
        font_size: f32,
        line_height: f32,
        max_w: f32,
        s: f32,
    ) -> EditorLayout {
        let is_placeholder = editor.is_empty();
        let fg = if is_placeholder {
            hex_cosmic(&self.theme.on_surface_variant, 210)
        } else {
            hex_cosmic(&self.theme.on_surface, 255)
        };
        let attrs = Attrs::new().family(sans_family(&self.ui)).color(fg);
        let display = if is_placeholder {
            placeholder
        } else {
            editor.text()
        };
        let buf = shape_plain(
            &mut self.font_system,
            display,
            font_size,
            line_height,
            max_w,
            s,
            attrs,
            Wrap::WordOrGlyph,
        );

        let mut total_h = measure_buffer(&buf, s).1.max(line_height);
        let text = editor.text();
        let trailing_newline = !is_placeholder && text.ends_with('\n');
        if trailing_newline {
            total_h += line_height;
        }

        let (cursor_x, cursor_y, cursor_h) = if is_placeholder {
            (0.0, 0.0, line_height)
        } else {
            compute_cursor_pos(&buf, text, editor.cursor(), line_height, s)
        };

        let mut sel_rects = Vec::new();
        if !is_placeholder {
            if let Some(range) = editor.selection_range() {
                let (s_line, s_col) = byte_offset_to_line_col(text, range.start);
                let (e_line, e_col) = byte_offset_to_line_col(text, range.end);
                let c_start = Cursor::new_with_affinity(s_line, s_col, Affinity::Before);
                let c_end = Cursor::new_with_affinity(e_line, e_col, Affinity::After);

                for run in buf.layout_runs() {
                    if let Some((rx, rw)) = run.highlight(c_start, c_end) {
                        if rw > 0.0 {
                            sel_rects.push((
                                rx / s,
                                run.line_top / s,
                                rw / s,
                                run.line_height / s,
                            ));
                        }
                    } else if run.glyphs.is_empty() && run.line_i >= s_line && run.line_i < e_line
                    {
                        sel_rects.push((0.0, run.line_top / s, 6.0, run.line_height / s));
                    }
                }
            }
        }

        EditorLayout {
            buf,
            fg,
            total_h,
            cursor_x,
            cursor_y,
            cursor_h,
            sel_rects,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_editor(
        &mut self,
        pixmap: &mut Pixmap,
        layout: &EditorLayout,
        x: f32,
        y: f32,
        w: f32,
        viewport_h: f32,
        s: f32,
    ) {
        let mut scroll_y = 0.0_f32;
        if layout.total_h > viewport_h && layout.cursor_y + layout.cursor_h > viewport_h {
            scroll_y =
                (layout.cursor_y + layout.cursor_h - viewport_h).min(layout.total_h - viewport_h);
        }

        let phys_clip = PhysRect::from_logical(x - 1.0, y, w + 3.0, viewport_h, s);
        let clip_mask = make_clip_mask(pixmap.width(), pixmap.height(), x - 1.0, y, w + 3.0, viewport_h, s);

        let sel_color = parse_hex_rgba(&self.theme.primary_container, 220);
        for &(sx, sy, sw, sh) in &layout.sel_rects {
            fill_rounded_rect(
                pixmap,
                x + sx,
                y + sy - scroll_y,
                sw,
                sh,
                3.0,
                sel_color,
                s,
                clip_mask.as_ref(),
            );
        }

        draw_buffer(
            &mut self.font_system,
            &mut self.swash_cache,
            &layout.buf,
            pixmap,
            x,
            y - scroll_y,
            s,
            layout.fg,
            Some(phys_clip),
        );

        // 2px primary cursor bar.
        let cursor_color = parse_hex_rgba(&self.theme.primary, 255);
        let cx = (x + layout.cursor_x).min(x + w);
        let cy = y + layout.cursor_y - scroll_y + 1.5;
        let ch = (layout.cursor_h - 3.0).max(8.0);
        fill_rounded_rect(
            pixmap,
            cx,
            cy,
            2.0,
            ch,
            1.0,
            cursor_color,
            s,
            clip_mask.as_ref(),
        );
    }
}

/// Converts premultiplied RGBA (tiny-skia) into little-endian wl_shm Argb8888 (bytes B,G,R,A).
pub fn rgba_to_wl_argb8888(src_rgba_premul: &[u8], dst_bgra: &mut [u8]) {
    for (src, dst) in src_rgba_premul
        .chunks_exact(4)
        .zip(dst_bgra.chunks_exact_mut(4))
    {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
        dst[3] = src[3];
    }
}

struct EditorLayout {
    buf: Buffer,
    fg: CosmicColor,
    total_h: f32,
    cursor_x: f32,
    cursor_y: f32,
    cursor_h: f32,
    sel_rects: Vec<(f32, f32, f32, f32)>,
}

struct ConversationLayout {
    items: Vec<ConvItem>,
    total_h: f32,
}

struct ConvItem {
    y: f32,
    h: f32,
    kind: ConvKind,
}

enum ConvKind {
    UserBubble {
        x_off: f32,
        w: f32,
        pad_x: f32,
        pad_y: f32,
        buf: Buffer,
        fg: CosmicColor,
    },
    ThinkingChip {
        w: f32,
        buf: Buffer,
        fg: CosmicColor,
    },
    Text {
        x_off: f32,
        buf: Buffer,
        fg: CosmicColor,
    },
    ListItem {
        bullet_x: f32,
        bullet_buf: Buffer,
        bullet_fg: CosmicColor,
        text_x: f32,
        text_buf: Buffer,
        fg: CosmicColor,
    },
    CodeBlock {
        w: f32,
        pad_x: f32,
        pad_y: f32,
        header_h: f32,
        lang_buf: Option<(Buffer, CosmicColor, f32)>,
        code_buf: Buffer,
        code_fg: CosmicColor,
    },
    Quote {
        text_x: f32,
        buf: Buffer,
        fg: CosmicColor,
    },
    ThematicBreak {
        w: f32,
    },
    ErrorBanner {
        w: f32,
        pad_x: f32,
        pad_y: f32,
        buf: Buffer,
        fg: CosmicColor,
    },
}

#[derive(Clone, Copy)]
struct PhysRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

impl PhysRect {
    fn from_logical(x: f32, y: f32, w: f32, h: f32, s: f32) -> Self {
        let left = (x * s).floor() as i32;
        let top = (y * s).floor() as i32;
        let right = ((x + w) * s).ceil() as i32;
        let bottom = ((y + h) * s).ceil() as i32;
        Self {
            left,
            top,
            right: right.max(left),
            bottom: bottom.max(top),
        }
    }
}

fn sans_family(ui: &UiConfig) -> Family<'_> {
    let name = ui.font_family.trim();
    if name.is_empty() {
        Family::SansSerif
    } else {
        Family::Name(name)
    }
}

fn mono_family(ui: &UiConfig) -> Family<'_> {
    let name = ui.mono_font_family.trim();
    if name.is_empty() {
        Family::Monospace
    } else {
        Family::Name(name)
    }
}

#[allow(clippy::too_many_arguments)]
fn shape_plain(
    font_system: &mut FontSystem,
    text: &str,
    font_size: f32,
    line_height: f32,
    max_w: f32,
    s: f32,
    attrs: Attrs<'_>,
    wrap: Wrap,
) -> Buffer {
    let mut buf = Buffer::new(
        font_system,
        Metrics::new((font_size * s).max(1.0), (line_height * s).max(1.0)),
    );
    buf.set_wrap(font_system, wrap);
    buf.set_size(font_system, Some((max_w * s).max(1.0)), None);
    buf.set_text(font_system, text, attrs, Shaping::Advanced);
    buf.shape_until_scroll(font_system, false);
    buf
}

fn alloc_pixmap(logical_w: u32, logical_h: u32, scale: f64) -> Pixmap {
    let pw = ((logical_w as f64) * scale).round().max(1.0) as u32;
    let ph = ((logical_h as f64) * scale).round().max(1.0) as u32;
    Pixmap::new(pw, ph).expect("pixmap allocation")
}

fn hex_cosmic(hex: &str, alpha: u8) -> CosmicColor {
    let [r, g, b, a] = parse_hex_rgba(hex, alpha);
    CosmicColor::rgba(r, g, b, a)
}

fn make_clip_mask(
    phys_w: u32,
    phys_h: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    s: f32,
) -> Option<Mask> {
    let rect = Rect::from_xywh(x * s, y * s, w * s, h * s)?;
    let mut mask = Mask::new(phys_w, phys_h)?;
    let path = PathBuilder::from_rect(rect);
    mask.fill_path(&path, FillRule::Winding, false, Transform::identity());
    Some(mask)
}

fn rounded_rect_path(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<Path> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let r = r.max(0.0).min(w * 0.5).min(h * 0.5);
    if r <= 0.05 {
        return Rect::from_xywh(x, y, w, h).map(PathBuilder::from_rect);
    }
    let k = r * 0.55228475;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

#[allow(clippy::too_many_arguments)]
fn fill_rounded_rect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    rgba: [u8; 4],
    s: f32,
    mask: Option<&Mask>,
) {
    if let Some(path) = rounded_rect_path(x * s, y * s, w * s, h * s, r * s) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), mask);
    }
}

#[allow(clippy::too_many_arguments)]
fn stroke_rounded_rect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    stroke_w: f32,
    rgba: [u8; 4],
    s: f32,
    mask: Option<&Mask>,
) {
    if let Some(path) = rounded_rect_path(x * s, y * s, w * s, h * s, r * s) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
        paint.anti_alias = true;
        let stroke = Stroke {
            width: (stroke_w * s).max(1.0),
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
    }
}

fn fill_rect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    rgba: [u8; 4],
    s: f32,
    mask: Option<&Mask>,
) {
    if let Some(rect) = Rect::from_xywh(x * s, y * s, w * s, h * s) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
        paint.anti_alias = false;
        pixmap.fill_rect(rect, &paint, Transform::identity(), mask);
    }
}

fn fill_circle(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    r: f32,
    rgba: [u8; 4],
    s: f32,
    mask: Option<&Mask>,
) {
    if let Some(path) = PathBuilder::from_circle(cx * s, cy * s, r * s) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), mask);
    }
}

fn measure_buffer(buf: &Buffer, s: f32) -> (f32, f32) {
    let mut max_w = 0.0_f32;
    let mut max_h = 0.0_f32;
    for run in buf.layout_runs() {
        max_w = max_w.max(run.line_w);
        max_h = max_h.max(run.line_top + run.line_height);
    }
    (max_w / s, max_h / s)
}

#[allow(clippy::too_many_arguments)]
fn draw_buffer(
    font_system: &mut FontSystem,
    swash_cache: &mut SwashCache,
    buf: &Buffer,
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    s: f32,
    default_color: CosmicColor,
    clip: Option<PhysRect>,
) {
    let ox = (x * s).round() as i32;
    let oy = (y * s).round() as i32;
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let clip = match clip {
        Some(c) => PhysRect {
            left: c.left.max(0),
            top: c.top.max(0),
            right: c.right.min(pw),
            bottom: c.bottom.min(ph),
        },
        None => PhysRect {
            left: 0,
            top: 0,
            right: pw,
            bottom: ph,
        },
    };
    if clip.left >= clip.right || clip.top >= clip.bottom {
        return;
    }

    let data = pixmap.data_mut();
    let stride = pw as usize * 4;

    for run in buf.layout_runs() {
        let run_top = oy + run.line_top as i32;
        let run_bot = oy + (run.line_top + run.line_height).ceil() as i32;
        if run_bot < clip.top || run_top > clip.bottom {
            continue;
        }
        let line_y_px = oy + run.line_y as i32;

        for glyph in run.glyphs.iter() {
            let phys = glyph.physical((0.0, 0.0), 1.0);
            let glyph_color = glyph.color_opt.unwrap_or(default_color);
            if glyph_color.a() == 0 {
                continue;
            }
            let Some(image) = swash_cache.get_image(font_system, phys.cache_key) else {
                continue;
            };
            let img_w = image.placement.width as i32;
            let img_h = image.placement.height as i32;
            if img_w <= 0 || img_h <= 0 {
                continue;
            }
            let gx0 = ox + phys.x + image.placement.left;
            let gy0 = line_y_px + phys.y - image.placement.top;

            let sx_start = (clip.left - gx0).max(0);
            let sy_start = (clip.top - gy0).max(0);
            let sx_end = (clip.right - gx0).min(img_w);
            let sy_end = (clip.bottom - gy0).min(img_h);
            if sx_start >= sx_end || sy_start >= sy_end {
                continue;
            }

            let base_r = glyph_color.r();
            let base_g = glyph_color.g();
            let base_b = glyph_color.b();
            let base_a = glyph_color.a();

            match image.content {
                cosmic_text::SwashContent::Mask => {
                    for sy in sy_start..sy_end {
                        let dy = (gy0 + sy) as usize;
                        let row_off = dy * stride;
                        let src_row = (sy * img_w) as usize;
                        for sx in sx_start..sx_end {
                            let cov = image.data[src_row + sx as usize];
                            if cov == 0 {
                                continue;
                            }
                            let sa = ((cov as u32 * base_a as u32 + 127) / 255) as u8;
                            if sa == 0 {
                                continue;
                            }
                            let dx = (gx0 + sx) as usize;
                            let idx = row_off + dx * 4;
                            blend_pixel_premul(&mut data[idx..idx + 4], base_r, base_g, base_b, sa);
                        }
                    }
                }
                cosmic_text::SwashContent::Color => {
                    for sy in sy_start..sy_end {
                        let dy = (gy0 + sy) as usize;
                        let row_off = dy * stride;
                        let src_row = (sy * img_w * 4) as usize;
                        for sx in sx_start..sx_end {
                            let s_idx = src_row + (sx as usize) * 4;
                            let a = image.data[s_idx + 3];
                            if a == 0 {
                                continue;
                            }
                            let sa = ((a as u32 * base_a as u32 + 127) / 255) as u8;
                            if sa == 0 {
                                continue;
                            }
                            let dx = (gx0 + sx) as usize;
                            let idx = row_off + dx * 4;
                            blend_pixel_premul(
                                &mut data[idx..idx + 4],
                                image.data[s_idx],
                                image.data[s_idx + 1],
                                image.data[s_idx + 2],
                                sa,
                            );
                        }
                    }
                }
                cosmic_text::SwashContent::SubpixelMask => {}
            }
        }
    }
}

#[inline]
fn blend_pixel_premul(dst: &mut [u8], sr: u8, sg: u8, sb: u8, sa: u8) {
    let sa32 = sa as u32;
    let pr = (sr as u32 * sa32 + 127) / 255;
    let pg = (sg as u32 * sa32 + 127) / 255;
    let pb = (sb as u32 * sa32 + 127) / 255;
    let inv = 255 - sa32;
    dst[0] = (pr + (dst[0] as u32 * inv + 127) / 255).min(255) as u8;
    dst[1] = (pg + (dst[1] as u32 * inv + 127) / 255).min(255) as u8;
    dst[2] = (pb + (dst[2] as u32 * inv + 127) / 255).min(255) as u8;
    dst[3] = (sa32 + (dst[3] as u32 * inv + 127) / 255).min(255) as u8;
}

fn byte_offset_to_line_col(text: &str, pos: usize) -> (usize, usize) {
    let clamped = pos.min(text.len());
    let mut line_idx = 0;
    for (range, ending) in LineIter::new(text) {
        let end_with_ending = range.end + ending.as_str().len();
        if clamped <= range.end {
            return (line_idx, clamped.saturating_sub(range.start));
        }
        if clamped < end_with_ending {
            return (line_idx, range.end.saturating_sub(range.start));
        }
        line_idx += 1;
    }
    (line_idx, 0)
}

fn compute_cursor_pos(
    buf: &Buffer,
    text: &str,
    cursor_byte: usize,
    line_height: f32,
    s: f32,
) -> (f32, f32, f32) {
    let (target_line, target_col) = byte_offset_to_line_col(text, cursor_byte);
    let mut last_bottom = 0.0_f32;
    let mut fallback_in_line: Option<(f32, f32, f32)> = None;

    for run in buf.layout_runs() {
        let run_top = run.line_top / s;
        let run_h = run.line_height / s;
        last_bottom = last_bottom.max(run_top + run_h);

        if run.line_i != target_line {
            continue;
        }
        if run.glyphs.is_empty() {
            return (0.0, run_top, run_h);
        }

        for glyph in run.glyphs.iter() {
            if target_col == glyph.start {
                let x = if run.rtl { glyph.x + glyph.w } else { glyph.x };
                return (x / s, run_top, run_h);
            }
            if target_col > glyph.start && target_col < glyph.end {
                let frac =
                    (target_col - glyph.start) as f32 / (glyph.end - glyph.start).max(1) as f32;
                let x = if run.rtl {
                    glyph.x + glyph.w * (1.0 - frac)
                } else {
                    glyph.x + glyph.w * frac
                };
                return (x / s, run_top, run_h);
            }
        }

        if let Some(last_g) = run.glyphs.last() {
            let x = if run.rtl { 0.0 } else { (last_g.x + last_g.w) / s };
            fallback_in_line = Some((x, run_top, run_h));
        }
    }

    if let Some(pos) = fallback_in_line {
        return pos;
    }

    (0.0, last_bottom, line_height)
}

fn collect_context_chips(ctx: &DesktopContext) -> Vec<(String, bool)> {
    let mut chips = Vec::new();
    if ctx.window_app_id.is_some() || ctx.window_title.is_some() {
        let name = ctx
            .window_app_id
            .as_deref()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| ctx.window_title.as_deref().filter(|v| !v.trim().is_empty()))
            .unwrap_or("Active");
        chips.push((
            format!("Window · {}", truncate_chars(name.trim(), 14)),
            ctx.attach_window,
        ));
    }
    if let Some(sel) = &ctx.primary_selection {
        chips.push((
            format!("Selection · {} chars", sel.chars().count()),
            ctx.attach_selection,
        ));
    }
    if ctx.clipboard.is_some() {
        chips.push(("Clipboard".to_string(), ctx.attach_clipboard));
    }
    chips
}

fn format_attached_summary(ctx: &DesktopContext) -> Option<String> {
    if !ctx.has_any_attached() {
        return None;
    }
    let mut parts = Vec::new();
    if ctx.attach_window {
        if let Some(name) = ctx
            .window_app_id
            .as_deref()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| ctx.window_title.as_deref().filter(|v| !v.trim().is_empty()))
        {
            parts.push(truncate_chars(name.trim(), 16));
        }
    }
    if ctx.attach_selection {
        if let Some(sel) = &ctx.primary_selection {
            parts.push(format!("{} chars selected", sel.chars().count()));
        }
    }
    if ctx.attach_clipboard && ctx.clipboard.is_some() {
        parts.push("Clipboard".to_string());
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("📎 {}", parts.join(" · ")))
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else if max_chars <= 1 {
        "…".to_string()
    } else {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn count_non_transparent(pixmap: &Pixmap) -> usize {
        pixmap
            .data()
            .chunks_exact(4)
            .filter(|px| px[3] > 0)
            .count()
    }

    fn base_model<'a>(
        phase: &'a OverlayPhase,
        messages: &'a [ChatMessage],
        context: &'a DesktopContext,
        editor: &'a TextEditor,
        now: Instant,
    ) -> RenderModel<'a> {
        RenderModel {
            phase,
            messages,
            context,
            editor,
            waveform: [0.1, 0.2, 0.4, 0.7, 0.9, 0.5, 0.3, 0.8, 0.6, 0.4, 0.2, 0.5, 0.7, 0.3, 0.2, 0.1],
            now,
            show_thinking: false,
            toast: None,
            provider_label: "local",
            model_label: "auto",
            scroll_y: f32::MAX,
        }
    }

    #[test]
    fn renders_recording_pills_for_query_and_dictate_at_fractional_scale() {
        let ui = UiConfig::default();
        let mut renderer = Renderer::new(ui.clone(), ThemePalette::default());
        let now = Instant::now();
        let ctx = DesktopContext {
            window_app_id: Some("ghostty".to_string()),
            ..DesktopContext::default()
        };
        let editor = TextEditor::new();

        for mode in [TriggerMode::Query, TriggerMode::Dictate] {
            let phase = OverlayPhase::RecordingPill {
                mode,
                started_at: now - Duration::from_secs(12),
                hands_free: mode == TriggerMode::Dictate,
                follow_up: false,
            };
            let model = base_model(&phase, &[], &ctx, &editor, now);
            let frame = renderer.render(&model, 1.6);

            assert_eq!(frame.logical_w, ui.pill_width);
            assert_eq!(frame.logical_h, ui.pill_height);
            assert_eq!(
                frame.pixmap.width(),
                (ui.pill_width as f64 * 1.6).round() as u32
            );
            assert_eq!(
                frame.pixmap.height(),
                (ui.pill_height as f64 * 1.6).round() as u32
            );
            assert!(count_non_transparent(&frame.pixmap) > 0);
        }
    }

    #[test]
    fn renders_prompt_bar_with_text_selection_and_context_chips() {
        let ui = UiConfig::default();
        let mut renderer = Renderer::new(ui.clone(), ThemePalette::default());
        let now = Instant::now();

        let mut editor = TextEditor::with_text("Explain D3cold on RX 6800S\nand check power");
        editor.move_word_left(true);

        let ctx = DesktopContext {
            window_app_id: Some("foot".to_string()),
            primary_selection: Some("PCIe RTD3".to_string()),
            clipboard: Some("cat /sys/bus/pci/...".to_string()),
            attach_window: true,
            attach_selection: true,
            attach_clipboard: false,
            ..DesktopContext::default()
        };
        let phase = OverlayPhase::PromptBar;
        let model = base_model(&phase, &[], &ctx, &editor, now);
        let frame = renderer.render(&model, 1.6);

        assert_eq!(frame.logical_w, ui.width);
        assert!(frame.logical_h >= ui.prompt_height && frame.logical_h <= 220);
        assert_eq!(frame.pixmap.width(), (frame.logical_w as f64 * 1.6).round() as u32);
        assert_eq!(
            frame.pixmap.height(),
            (frame.logical_h as f64 * 1.6).round() as u32
        );
        assert!(count_non_transparent(&frame.pixmap) > 0);
    }

    #[test]
    fn renders_response_card_with_markdown_and_reasoning() {
        let ui = UiConfig::default();
        let mut renderer = Renderer::new(ui.clone(), ThemePalette::default());
        let now = Instant::now();
        let editor = TextEditor::new();
        let ctx = DesktopContext {
            window_app_id: Some("zed".to_string()),
            attach_window: true,
            ..DesktopContext::default()
        };

        let mut assistant = ChatMessage::new_assistant();
        assistant.reasoning = "Checking sysfs runtime_status node.".to_string();
        assistant.thinking_duration = Some(Duration::from_millis(1800));
        assistant.display_text = concat!(
            "# GPU Power State\n\n",
            "Use **D3cold** with `cardwire status`:\n\n",
            "- First item\n",
            "- Second item\n\n",
            "```bash\n",
            "cat /sys/class/drm/card1/device/power_state\n",
            "```\n"
        )
        .to_string();

        let messages = vec![
            ChatMessage::new_user("Check GPU state".to_string(), "Check GPU state".to_string()),
            assistant,
        ];

        let phase = OverlayPhase::ResponseCard;
        let mut model = base_model(&phase, &messages, &ctx, &editor, now);
        model.show_thinking = true;
        let frame = renderer.render(&model, 1.6);

        assert_eq!(frame.logical_w, ui.width);
        assert!(frame.logical_h >= 200 && frame.logical_h <= ui.max_height);
        assert_eq!(frame.pixmap.width(), (frame.logical_w as f64 * 1.6).round() as u32);
        assert_eq!(
            frame.pixmap.height(),
            (frame.logical_h as f64 * 1.6).round() as u32
        );
        assert!(count_non_transparent(&frame.pixmap) > 0);
    }

    #[test]
    fn response_card_clamps_scroll_when_content_overflows() {
        let ui = UiConfig::default();
        let mut renderer = Renderer::new(ui.clone(), ThemePalette::default());
        let now = Instant::now();
        let editor = TextEditor::new();
        let ctx = DesktopContext::default();

        let mut long_md = String::from("# Long Guide\n\n");
        for i in 1..=45 {
            long_md.push_str(&format!("{i}. Step {i}: inspect `/sys/class/drm/card1`.\n"));
        }
        let mut assistant = ChatMessage::new_assistant();
        assistant.display_text = long_md;

        let messages = vec![
            ChatMessage::new_user("Explain all steps".to_string(), "Explain all steps".to_string()),
            assistant,
        ];
        let phase = OverlayPhase::ResponseCard;
        let model = base_model(&phase, &messages, &ctx, &editor, now);
        let frame = renderer.render(&model, 1.6);

        assert_eq!(frame.logical_h, ui.max_height);
        assert!(frame.max_scroll_y > 0.0);
        assert!((frame.scroll_y - frame.max_scroll_y).abs() < 0.001);
    }

    #[test]
    fn rgba_to_wl_argb8888_swaps_red_and_blue() {
        let src = [0x12, 0x34, 0x56, 0x78, 0xAA, 0xBB, 0xCC, 0xDD];
        let mut dst = [0u8; 8];
        rgba_to_wl_argb8888(&src, &mut dst);
        assert_eq!(dst, [0x56, 0x34, 0x12, 0x78, 0xCC, 0xBB, 0xAA, 0xDD]);
    }
}
