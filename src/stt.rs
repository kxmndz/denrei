use crate::config::{model_file_path, models_dir, SttConfig};
use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use std::borrow::Cow;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

/// Minimum PCM buffer length (1.1s at 16 kHz) padded with trailing silence before calling
/// `whisper.cpp`, since `whisper_full_with_state` skips inputs shorter than 1.0s (100 mel frames).
const MIN_WHISPER_SAMPLES_16K: usize = 17_600;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub size_hint: &'static str,
    pub description: &'static str,
}

pub const SUPPORTED_MODELS: &[ModelInfo] = &[
    ModelInfo {
        name: "tiny.en",
        filename: "ggml-tiny.en.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin",
        size_hint: "~75 MB",
        description: "Fastest English-only model with minimal RAM usage",
    },
    ModelInfo {
        name: "base.en",
        filename: "ggml-base.en.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
        size_hint: "~142 MB",
        description: "Recommended default English-only model (fast CPU inference)",
    },
    ModelInfo {
        name: "base",
        filename: "ggml-base.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
        size_hint: "~142 MB",
        description: "Fast multilingual base model",
    },
    ModelInfo {
        name: "small.en",
        filename: "ggml-small.en.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin",
        size_hint: "~466 MB",
        description: "High-accuracy English-only model for technical terms and dictation",
    },
    ModelInfo {
        name: "small",
        filename: "ggml-small.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        size_hint: "~466 MB",
        description: "High-accuracy multilingual model",
    },
    ModelInfo {
        name: "large-v3-turbo-q5_0",
        filename: "ggml-large-v3-turbo-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        size_hint: "~574 MB",
        description: "Quantized Large-v3-Turbo multilingual model (highest accuracy)",
    },
];

pub fn resolve_model_info(name: &str) -> Option<&'static ModelInfo> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_prefix = trimmed.strip_prefix("ggml-").unwrap_or(trimmed);
    let normalized = without_prefix
        .strip_suffix(".bin")
        .unwrap_or(without_prefix);

    SUPPORTED_MODELS.iter().find(|info| {
        info.name.eq_ignore_ascii_case(normalized) || info.filename.eq_ignore_ascii_case(trimmed)
    })
}

pub fn list_models() -> Vec<(&'static ModelInfo, PathBuf, bool)> {
    SUPPORTED_MODELS
        .iter()
        .map(|info| {
            let path = model_file_path(info.name);
            let installed = path.is_file();
            (info, path, installed)
        })
        .collect()
}

pub async fn download_model(name: &str) -> Result<PathBuf> {
    let Some(info) = resolve_model_info(name) else {
        let supported = SUPPORTED_MODELS
            .iter()
            .map(|m| m.name)
            .collect::<Vec<_>>()
            .join(", ");
        bail!(
            "Unknown Whisper model '{}'. Supported models: {}",
            name.trim(),
            supported
        );
    };

    let dir = models_dir();
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed creating models directory {}", dir.display()))?;

    let final_path = model_file_path(info.name);
    let part_path = dir.join(format!("{}.part", info.filename));

    let client = reqwest::Client::builder()
        .user_agent(concat!("denrei/", env!("CARGO_PKG_VERSION")))
        .build()
        .context("failed initializing HTTP client for model download")?;

    eprintln!(
        "Downloading Whisper model '{}' ({}) from {} ...",
        info.name, info.size_hint, info.url
    );

    let stream_res: Result<()> = async {
        let response = client
            .get(info.url)
            .send()
            .await
            .with_context(|| format!("failed connecting to {}", info.url))?
            .error_for_status()
            .with_context(|| format!("HTTP error downloading {}", info.url))?;

        let total_bytes = response.content_length();
        let mut file = tokio::fs::File::create(&part_path)
            .await
            .with_context(|| format!("failed creating temporary file {}", part_path.display()))?;

        let mut stream = response.bytes_stream();
        let mut downloaded: u64 = 0;
        let mut last_report = Instant::now();

        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res.context("error reading model download stream")?;
            file.write_all(&chunk)
                .await
                .with_context(|| format!("failed writing to {}", part_path.display()))?;
            downloaded += chunk.len() as u64;

            if last_report.elapsed() >= Duration::from_millis(120) {
                print_download_progress(info.filename, downloaded, total_bytes);
                last_report = Instant::now();
            }
        }

        file.flush()
            .await
            .with_context(|| format!("failed flushing {}", part_path.display()))?;
        file.sync_all()
            .await
            .with_context(|| format!("failed syncing {}", part_path.display()))?;

        print_download_progress(info.filename, downloaded, total_bytes);
        eprintln!();
        Ok(())
    }
    .await;

    if let Err(err) = stream_res {
        let _ = tokio::fs::remove_file(&part_path).await;
        return Err(err);
    }

    tokio::fs::rename(&part_path, &final_path)
        .await
        .with_context(|| {
            format!(
                "failed atomically renaming {} to {}",
                part_path.display(),
                final_path.display()
            )
        })?;

    eprintln!(
        "Installed Whisper model '{}' at {}",
        info.name,
        final_path.display()
    );
    Ok(final_path)
}

fn print_download_progress(filename: &str, downloaded: u64, total_bytes: Option<u64>) {
    let dl_mb = (downloaded as f64) / (1024.0 * 1024.0);
    if let Some(total) = total_bytes.filter(|&t| t > 0) {
        let total_mb = (total as f64) / (1024.0 * 1024.0);
        let pct = ((downloaded as f64) * 100.0 / (total as f64)).clamp(0.0, 100.0);
        eprint!("\r  {filename}: {dl_mb:.1} / {total_mb:.1} MB ({pct:.0}%)   ");
    } else {
        eprint!("\r  {filename}: {dl_mb:.1} MB   ");
    }
    let _ = std::io::stderr().flush();
}

fn is_non_speech_annotation(inner: &str) -> bool {
    let had_music_glyph = inner
        .chars()
        .any(|c| matches!(c, '♪' | '♫' | '♬' | '♩'));

    let cleaned: String = inner
        .chars()
        .map(|c| match c {
            '_' | '-' | '♪' | '♫' | '♬' | '♩' | '.' | '!' => ' ',
            other => other.to_ascii_lowercase(),
        })
        .collect();
    let norm = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");

    if norm.is_empty() {
        return had_music_glyph;
    }

    const EXACT_ANNOTATIONS: &[&str] = &[
        "blank audio",
        "no audio",
        "no speech",
        "empty audio",
        "inaudible",
        "unintelligible",
        "indistinct",
        "indistinct chatter",
        "muffled",
        "silence",
        "pause",
        "long pause",
        "music",
        "music playing",
        "music plays",
        "upbeat music",
        "soft music",
        "gentle music",
        "dramatic music",
        "background music",
        "intro music",
        "outro music",
        "piano music",
        "guitar music",
        "singing",
        "noise",
        "background noise",
        "white noise",
        "static",
        "wind",
        "wind blowing",
        "hum",
        "humming",
        "buzz",
        "buzzing",
        "beep",
        "beeping",
        "sound",
        "audio",
        "cough",
        "coughs",
        "coughing",
        "clears throat",
        "throat clearing",
        "sneeze",
        "sneezes",
        "sneezing",
        "sniff",
        "sniffs",
        "sniffing",
        "yawn",
        "yawns",
        "yawning",
        "sigh",
        "sighs",
        "sighing",
        "gasp",
        "gasps",
        "gasping",
        "groan",
        "groans",
        "breath",
        "breathing",
        "heavy breathing",
        "inhales",
        "exhales",
        "laugh",
        "laughs",
        "laughing",
        "laughter",
        "chuckle",
        "chuckles",
        "chuckling",
        "giggle",
        "giggles",
        "applause",
        "clapping",
        "cheering",
        "cheers",
        "crowd cheering",
        "click",
        "clicks",
        "clicking",
        "keyboard clicking",
        "mouse click",
        "typing",
        "bell",
        "ding",
        "knocking",
        "footsteps",
        "speaking foreign language",
        "foreign language",
    ];

    EXACT_ANNOTATIONS.contains(&norm.as_str())
}

/// Removes Whisper non-speech artifacts (e.g. `[BLANK_AUDIO]`, `(blank audio)`, `[inaudible]`,
/// `[music]`, `(silence)`), collapses redundant whitespace, and trims.
pub fn clean_transcript(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }

    let mut stripped = String::with_capacity(raw.len());
    let mut idx = 0;
    let bytes = raw.as_bytes();

    while idx < raw.len() {
        let rest = &raw[idx..];

        // Strip leaked special tokens such as `<|endoftext|>` or `<|nospeech|>`
        if rest.starts_with("<|") {
            if let Some(end_rel) = rest[2..].find("|>") {
                let token_inner = &rest[2..2 + end_rel];
                if token_inner.len() <= 40 && !token_inner.contains('\n') {
                    stripped.push(' ');
                    idx += 2 + end_rel + 2;
                    continue;
                }
            }
        }

        let ch = rest.chars().next().expect("idx < raw.len()");
        let ch_len = ch.len_utf8();

        if matches!(ch, '♪' | '♫' | '♬' | '♩') {
            stripped.push(' ');
            idx += ch_len;
            continue;
        }

        if matches!(ch, '[' | '(' | '*') {
            let closer = match ch {
                '[' => ']',
                '(' => ')',
                '*' => '*',
                _ => unreachable!(),
            };
            // Don't treat function calls like `foo(silence)` as standalone annotations
            let attached_to_ident = ch == '('
                && idx > 0
                && (bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');

            if !attached_to_ident {
                let after_open = &rest[ch_len..];
                if let Some(close_rel) = after_open.find(closer) {
                    let candidate = &after_open[..close_rel];
                    if candidate.len() <= 64
                        && !candidate.contains('\n')
                        && is_non_speech_annotation(candidate)
                    {
                        stripped.push(' ');
                        idx += ch_len + close_rel + closer.len_utf8();
                        continue;
                    }
                }
            }
        }

        stripped.push(ch);
        idx += ch_len;
    }

    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn resolve_existing_model_path(model_spec: &str) -> Result<PathBuf> {
    let trimmed = model_spec.trim();
    let explicit_path = Path::new(trimmed);
    if (trimmed.ends_with(".bin") || explicit_path.is_absolute() || trimmed.contains('/'))
        && explicit_path.is_file()
    {
        return Ok(explicit_path.to_path_buf());
    }

    let path = if explicit_path.is_absolute() || trimmed.contains('/') {
        explicit_path.to_path_buf()
    } else {
        model_file_path(trimmed)
    };

    if path.is_file() {
        return Ok(path);
    }

    Err(anyhow!(
        "Whisper model '{}' not found at {}. Run: denrei model download {}",
        model_spec,
        path.display(),
        model_spec
    ))
}

type SttCallback = Box<dyn FnOnce(Result<String>) + Send + 'static>;

struct TranscribeRequest {
    samples_16k: Vec<f32>,
    cfg: SttConfig,
    callback: SttCallback,
}

#[derive(Clone)]
pub struct SttWorker {
    tx: Arc<Mutex<mpsc::Sender<TranscribeRequest>>>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync + Clone>() {}
    assert_send_sync::<SttWorker>();
};

impl SttWorker {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<TranscribeRequest>();
        thread::Builder::new()
            .name("denrei-stt-worker".to_string())
            .spawn(move || run_stt_worker_loop(rx))
            .expect("failed spawning denrei-stt-worker OS thread");

        Self {
            tx: Arc::new(Mutex::new(tx)),
        }
    }

    pub fn transcribe_async(
        &self,
        samples_16k: Vec<f32>,
        cfg: SttConfig,
        callback: Box<dyn FnOnce(Result<String>) + Send + 'static>,
    ) {
        if samples_16k.is_empty() {
            callback(Ok(String::new()));
            return;
        }

        let req = TranscribeRequest {
            samples_16k,
            cfg,
            callback,
        };

        let send_res = {
            let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
            guard.send(req)
        };

        if let Err(send_err) = send_res {
            let failed_req = send_err.0;
            (failed_req.callback)(Err(anyhow!("STT background worker thread is not running")));
        }
    }
}

fn run_stt_worker_loop(rx: mpsc::Receiver<TranscribeRequest>) {
    let mut cached: Option<(PathBuf, WhisperContext)> = None;
    let mut idle_timeout: Option<Duration> = None;

    loop {
        let next_req = match (&cached, idle_timeout) {
            (Some(_), Some(timeout)) => match rx.recv_timeout(timeout) {
                Ok(req) => req,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some((unloaded_path, _ctx)) = cached.take() {
                        tracing::info!(
                            "Unloaded idle Whisper model {} to reclaim RAM",
                            unloaded_path.display()
                        );
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            },
            _ => match rx.recv() {
                Ok(req) => req,
                Err(_) => break,
            },
        };

        idle_timeout = if next_req.cfg.unload_after_secs > 0 {
            Some(Duration::from_secs(next_req.cfg.unload_after_secs))
        } else {
            None
        };

        let result = transcribe_with_cache(&mut cached, &next_req.samples_16k, &next_req.cfg);
        (next_req.callback)(result);
    }
}

fn transcribe_with_cache(
    cached: &mut Option<(PathBuf, WhisperContext)>,
    samples_16k: &[f32],
    cfg: &SttConfig,
) -> Result<String> {
    if samples_16k.is_empty() {
        return Ok(String::new());
    }

    let model_path = resolve_existing_model_path(&cfg.model)?;

    let needs_reload = match cached.as_ref() {
        Some((loaded_path, _)) => loaded_path != &model_path,
        None => true,
    };

    if needs_reload {
        // Drop any previously cached model before allocating the new context.
        *cached = None;
        let path_str = model_path.to_str().ok_or_else(|| {
            anyhow!(
                "Whisper model path contains invalid UTF-8: {}",
                model_path.display()
            )
        })?;
        let mut ctx_params = WhisperContextParameters::default();
        ctx_params.use_gpu(false);
        tracing::info!("Loading Whisper CPU model from {}", model_path.display());
        let ctx = WhisperContext::new_with_params(path_str, ctx_params)
            .with_context(|| format!("failed loading Whisper model at {}", model_path.display()))?;
        *cached = Some((model_path, ctx));
    }

    let (_, ctx) = cached.as_ref().expect("WhisperContext loaded above");
    let mut state = ctx
        .create_state()
        .context("failed creating Whisper inference state")?;

    let sanitized_lang = cfg.language.trim().replace('\0', "");
    let sanitized_prompt = cfg.initial_prompt.replace('\0', "");

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_n_threads(cfg.threads.max(1) as i32);

    if !ctx.is_multilingual() {
        params.set_language(Some("en"));
    } else if sanitized_lang.is_empty() || sanitized_lang.eq_ignore_ascii_case("auto") {
        params.set_language(None);
    } else {
        params.set_language(Some(sanitized_lang.as_str()));
    }

    if !sanitized_prompt.is_empty() {
        params.set_initial_prompt(&sanitized_prompt);
    }

    params.set_no_context(true);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);

    let audio_buf: Cow<'_, [f32]> = if samples_16k.len() < MIN_WHISPER_SAMPLES_16K {
        let mut padded = Vec::with_capacity(MIN_WHISPER_SAMPLES_16K);
        padded.extend_from_slice(samples_16k);
        padded.resize(MIN_WHISPER_SAMPLES_16K, 0.0);
        Cow::Owned(padded)
    } else {
        Cow::Borrowed(samples_16k)
    };

    state
        .full(params, &audio_buf)
        .context("Whisper CPU transcription failed")?;

    let num_segments = state
        .full_n_segments()
        .context("failed reading Whisper segment count")?;

    let mut raw_transcript = String::new();
    for seg_idx in 0..num_segments {
        let seg_text = state
            .full_get_segment_text_lossy(seg_idx)
            .with_context(|| format!("failed reading Whisper segment {seg_idx}"))?;
        if !raw_transcript.is_empty() {
            raw_transcript.push(' ');
        }
        raw_transcript.push_str(&seg_text);
    }

    Ok(clean_transcript(&raw_transcript))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc as std_mpsc;

    #[test]
    fn resolves_model_info_for_all_supported_models() {
        assert_eq!(SUPPORTED_MODELS.len(), 6);

        for expected_name in [
            "tiny.en",
            "base.en",
            "base",
            "small.en",
            "small",
            "large-v3-turbo-q5_0",
        ] {
            let info = resolve_model_info(expected_name)
                .unwrap_or_else(|| panic!("failed resolving {expected_name}"));
            assert_eq!(info.name, expected_name);
            assert_eq!(info.filename, format!("ggml-{expected_name}.bin"));
            assert_eq!(
                info.url,
                format!(
                    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}",
                    info.filename
                )
            );
        }

        // Also resolves full filename, whitespace, and case-insensitively
        assert_eq!(
            resolve_model_info("ggml-base.en.bin").map(|m| m.name),
            Some("base.en")
        );
        assert_eq!(
            resolve_model_info("  SMALL.EN ").map(|m| m.name),
            Some("small.en")
        );
        assert!(resolve_model_info("nonexistent-model").is_none());
        assert!(resolve_model_info("   ").is_none());

        let listed = list_models();
        assert_eq!(listed.len(), SUPPORTED_MODELS.len());
        assert_eq!(listed[1].0.name, "base.en");
        assert_eq!(listed[1].1, model_file_path("base.en"));
    }

    #[test]
    fn clean_transcript_strips_whisper_artifacts_and_collapses_spaces() {
        assert_eq!(clean_transcript("[BLANK_AUDIO]"), "");
        assert_eq!(
            clean_transcript("  [BLANK_AUDIO]   (blank audio)  (silence) [music] "),
            ""
        );
        assert_eq!(
            clean_transcript("  Hello   [inaudible]   world!  (blank audio) "),
            "Hello world!"
        );
        assert_eq!(
            clean_transcript("♪ [Music] Check D3cold power state on PCIe (silence) ♪"),
            "Check D3cold power state on PCIe"
        );
        assert_eq!(
            clean_transcript("What is (x + 1) * (y + 2)?"),
            "What is (x + 1) * (y + 2)?"
        );
    }

    #[test]
    fn stt_worker_handles_empty_audio_and_reports_actionable_missing_model_error() {
        let worker = SttWorker::spawn();

        // 1) Empty samples immediately short-circuit to Ok("") without loading any model
        let (tx_empty, rx_empty) = std_mpsc::channel();
        let mut cfg = SttConfig::default();
        cfg.model = "definitely-missing-model-xyz".to_string();
        worker.transcribe_async(
            Vec::new(),
            cfg.clone(),
            Box::new(move |res| {
                let _ = tx_empty.send(res);
            }),
        );
        let empty_res = rx_empty
            .recv_timeout(Duration::from_secs(2))
            .expect("empty callback timed out")
            .expect("empty audio should succeed");
        assert_eq!(empty_res, "");

        // 2) Non-empty samples with missing model produce exact actionable download hint
        let (tx_err, rx_err) = std_mpsc::channel();
        worker.transcribe_async(
            vec![0.05_f32; 3_200],
            cfg.clone(),
            Box::new(move |res| {
                let _ = tx_err.send(res);
            }),
        );
        let err = rx_err
            .recv_timeout(Duration::from_secs(2))
            .expect("missing-model callback timed out")
            .expect_err("missing model should return error");
        let expected_path = model_file_path(&cfg.model);
        let expected_msg = format!(
            "Whisper model '{}' not found at {}. Run: denrei model download {}",
            cfg.model,
            expected_path.display(),
            cfg.model
        );
        assert_eq!(err.to_string(), expected_msg);
    }
}
