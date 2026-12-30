use anyhow::{anyhow, bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    FromSample, Sample, SampleFormat, SampleRate, SizedSample, StreamConfig, SupportedStreamConfig,
};
use std::borrow::Cow;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

const VAD_FRAME_SAMPLES: usize = 320; // 20ms at 16kHz
const VAD_PAD_SAMPLES: usize = 1_920; // 120ms at 16kHz
const VAD_MIN_SPEECH_FRAMES: usize = 6; // ~120ms active speech minimum

#[derive(Debug, Clone, Default)]
pub struct WaveformMeter(Arc<Mutex<[f32; 16]>>);

impl WaveformMeter {
    pub fn new() -> Self {
        Self(Arc::new(Mutex::new([0.0; 16])))
    }

    pub fn snapshot(&self) -> [f32; 16] {
        let guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *guard
    }

    pub fn reset(&self) {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *guard = [0.0; 16];
    }

    pub fn push_level(&self, level: f32) {
        let clamped = if level.is_finite() {
            level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        guard.copy_within(1..16, 0);
        guard[15] = clamped;
    }
}

/// Maps raw mono frame RMS and peak amplitude into a perceptual `0.0..=1.0` meter bar height.
fn perceptual_meter_level(rms: f32, peak: f32) -> f32 {
    if rms < 0.001 && peak < 0.002 {
        return 0.0;
    }
    let blended = (rms * 0.75 + peak * 0.25).max(1e-6);
    let db = 20.0 * blended.log10();
    // Map [-50 dBFS .. -6 dBFS] -> [0.0 .. 1.0]
    ((db + 50.0) / 44.0).clamp(0.0, 1.0)
}

struct CaptureShared {
    samples: Vec<f32>,
    max_samples: usize,
    channels: usize,
    meter: WaveformMeter,
    meter_window_frames: usize,
    meter_sq_sum: f32,
    meter_peak: f32,
    meter_frames: usize,
}

struct CaptureOutput {
    samples: Vec<f32>,
    channels: usize,
    sample_rate: u32,
}

pub struct AudioRecorder {
    meter: WaveformMeter,
    stop_flag: Arc<AtomicBool>,
    discard_flag: Arc<AtomicBool>,
    stop_tx: Option<mpsc::Sender<()>>,
    join_handle: Option<JoinHandle<CaptureOutput>>,
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<AudioRecorder>();
};

impl AudioRecorder {
    pub fn start(meter: WaveformMeter, max_record_secs: u64) -> Result<Self> {
        meter.reset();

        let stop_flag = Arc::new(AtomicBool::new(false));
        let discard_flag = Arc::new(AtomicBool::new(false));
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<()>>(1);

        let thread_meter = meter.clone();
        let thread_stop = Arc::clone(&stop_flag);
        let thread_discard = Arc::clone(&discard_flag);
        let capped_secs = max_record_secs.max(1);

        let handle = thread::Builder::new()
            .name("denrei-audio-capture".to_string())
            .spawn(move || {
                run_capture_thread(
                    thread_meter,
                    capped_secs,
                    thread_stop,
                    thread_discard,
                    stop_rx,
                    init_tx,
                )
            })
            .context("failed spawning audio capture thread")?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                meter,
                stop_flag,
                discard_flag,
                stop_tx: Some(stop_tx),
                join_handle: Some(handle),
            }),
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(anyhow!(
                    "audio capture thread terminated unexpectedly during initialization"
                ))
            }
        }
    }

    pub fn stop_and_collect(mut self, vad_rms_threshold: f32) -> Vec<f32> {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        self.meter.reset();

        let Some(handle) = self.join_handle.take() else {
            return Vec::new();
        };
        let Ok(captured) = handle.join() else {
            tracing::warn!("Audio capture thread panicked before returning samples");
            return Vec::new();
        };
        if captured.samples.is_empty() {
            tracing::warn!("Audio capture stopped with 0 raw samples");
            return Vec::new();
        }

        let resampled =
            resample_to_16k_mono(&captured.samples, captured.channels, captured.sample_rate);
        let trimmed = trim_silence_vad(&resampled, vad_rms_threshold);
        if trimmed.is_empty() && !resampled.is_empty() {
            let max_rms = resampled
                .chunks(VAD_FRAME_SAMPLES)
                .map(|frame| {
                    let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
                    (sum_sq / (frame.len() as f32)).sqrt()
                })
                .fold(0.0_f32, f32::max);
            tracing::info!(
                "VAD trimmed all {} samples as silence (max_rms={:.5}, threshold={:.5})",
                resampled.len(),
                max_rms,
                vad_rms_threshold
            );
        }
        trimmed
    }

    pub fn discard(mut self) {
        self.discard_flag.store(true, Ordering::Relaxed);
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        self.meter.reset();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AudioRecorder {
    fn drop(&mut self) {
        self.discard_flag.store(true, Ordering::Relaxed);
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

fn is_supported_sample_format(fmt: SampleFormat) -> bool {
    matches!(
        fmt,
        SampleFormat::F32
            | SampleFormat::I16
            | SampleFormat::I32
            | SampleFormat::U16
            | SampleFormat::F64
            | SampleFormat::U32
            | SampleFormat::I8
            | SampleFormat::U8
            | SampleFormat::I64
            | SampleFormat::U64
    )
}

fn select_input_config(device: &cpal::Device) -> Result<SupportedStreamConfig> {
    if let Ok(default_cfg) = device.default_input_config() {
        if is_supported_sample_format(default_cfg.sample_format()) && default_cfg.channels() > 0 {
            return Ok(default_cfg);
        }
    }

    let ranges: Vec<_> = device
        .supported_input_configs()
        .context("failed querying supported audio input configurations")?
        .filter(|r| is_supported_sample_format(r.sample_format()) && r.channels() > 0)
        .collect();

    if ranges.is_empty() {
        bail!("no supported input stream configuration found on default audio input device");
    }

    let format_rank = |fmt: SampleFormat| -> u8 {
        match fmt {
            SampleFormat::F32 => 5,
            SampleFormat::I32 => 4,
            SampleFormat::I16 => 3,
            SampleFormat::U16 => 2,
            _ => 1,
        }
    };

    let best = ranges
        .into_iter()
        .max_by_key(|r| {
            let ch_rank = match r.channels() {
                1 => 3_u8,
                2 => 2_u8,
                _ => 1_u8,
            };
            let supports_standard = (r.min_sample_rate() <= SampleRate(TARGET_SAMPLE_RATE)
                && SampleRate(TARGET_SAMPLE_RATE) <= r.max_sample_rate())
                || (r.min_sample_rate() <= SampleRate(48_000)
                    && SampleRate(48_000) <= r.max_sample_rate());
            (
                format_rank(r.sample_format()),
                ch_rank,
                u8::from(supports_standard),
                r.max_sample_rate().0,
            )
        })
        .expect("non-empty configs");

    let chosen = best
        .try_with_sample_rate(SampleRate(TARGET_SAMPLE_RATE))
        .or_else(|| best.try_with_sample_rate(SampleRate(48_000)))
        .or_else(|| best.try_with_sample_rate(SampleRate(44_100)))
        .unwrap_or_else(|| best.with_max_sample_rate());

    Ok(chosen)
}

fn build_typed_input_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    shared: Arc<Mutex<CaptureShared>>,
    stop_flag: Arc<AtomicBool>,
    discard_flag: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device
        .build_input_stream(
            config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                if stop_flag.load(Ordering::Relaxed) || discard_flag.load(Ordering::Relaxed) {
                    return;
                }
                let Ok(mut guard) = shared.lock() else {
                    return;
                };
                let ch = guard.channels.max(1);
                for frame in data.chunks(ch) {
                    let mut mono_sum = 0.0_f32;
                    let can_store = guard.samples.len() + frame.len() <= guard.max_samples;
                    for &raw in frame {
                        let s = f32::from_sample(raw);
                        let clean = if s.is_finite() {
                            s.clamp(-1.0, 1.0)
                        } else {
                            0.0
                        };
                        mono_sum += clean;
                        if can_store {
                            guard.samples.push(clean);
                        }
                    }
                    let mono = mono_sum / frame.len() as f32;
                    guard.meter_sq_sum += mono * mono;
                    guard.meter_peak = guard.meter_peak.max(mono.abs());
                    guard.meter_frames += 1;

                    if guard.meter_frames >= guard.meter_window_frames {
                        let rms = (guard.meter_sq_sum / guard.meter_frames as f32).sqrt();
                        let level = perceptual_meter_level(rms, guard.meter_peak);
                        guard.meter.push_level(level);
                        guard.meter_sq_sum = 0.0;
                        guard.meter_peak = 0.0;
                        guard.meter_frames = 0;
                    }
                }
            },
            move |err| {
                tracing::warn!("Audio input stream error: {err}");
            },
            None,
        )
        .context("failed building audio input stream")?;

    Ok(stream)
}

fn run_capture_thread(
    meter: WaveformMeter,
    max_record_secs: u64,
    stop_flag: Arc<AtomicBool>,
    discard_flag: Arc<AtomicBool>,
    stop_rx: mpsc::Receiver<()>,
    init_tx: mpsc::SyncSender<Result<()>>,
) -> CaptureOutput {
    let empty_out = || CaptureOutput {
        samples: Vec::new(),
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
    };

    let host = cpal::default_host();
    let Some(device) = host.default_input_device() else {
        let _ = init_tx.send(Err(anyhow!("no default audio input device available")));
        return empty_out();
    };

    let supported_cfg = match select_input_config(&device) {
        Ok(cfg) => cfg,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return empty_out();
        }
    };

    let channels = (supported_cfg.channels() as usize).max(1);
    let sample_rate = supported_cfg.sample_rate().0;
    let sample_format = supported_cfg.sample_format();
    let stream_cfg: StreamConfig = supported_cfg.config();

    let max_samples = (max_record_secs as usize)
        .saturating_mul(sample_rate as usize)
        .saturating_mul(channels);
    // Reserve a modest 4s initial buffer so short tap-to-prompt presses stay lightweight.
    let initial_cap = max_samples.min((sample_rate as usize).saturating_mul(channels).saturating_mul(4));
    let meter_window_frames = ((sample_rate as usize) / 60).max(1);

    let shared = Arc::new(Mutex::new(CaptureShared {
        samples: Vec::with_capacity(initial_cap),
        max_samples,
        channels,
        meter,
        meter_window_frames,
        meter_sq_sum: 0.0,
        meter_peak: 0.0,
        meter_frames: 0,
    }));

    let stream_res = match sample_format {
        SampleFormat::F32 => build_typed_input_stream::<f32>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        SampleFormat::I16 => build_typed_input_stream::<i16>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        SampleFormat::I32 => build_typed_input_stream::<i32>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        SampleFormat::U16 => build_typed_input_stream::<u16>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        SampleFormat::F64 => build_typed_input_stream::<f64>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        SampleFormat::U32 => build_typed_input_stream::<u32>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        SampleFormat::I8 => build_typed_input_stream::<i8>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        SampleFormat::U8 => build_typed_input_stream::<u8>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        SampleFormat::I64 => build_typed_input_stream::<i64>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        SampleFormat::U64 => build_typed_input_stream::<u64>(
            &device,
            &stream_cfg,
            Arc::clone(&shared),
            Arc::clone(&stop_flag),
            Arc::clone(&discard_flag),
        ),
        other => Err(anyhow!("unsupported audio sample format: {other}")),
    };

    let stream = match stream_res {
        Ok(s) => s,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return empty_out();
        }
    };

    if let Err(err) = stream.play().context("failed starting audio input stream") {
        let _ = init_tx.send(Err(err));
        return empty_out();
    }

    if init_tx.send(Ok(())).is_err() {
        drop(stream);
        return empty_out();
    }

    let _ = stop_rx.recv();
    stop_flag.store(true, Ordering::Relaxed);
    drop(stream);

    if discard_flag.load(Ordering::Relaxed) {
        return empty_out();
    }

    let samples = match shared.lock() {
        Ok(mut guard) => std::mem::take(&mut guard.samples),
        Err(poisoned) => std::mem::take(&mut poisoned.into_inner().samples),
    };

    CaptureOutput {
        samples,
        channels,
        sample_rate,
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn blackman_sinc_tap(delta: f64, cutoff_norm: f64, radius: f64) -> f64 {
    let abs_d = delta.abs();
    if abs_d >= radius {
        return 0.0;
    }
    let sinc = if abs_d < 1e-9 {
        2.0 * cutoff_norm
    } else {
        (2.0 * PI * cutoff_norm * delta).sin() / (PI * delta)
    };
    let pos = (delta + radius) / (2.0 * radius);
    let window = 0.42 - 0.5 * (2.0 * PI * pos).cos() + 0.08 * (4.0 * PI * pos).cos();
    sinc * window
}

fn build_polyphase_table(num_phases: usize, cutoff_norm: f64, radius: isize) -> Vec<f32> {
    let tap_len = (2 * radius + 2) as usize;
    let mut table = vec![0.0_f32; num_phases * tap_len];
    let mut scratch = vec![0.0_f64; tap_len];
    let radius_f = radius as f64;

    for p in 0..num_phases {
        let frac = (p as f64) / (num_phases as f64);
        let mut sum = 0.0_f64;
        for (t_idx, slot) in scratch.iter_mut().enumerate() {
            let j = -radius + (t_idx as isize);
            let w = blackman_sinc_tap((j as f64) - frac, cutoff_norm, radius_f);
            *slot = w;
            sum += w;
        }
        let inv_sum = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        let row = &mut table[p * tap_len..(p + 1) * tap_len];
        for (dst, &w) in row.iter_mut().zip(scratch.iter()) {
            *dst = (w * inv_sum) as f32;
        }
    }

    table
}

#[inline]
fn convolve_row(mono: &[f32], base: isize, row: &[f32]) -> f32 {
    let tap_len = row.len();
    if base >= 0 && (base as usize) + tap_len <= mono.len() {
        let start = base as usize;
        let slice = &mono[start..start + tap_len];
        let mut acc = 0.0_f32;
        for (&s, &w) in slice.iter().zip(row.iter()) {
            acc += s * w;
        }
        acc
    } else {
        let mut acc = 0.0_f32;
        for (t_idx, &w) in row.iter().enumerate() {
            let idx = base + (t_idx as isize);
            if idx >= 0 && (idx as usize) < mono.len() {
                acc += mono[idx as usize] * w;
            }
        }
        acc
    }
}

/// Downmixes multi-channel interleaved PCM samples to mono and resamples from `src_rate` to
/// 16,000 Hz using a Blackman-windowed sinc low-pass FIR filter (cutoff ~7,400 Hz).
pub fn resample_to_16k_mono(interleaved: &[f32], channels: usize, src_rate: u32) -> Vec<f32> {
    if interleaved.is_empty() || channels == 0 || src_rate == 0 {
        return Vec::new();
    }

    let mono: Cow<'_, [f32]> = if channels == 1 {
        Cow::Borrowed(interleaved)
    } else {
        let frames = interleaved.len() / channels;
        if frames == 0 {
            return Vec::new();
        }
        let inv_ch = 1.0 / (channels as f32);
        let mut downmixed = Vec::with_capacity(frames);
        for chunk in interleaved.chunks_exact(channels) {
            let sum: f32 = chunk.iter().copied().sum();
            downmixed.push(sum * inv_ch);
        }
        Cow::Owned(downmixed)
    };

    if src_rate == TARGET_SAMPLE_RATE {
        return mono.into_owned();
    }

    let out_len =
        ((mono.len() as f64) * (TARGET_SAMPLE_RATE as f64) / (src_rate as f64)).round() as usize;
    if out_len == 0 {
        return Vec::new();
    }

    // ~7,400 Hz cutoff when downsampling to 16 kHz (8 kHz Nyquist), scaled down if upsampling from <16 kHz.
    let cutoff_hz = 7_400.0_f64.min(0.4625 * (src_rate.min(TARGET_SAMPLE_RATE) as f64));
    let cutoff_norm = cutoff_hz / (src_rate as f64);
    let radius = ((16.0 / cutoff_norm).ceil() as isize).clamp(16, 1024);
    let tap_len = (2 * radius + 2) as usize;

    let g = gcd_u32(src_rate, TARGET_SAMPLE_RATE);
    let up = (TARGET_SAMPLE_RATE / g) as usize;
    let down = (src_rate / g) as usize;

    let mut out = Vec::with_capacity(out_len);

    if up <= 512 {
        let table = build_polyphase_table(up, cutoff_norm, radius);
        let up_u64 = up as u64;
        let down_u64 = down as u64;
        for m in 0..out_len {
            let num = (m as u64) * down_u64;
            let i0 = (num / up_u64) as isize;
            let p = (num % up_u64) as usize;
            let row = &table[p * tap_len..(p + 1) * tap_len];
            out.push(convolve_row(&mono, i0 - radius, row));
        }
    } else {
        const SUBDIV: usize = 512;
        let table = build_polyphase_table(SUBDIV, cutoff_norm, radius);
        let step = (src_rate as f64) / (TARGET_SAMPLE_RATE as f64);
        for m in 0..out_len {
            let t = (m as f64) * step;
            let mut i0 = t.floor() as isize;
            let frac = t - (i0 as f64);
            let mut p = (frac * (SUBDIV as f64)).round() as usize;
            if p >= SUBDIV {
                p = 0;
                i0 += 1;
            }
            let row = &table[p * tap_len..(p + 1) * tap_len];
            out.push(convolve_row(&mono, i0 - radius, row));
        }
    }

    out
}

/// Trims leading and trailing silence using 20ms (320-sample) RMS energy frames at 16 kHz.
/// Preserves up to 120ms (1,920 samples) of leading/trailing padding, and returns an empty `Vec`
/// if fewer than 6 frames (~120ms active speech) exceed `rms_threshold`.
pub fn trim_silence_vad(samples_16k: &[f32], rms_threshold: f32) -> Vec<f32> {
    if samples_16k.is_empty() {
        return Vec::new();
    }

    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;
    let mut active_frames: usize = 0;

    for (idx, frame) in samples_16k.chunks(VAD_FRAME_SAMPLES).enumerate() {
        if frame.is_empty() {
            continue;
        }
        let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / (frame.len() as f32)).sqrt();
        if rms >= rms_threshold {
            active_frames += 1;
            if first_active.is_none() {
                first_active = Some(idx);
            }
            last_active = Some(idx);
        }
    }

    if active_frames < VAD_MIN_SPEECH_FRAMES {
        return Vec::new();
    }

    let (Some(first), Some(last)) = (first_active, last_active) else {
        return Vec::new();
    };

    let speech_start = first * VAD_FRAME_SAMPLES;
    let speech_end = ((last + 1) * VAD_FRAME_SAMPLES).min(samples_16k.len());
    let trim_start = speech_start.saturating_sub(VAD_PAD_SAMPLES);
    let trim_end = (speech_end + VAD_PAD_SAMPLES).min(samples_16k.len());

    samples_16k[trim_start..trim_end].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI as PI32;

    #[test]
    fn resamples_48khz_stereo_to_16khz_mono_preserving_440hz_and_rejecting_14khz_alias() {
        let src_rate = 48_000_u32;
        let duration_frames = 24_000_usize; // 0.5s -> 8,000 output frames at 16 kHz

        // 1) Pure 440 Hz stereo (L=0.7, R=0.3 -> expected mono amplitude = 0.5)
        let mut stereo_440 = Vec::with_capacity(duration_frames * 2);
        for n in 0..duration_frames {
            let phase = 2.0 * PI32 * 440.0 * (n as f32) / (src_rate as f32);
            let s = phase.sin();
            stereo_440.push(0.7 * s);
            stereo_440.push(0.3 * s);
        }

        let mono_16k = resample_to_16k_mono(&stereo_440, 2, src_rate);
        assert_eq!(mono_16k.len(), 8_000);

        // Verify interior waveform amplitude and phase fidelity (skipping short FIR edge transient)
        let mut max_err = 0.0_f32;
        for (m, &actual) in mono_16k.iter().enumerate().take(7_800).skip(200) {
            let expected = 0.5 * (2.0 * PI32 * 440.0 * (m as f32) / (TARGET_SAMPLE_RATE as f32)).sin();
            max_err = max_err.max((actual - expected).abs());
        }
        assert!(
            max_err < 0.005,
            "440 Hz passband sine error too large: {max_err}"
        );

        // 2) Pure 14 kHz tone above 8 kHz Nyquist (would alias to 2 kHz at full amplitude without LPF)
        let mut stereo_14k = Vec::with_capacity(duration_frames * 2);
        for n in 0..duration_frames {
            let s = (2.0 * PI32 * 14_000.0 * (n as f32) / (src_rate as f32)).sin();
            stereo_14k.push(s);
            stereo_14k.push(s);
        }

        let alias_out = resample_to_16k_mono(&stereo_14k, 2, src_rate);
        assert_eq!(alias_out.len(), 8_000);
        let max_alias = alias_out[200..7_800]
            .iter()
            .map(|s| s.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_alias < 0.002,
            "14 kHz tone leaked into 16 kHz baseband: peak={max_alias}"
        );

        // 3) Combined 440 Hz + 14 kHz stereo signal cleanly extracts 440 Hz
        let combined: Vec<f32> = stereo_440
            .iter()
            .zip(stereo_14k.iter())
            .map(|(&a, &b)| a + 0.5 * b)
            .collect();
        let filtered = resample_to_16k_mono(&combined, 2, src_rate);
        assert_eq!(filtered.len(), 8_000);
        for (m, &actual) in filtered.iter().enumerate().take(7_800).skip(200) {
            let expected = 0.5 * (2.0 * PI32 * 440.0 * (m as f32) / (TARGET_SAMPLE_RATE as f32)).sin();
            assert!(
                (actual - expected).abs() < 0.006,
                "combined signal mismatch at sample {m}: got {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn resamples_44100hz_and_fast_paths_16khz() {
        let frames_44k = 44_100_usize;
        let mut mono_44k = Vec::with_capacity(frames_44k);
        for n in 0..frames_44k {
            mono_44k.push(0.4 * (2.0 * PI32 * 440.0 * (n as f32) / 44_100.0).sin());
        }
        let out_16k = resample_to_16k_mono(&mono_44k, 1, 44_100);
        assert_eq!(out_16k.len(), 16_000);
        for (m, &actual) in out_16k.iter().enumerate().take(15_800).skip(200) {
            let expected = 0.4 * (2.0 * PI32 * 440.0 * (m as f32) / 16_000.0).sin();
            assert!((actual - expected).abs() < 0.006);
        }

        // Fast-path 16kHz stereo downmix
        let stereo_16k = vec![0.2_f32, 0.6_f32, -0.4_f32, 0.0_f32];
        let fast_out = resample_to_16k_mono(&stereo_16k, 2, 16_000);
        assert_eq!(fast_out.len(), 2);
        assert!((fast_out[0] - 0.4).abs() < 1e-6);
        assert!((fast_out[1] - (-0.2)).abs() < 1e-6);
    }

    #[test]
    fn trim_silence_vad_rejects_silence_noise_and_short_clicks_and_pads_speech() {
        let threshold = 0.0035_f32;

        // Pure silence -> empty
        let silence = vec![0.0_f32; 16_000];
        assert!(trim_silence_vad(&silence, threshold).is_empty());

        // Quiet background hiss below threshold -> empty
        let quiet_noise: Vec<f32> = (0..16_000)
            .map(|i| if i % 2 == 0 { 0.0015 } else { -0.0015 })
            .collect();
        assert!(trim_silence_vad(&quiet_noise, threshold).is_empty());

        // Short accidental tap/click (only 4 frames = 80ms < 6 frames minimum) -> empty
        let mut short_click = vec![0.0_f32; 16_000];
        for s in &mut short_click[4_000..4_000 + 4 * VAD_FRAME_SAMPLES] {
            *s = 0.25;
        }
        assert!(trim_silence_vad(&short_click, threshold).is_empty());

        // 1.0s leading silence + 0.5s active speech (25 frames = 8,000 samples) + 1.0s trailing silence
        let mut recording = vec![0.0_f32; 40_000];
        let speech_start = 16_000;
        let speech_len = 8_000;
        for i in 0..speech_len {
            recording[speech_start + i] =
                0.2 * (2.0 * PI32 * 440.0 * (i as f32) / (TARGET_SAMPLE_RATE as f32)).sin();
        }

        let trimmed = trim_silence_vad(&recording, threshold);
        // Expected: 1,920 leading pad + 8,000 speech + 1,920 trailing pad = 11,840 samples
        assert_eq!(trimmed.len(), speech_len + 2 * VAD_PAD_SAMPLES);
        assert!(trimmed[..VAD_PAD_SAMPLES].iter().all(|&s| s == 0.0));
        assert!(trimmed[VAD_PAD_SAMPLES + speech_len..]
            .iter()
            .all(|&s| s == 0.0));
        let active_rms = (trimmed[VAD_PAD_SAMPLES..VAD_PAD_SAMPLES + speech_len]
            .iter()
            .map(|&s| s * s)
            .sum::<f32>()
            / (speech_len as f32))
            .sqrt();
        assert!(active_rms > 0.1);
    }

    #[test]
    fn waveform_meter_rolls_clamps_and_resets() {
        let meter = WaveformMeter::new();
        assert_eq!(meter.snapshot(), [0.0; 16]);

        for i in 1..=16 {
            meter.push_level(i as f32 * 0.05);
        }
        let snap1 = meter.snapshot();
        assert!((snap1[0] - 0.05).abs() < 1e-6);
        assert!((snap1[15] - 0.80).abs() < 1e-6);

        // Clamping out-of-range and NaN inputs
        meter.push_level(1.75);
        meter.push_level(-0.4);
        meter.push_level(f32::NAN);
        let snap2 = meter.snapshot();
        assert!((snap2[0] - 0.20).abs() < 1e-6);
        assert!((snap2[13] - 1.0).abs() < 1e-6);
        assert!((snap2[14] - 0.0).abs() < 1e-6);
        assert!((snap2[15] - 0.0).abs() < 1e-6);

        meter.reset();
        assert_eq!(meter.snapshot(), [0.0; 16]);
    }
}
