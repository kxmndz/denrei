use crate::config::ContextConfig;
use crate::state::DesktopContext;
use anyhow::{bail, Context, Result};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const UMBRIEL_TIMEOUT: Duration = Duration::from_millis(120);
const CLIPBOARD_TIMEOUT: Duration = Duration::from_millis(80);
const UMBRIEL_MAX_BYTES: usize = 32 * 1024;
const WL_COPY_EXIT_WAIT: Duration = Duration::from_millis(200);

/// Snapshots the currently focused Wayland window (`umbriel focused-window`),
/// primary selection, and regular clipboard concurrently with strict non-blocking
/// timeouts so hotkey press latency is never stalled.
pub fn capture_desktop_context(cfg: &ContextConfig) -> DesktopContext {
    let max_chars = cfg.max_chars;

    let ((window_app_id, window_title), primary_selection, clipboard) =
        std::thread::scope(|scope| {
            let win_handle = scope.spawn(capture_focused_window);
            let sel_handle = scope.spawn(move || read_clipboard_text(true, max_chars));
            let clip_handle = scope.spawn(move || read_clipboard_text(false, max_chars));

            let win = win_handle.join().unwrap_or((None, None));
            let sel = sel_handle.join().unwrap_or(None);
            let clip = clip_handle.join().unwrap_or(None);
            (win, sel, clip)
        });

    let attach_window =
        cfg.auto_attach_window && (window_app_id.is_some() || window_title.is_some());
    let attach_selection = cfg.auto_attach_selection && primary_selection.is_some();
    let attach_clipboard = cfg.auto_attach_clipboard && clipboard.is_some();

    DesktopContext {
        window_app_id,
        window_title,
        primary_selection,
        clipboard,
        attach_window,
        attach_selection,
        attach_clipboard,
    }
}

fn capture_focused_window() -> (Option<String>, Option<String>) {
    let Some((bytes, capped)) = run_command_with_timeout(
        "umbriel",
        &["focused-window"],
        UMBRIEL_TIMEOUT,
        UMBRIEL_MAX_BYTES,
    ) else {
        return (None, None);
    };

    let Some(raw) = decode_utf8_bytes(&bytes, capped) else {
        return (None, None);
    };

    parse_umbriel_focused_window(raw)
}

/// Flexibly parses `umbriel focused-window` output across JSON, key-value lines,
/// tab/colon/pipe-separated single-line output, or bare single-line values.
pub fn parse_umbriel_focused_window(raw: &str) -> (Option<String>, Option<String>) {
    let trimmed = raw.trim();
    if is_empty_sentinel(trimmed) {
        return (None, None);
    }

    // 1. JSON format: `{"app_id": "...", "title": "..."}` (or nested under `window` / `focused_window`)
    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if val.is_null() {
                return (None, None);
            }
            let obj = val
                .get("window")
                .or_else(|| val.get("focused_window"))
                .unwrap_or(&val);
            if obj.is_null() {
                return (None, None);
            }
            let app_id = obj
                .get("app_id")
                .or_else(|| obj.get("app-id"))
                .or_else(|| obj.get("appId"))
                .or_else(|| obj.get("app"))
                .or_else(|| obj.get("class"))
                .and_then(|v| v.as_str())
                .and_then(clean_field);
            let title = obj
                .get("title")
                .or_else(|| obj.get("window_title"))
                .or_else(|| obj.get("name"))
                .and_then(|v| v.as_str())
                .and_then(clean_field);
            return (app_id, title);
        }
    }

    let non_empty_lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();

    if non_empty_lines.is_empty() {
        return (None, None);
    }

    // 2. Key-value lines: `app_id: ...\ntitle: ...` or `app-id=...\ntitle=...`
    if non_empty_lines.iter().any(|line| parse_kv_line(line).is_some()) {
        let mut app_id = None;
        let mut title = None;
        for line in &non_empty_lines {
            if let Some((kind, val)) = parse_kv_line(line) {
                match kind {
                    KvFieldKind::AppId => {
                        if app_id.is_none() {
                            app_id = clean_field(val);
                        }
                    }
                    KvFieldKind::Title => {
                        if title.is_none() {
                            title = clean_field(val);
                        }
                    }
                    KvFieldKind::OtherMeta => {}
                }
            }
        }
        return (app_id, title);
    }

    // 3. Multi-line non-KV fallback: first line = app_id, second line = title
    if non_empty_lines.len() >= 2 {
        return (
            clean_field(non_empty_lines[0]),
            clean_field(non_empty_lines[1]),
        );
    }

    // 4. Single-line format: tab-separated (including `*AppId\tTitle\t[tile ...]`), `: ` / ` | ` separated, or single value
    let line = non_empty_lines[0];
    if line.contains('\t') {
        let cols: Vec<&str> = line.split('\t').collect();
        let app_raw = cols[0].trim_start_matches('*');
        let title_raw = cols.get(1).copied().unwrap_or("");
        return (clean_field(app_raw), clean_field(title_raw));
    }
    if let Some((left, right)) = line.split_once(": ") {
        return (clean_field(left), clean_field(right));
    }
    if let Some((left, right)) = line.split_once(" | ") {
        return (clean_field(left), clean_field(right));
    }

    // Bare single line without delimiter: treat single token as app_id, multi-word string as title
    let cleaned = clean_field(line);
    if line.chars().any(char::is_whitespace) {
        (None, cleaned)
    } else {
        (cleaned, None)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KvFieldKind {
    AppId,
    Title,
    OtherMeta,
}

fn parse_kv_line(line: &str) -> Option<(KvFieldKind, &str)> {
    let (raw_key, raw_val) = line
        .split_once(':')
        .or_else(|| line.split_once('='))?;
    let key = raw_key.trim().to_ascii_lowercase();
    let kind = match key.as_str() {
        "app_id" | "app-id" | "appid" | "app" | "class" | "wm_class" | "wm-class" => {
            KvFieldKind::AppId
        }
        "title" | "window_title" | "window-title" | "name" => KvFieldKind::Title,
        "id" | "window_id" | "window-id" | "pid" | "workspace" | "output" | "monitor"
        | "floating" | "fullscreen" | "focused" => KvFieldKind::OtherMeta,
        _ => return None,
    };
    Some((kind, raw_val.trim()))
}

fn is_empty_sentinel(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    matches!(
        s.to_ascii_lowercase().as_str(),
        "none" | "null" | "(none)" | "(null)" | "<none>" | "<null>" | "no focused window"
    )
}

fn clean_field(s: &str) -> Option<String> {
    let mut t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"'))
            || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t = &t[1..t.len() - 1];
    }
    let trimmed_check = t.trim();
    if is_empty_sentinel(trimmed_check) {
        None
    } else {
        Some(t.trim().to_string())
    }
}

/// Reads UTF-8 text from the Wayland primary selection (`primary == true`) or
/// regular clipboard (`primary == false`) via `wl-paste`, enforcing an 80ms
/// strict timeout and truncating safely at `max_chars` Unicode characters.
pub fn read_clipboard_text(primary: bool, max_chars: usize) -> Option<String> {
    if max_chars == 0 {
        return None;
    }

    // Cap raw read at 4 bytes per UTF-8 char + margin so giant clipboards never stall or OOM.
    let max_bytes = max_chars.saturating_mul(4).saturating_add(64).max(4096);

    let args: &[&str] = if primary {
        &["--primary", "--no-newline"]
    } else {
        &["--no-newline"]
    };

    let (bytes, capped) =
        run_command_with_timeout("wl-paste", args, CLIPBOARD_TIMEOUT, max_bytes)?;

    let decoded = decode_utf8_bytes(&bytes, capped)?;
    if decoded.trim().is_empty() {
        return None;
    }

    let truncated = truncate_chars(decoded, max_chars);
    if truncated.trim().is_empty() {
        None
    } else {
        Some(truncated)
    }
}

/// Truncates `s` to at most `max_chars` Unicode scalar values on a valid UTF-8 boundary.
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => s[..byte_idx].to_string(),
        None => s.to_string(),
    }
}

/// Copies `text` to the Wayland clipboard by piping it to `wl-copy`'s stdin,
/// closing stdin so `wl-copy` forks its background selection server, and waiting
/// briefly for the parent `wl-copy` process to exit cleanly.
pub fn copy_to_clipboard(text: &str) -> Result<()> {
    let mut child = Command::new("wl-copy")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("failed to spawn wl-copy")?;

    {
        let mut stdin = child
            .stdin
            .take()
            .context("failed to open wl-copy stdin pipe")?;
        stdin
            .write_all(text.as_bytes())
            .context("failed writing text to wl-copy stdin")?;
        stdin.flush().ok();
    }

    let deadline = Instant::now() + WL_COPY_EXIT_WAIT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if status.success() {
                    return Ok(());
                }
                bail!("wl-copy exited with status {status}");
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    // Leave running if a custom foreground wrapper didn't fork within 200ms
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(4));
            }
            Err(e) => bail!("failed waiting on wl-copy: {e}"),
        }
    }
}

/// Decodes `bytes` as UTF-8. If `capped` is true and the byte slice ended mid-codepoint,
/// safely trims the incomplete trailing UTF-8 sequence; rejects genuine binary data.
fn decode_utf8_bytes(bytes: &[u8], capped: bool) -> Option<&str> {
    match std::str::from_utf8(bytes) {
        Ok(s) => Some(s),
        Err(err) => {
            if capped && err.error_len().is_none() {
                std::str::from_utf8(&bytes[..err.valid_up_to()]).ok()
            } else {
                None
            }
        }
    }
}

/// Spawns `program` with `args`, draining stdout via non-blocking `libc::poll`
/// so pipe buffers can never deadlock, and kills + reaps the child if `timeout` elapses.
fn run_command_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
    max_bytes: usize,
) -> Option<(Vec<u8>, bool)> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let mut stdout = child.stdout.take()?;
    let fd = stdout.as_raw_fd();
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags >= 0 {
            let _ = libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
    }

    let deadline = Instant::now() + timeout;
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let mut eof = false;
    let mut capped = false;

    while !eof && !capped {
        loop {
            match stdout.read(&mut tmp) {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(n) => {
                    let remaining_cap = max_bytes.saturating_sub(buf.len());
                    let take = n.min(remaining_cap);
                    buf.extend_from_slice(&tmp[..take]);
                    if buf.len() >= max_bytes {
                        capped = true;
                        break;
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
            }
        }

        if eof || capped {
            break;
        }

        let now = Instant::now();
        if now >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }

        let remaining = deadline.saturating_duration_since(now);
        let wait_ms = remaining.as_millis().clamp(1, 15) as libc::c_int;
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        unsafe {
            let _ = libc::poll(&mut pfd, 1, wait_ms);
        }
    }

    drop(stdout);

    if capped {
        let _ = child.kill();
        let _ = child.wait();
        return Some((buf, true));
    }

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return if status.success() {
                    Some((buf, false))
                } else {
                    None
                };
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_umbriel_json_formats() {
        let json = r#"{"app_id": "com.mitchellh.ghostty", "title": "cargo test --release"}"#;
        assert_eq!(
            parse_umbriel_focused_window(json),
            (
                Some("com.mitchellh.ghostty".to_string()),
                Some("cargo test --release".to_string())
            )
        );

        let nested = r#"{"focused_window": {"appId": "org.mozilla.firefox", "title": "Rust Docs"}}"#;
        assert_eq!(
            parse_umbriel_focused_window(nested),
            (
                Some("org.mozilla.firefox".to_string()),
                Some("Rust Docs".to_string())
            )
        );

        let empty_json = r#"{"app_id": null, "title": ""}"#;
        assert_eq!(parse_umbriel_focused_window(empty_json), (None, None));
    }

    #[test]
    fn parses_umbriel_key_value_formats() {
        let kv1 = "app_id: Alacritty\ntitle: nvim src/context.rs\npid: 4210\n";
        assert_eq!(
            parse_umbriel_focused_window(kv1),
            (
                Some("Alacritty".to_string()),
                Some("nvim src/context.rs".to_string())
            )
        );

        let kv2 = "app-id: \"code-oss\"\ntitle: \"denrei - Visual Studio Code\"";
        assert_eq!(
            parse_umbriel_focused_window(kv2),
            (
                Some("code-oss".to_string()),
                Some("denrei - Visual Studio Code".to_string())
            )
        );
    }

    #[test]
    fn parses_umbriel_tab_colon_and_single_line_formats() {
        assert_eq!(
            parse_umbriel_focused_window("Alacritty\tcargo test"),
            (
                Some("Alacritty".to_string()),
                Some("cargo test".to_string())
            )
        );

        assert_eq!(
            parse_umbriel_focused_window(
                "*Alacritty\t~/Projects/denrei: agy -c - agy\t[tile 1564x930+18+52]\n"
            ),
            (
                Some("Alacritty".to_string()),
                Some("~/Projects/denrei: agy -c - agy".to_string())
            )
        );

        assert_eq!(
            parse_umbriel_focused_window("Alacritty: cargo test"),
            (
                Some("Alacritty".to_string()),
                Some("cargo test".to_string())
            )
        );

        assert_eq!(
            parse_umbriel_focused_window("com.mitchellh.ghostty"),
            (Some("com.mitchellh.ghostty".to_string()), None)
        );

        assert_eq!(
            parse_umbriel_focused_window("Mozilla Firefox"),
            (None, Some("Mozilla Firefox".to_string()))
        );
    }

    #[test]
    fn handles_empty_and_null_umbriel_outputs() {
        assert_eq!(parse_umbriel_focused_window(""), (None, None));
        assert_eq!(parse_umbriel_focused_window("   \n  "), (None, None));
        assert_eq!(parse_umbriel_focused_window("none"), (None, None));
        assert_eq!(parse_umbriel_focused_window("null"), (None, None));
        assert_eq!(
            parse_umbriel_focused_window("app_id: none\ntitle: null"),
            (None, None)
        );
    }

    #[test]
    fn truncates_multibyte_utf8_on_char_boundaries() {
        let text = "伝令🦀Denrei — fast AI";
        assert_eq!(truncate_chars(text, 0), "");
        assert_eq!(truncate_chars(text, 2), "伝令");
        assert_eq!(truncate_chars(text, 3), "伝令🦀");
        assert_eq!(truncate_chars(text, 10), "伝令🦀Denrei ");
        assert_eq!(truncate_chars(text, 11), "伝令🦀Denrei —");
        assert_eq!(truncate_chars(text, 100), text);

        // Also test mid-codepoint byte buffer recovery when capped
        let raw = "伝令🦀".as_bytes(); // 3 + 3 + 4 = 10 bytes
        assert_eq!(decode_utf8_bytes(&raw[..8], true), Some("伝令"));
        assert_eq!(decode_utf8_bytes(&[0xff, 0xfe, 0xfd], true), None);
    }

    #[test]
    fn command_timeout_kills_stalled_subprocess_promptly() {
        let start = Instant::now();
        let res = run_command_with_timeout("sleep", &["2"], Duration::from_millis(60), 4096);
        assert!(res.is_none());
        assert!(start.elapsed() < Duration::from_millis(600));
    }
}
