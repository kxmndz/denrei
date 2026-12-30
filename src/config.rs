use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const NOCTALIA_TEMPLATE_CONTENT: &str = include_str!("../contrib/noctalia.toml.tmpl");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InjectMethod {
    #[default]
    Type,
    Paste,
    Clipboard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    #[default]
    Openai,
    Agy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RoutingConfig {
    pub enabled: bool,
    pub fallback_enabled: bool,
    pub fallback_providers: Vec<String>,
    pub offline_provider: String,
    pub offline_model: String,
    pub offline_model_patterns: Vec<String>,
    pub battery_provider: String,
    pub battery_model: String,
    pub connectivity_probe_addrs: Vec<String>,
    pub connectivity_probe_timeout_ms: u64,
    pub probe_cache_ttl_secs: u64,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            fallback_enabled: true,
            fallback_providers: Vec::new(),
            offline_provider: "local".to_string(),
            offline_model: String::new(),
            offline_model_patterns: vec!["qwen".to_string(), "gemma".to_string()],
            battery_provider: "agy".to_string(),
            battery_model: "gemini-4-hydrogen-low".to_string(),
            connectivity_probe_addrs: vec![
                "1.1.1.1:443".to_string(),
                "8.8.8.8:443".to_string(),
            ],
            connectivity_probe_timeout_ms: 750,
            probe_cache_ttl_secs: 5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub hold_threshold_ms: u64,
    pub max_record_secs: u64,
    pub default_provider: String,
    pub default_model: String,
    pub routing: RoutingConfig,
    pub ui: UiConfig,
    pub context: ContextConfig,
    pub stt: SttConfig,
    pub dictation: DictationConfig,
    pub providers: BTreeMap<String, ProviderConfig>,
}

impl Default for Config {
    fn default() -> Self {
        let mut providers = BTreeMap::new();
        providers.insert("local".to_string(), ProviderConfig::default());
        providers.insert("agy".to_string(), ProviderConfig::default_agy());
        Self {
            hold_threshold_ms: 200,
            max_record_secs: 120,
            default_provider: "local".to_string(),
            default_model: String::new(),
            routing: RoutingConfig::default(),
            ui: UiConfig::default(),
            context: ContextConfig::default(),
            stt: SttConfig::default(),
            dictation: DictationConfig::default(),
            providers,
        }
    }
}

impl Config {
    pub fn load() -> Result<Self> {
        let path = config_file_path();
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed reading config file {}", path.display()))?;
        Self::from_toml_str(&raw)
    }

    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let mut cfg: Self = toml::from_str(raw).context("failed parsing config TOML")?;
        if cfg.providers.is_empty() {
            cfg.providers
                .insert("local".to_string(), ProviderConfig::default());
        }
        if cfg.routing.enabled
            && cfg.routing.battery_provider == "agy"
            && !cfg.providers.contains_key("agy")
        {
            cfg.providers
                .insert("agy".to_string(), ProviderConfig::default_agy());
        }
        if !cfg.providers.contains_key(&cfg.default_provider) {
            if let Some(first) = cfg.providers.keys().next().cloned() {
                cfg.default_provider = first;
            }
        }
        Ok(cfg)
    }

    pub fn write_default_if_missing() -> Result<PathBuf> {
        let dir = config_dir();
        fs::create_dir_all(&dir)?;
        let path = dir.join("config.toml");
        if !path.exists() {
            let content = toml::to_string_pretty(&Self::default())?;
            fs::write(&path, content)?;
        }
        Ok(path)
    }

    pub fn provider_names(&self) -> Vec<String> {
        self.providers.keys().cloned().collect()
    }

    pub fn get_provider(&self, name: &str) -> ProviderConfig {
        if let Some(p) = self.providers.get(name) {
            return p.clone();
        }
        if name == "agy" {
            return ProviderConfig::default_agy();
        }
        self.providers
            .get(&self.default_provider)
            .cloned()
            .or_else(|| self.providers.values().next().cloned())
            .unwrap_or_default()
    }

    pub fn effective_default_model(&self, provider_name: &str) -> Option<String> {
        if provider_name == self.default_provider {
            if let Some(model) = clean_model(&self.default_model) {
                return Some(model);
            }
        }
        if let Some(p) = self.providers.get(provider_name) {
            return clean_model(&p.model);
        }
        if provider_name == "agy" {
            return clean_model(&ProviderConfig::default_agy().model);
        }
        None
    }
}

fn clean_model(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        None
    } else {
        Some(trimmed.to_string())
    }
}

pub fn is_loopback_url(url: &str) -> bool {
    let rest = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))
        .unwrap_or("");
    let host_port = rest.split('/').next().unwrap_or("");
    host_port.starts_with("127.0.0.1")
        || host_port.starts_with("localhost")
        || host_port.starts_with("[::1]")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub width: u32,
    pub pill_width: u32,
    pub pill_height: u32,
    pub prompt_height: u32,
    pub max_height: u32,
    pub top_margin: i32,
    pub corner_radius: f32,
    pub opacity: f32,
    pub backdrop_blur: bool,
    pub font_family: String,
    pub mono_font_family: String,
    pub font_size: f32,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            width: 640,
            pill_width: 330,
            pill_height: 54,
            prompt_height: 102,
            max_height: 520,
            top_margin: 56,
            corner_radius: 18.0,
            opacity: 0.94,
            backdrop_blur: true,
            font_family: "Inter".to_string(),
            mono_font_family: "JetBrains Mono".to_string(),
            font_size: 14.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextConfig {
    pub auto_attach_selection: bool,
    pub auto_attach_window: bool,
    pub auto_attach_clipboard: bool,
    pub max_chars: usize,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            auto_attach_selection: true,
            auto_attach_window: true,
            auto_attach_clipboard: false,
            max_chars: 16_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SttConfig {
    pub model: String,
    pub language: String,
    pub threads: usize,
    pub unload_after_secs: u64,
    pub initial_prompt: String,
    pub vad_rms_threshold: f32,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            model: "base.en".to_string(),
            language: "en".to_string(),
            threads: 6,
            unload_after_secs: 300,
            initial_prompt: String::new(),
            vad_rms_threshold: 0.0035,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DictationConfig {
    pub inject_method: InjectMethod,
    pub trailing_space: bool,
}

impl Default for DictationConfig {
    fn default() -> Self {
        Self {
            inject_method: InjectMethod::Type,
            trailing_space: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    pub api_key_env: String,
    pub first_token_timeout_secs: u64,
    pub system_prompt: String,
    pub agy_bin: String,
    pub agy_disable_slash_commands: bool,
    pub agy_extra_args: Vec<String>,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            kind: ProviderKind::Openai,
            base_url: "http://127.0.0.1:8067/v1".to_string(),
            model: "auto".to_string(),
            api_key: String::new(),
            api_key_env: String::new(),
            first_token_timeout_secs: 180,
            system_prompt: "You are Denrei, a fast, concise desktop assistant running on CachyOS Linux. Prefer direct, high-signal answers with clean markdown.".to_string(),
            agy_bin: "agy".to_string(),
            agy_disable_slash_commands: true,
            agy_extra_args: Vec::new(),
        }
    }
}

impl ProviderConfig {
    pub fn default_agy() -> Self {
        Self {
            kind: ProviderKind::Agy,
            base_url: String::new(),
            model: "gemini-4-hydrogen-low".to_string(),
            api_key: String::new(),
            api_key_env: String::new(),
            first_token_timeout_secs: 180,
            system_prompt: Self::default().system_prompt,
            agy_bin: "agy".to_string(),
            agy_disable_slash_commands: true,
            agy_extra_args: Vec::new(),
        }
    }

    pub fn resolved_api_key(&self) -> Option<String> {
        if !self.api_key.trim().is_empty() {
            return Some(self.api_key.trim().to_string());
        }
        if !self.api_key_env.trim().is_empty() {
            if let Ok(val) = std::env::var(self.api_key_env.trim()) {
                if !val.trim().is_empty() {
                    return Some(val.trim().to_string());
                }
            }
        }
        None
    }
}

/// Noctalia Material 3 color palette tokens.
/// Matches both `contrib/noctalia.toml.tmpl` (TOML) and `noctalia theme --dark` (JSON).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ThemePalette {
    pub surface: String,
    pub surface_container_lowest: String,
    pub surface_container_low: String,
    pub surface_container: String,
    pub surface_container_high: String,
    pub surface_container_highest: String,
    pub on_surface: String,
    pub on_surface_variant: String,
    pub primary: String,
    pub on_primary: String,
    pub primary_container: String,
    pub on_primary_container: String,
    pub secondary: String,
    pub secondary_container: String,
    pub on_secondary_container: String,
    pub tertiary: String,
    pub on_tertiary: String,
    pub tertiary_container: String,
    pub on_tertiary_container: String,
    pub error: String,
    pub error_container: String,
    pub on_error_container: String,
    pub outline: String,
    pub outline_variant: String,
    pub shadow: String,
}

impl Default for ThemePalette {
    fn default() -> Self {
        Self {
            surface: "#131318".to_string(),
            surface_container_lowest: "#0e0e13".to_string(),
            surface_container_low: "#1b1b21".to_string(),
            surface_container: "#1f1f25".to_string(),
            surface_container_high: "#2a292f".to_string(),
            surface_container_highest: "#34343a".to_string(),
            on_surface: "#e4e1e9".to_string(),
            on_surface_variant: "#c7c5d0".to_string(),
            primary: "#bdc2ff".to_string(),
            on_primary: "#262b61".to_string(),
            primary_container: "#3d4279".to_string(),
            on_primary_container: "#e0e0ff".to_string(),
            secondary: "#c5c4dd".to_string(),
            secondary_container: "#444559".to_string(),
            on_secondary_container: "#e1e0f9".to_string(),
            tertiary: "#e7b9d5".to_string(),
            on_tertiary: "#45263c".to_string(),
            tertiary_container: "#5e3c53".to_string(),
            on_tertiary_container: "#ffd7ee".to_string(),
            error: "#ffb4ab".to_string(),
            error_container: "#93000a".to_string(),
            on_error_container: "#ffdad6".to_string(),
            outline: "#91909a".to_string(),
            outline_variant: "#46464f".to_string(),
            shadow: "#000000".to_string(),
        }
    }
}

impl ThemePalette {
    pub fn load() -> Self {
        let toml_path = theme_file_path();
        if let Ok(raw) = fs::read_to_string(&toml_path) {
            if let Ok(palette) = Self::from_str_auto(&raw) {
                return palette;
            }
        }
        Self::default()
    }

    pub fn from_str_auto(raw: &str) -> Result<Self> {
        let trimmed = raw.trim_start();
        if trimmed.starts_with('{') {
            serde_json::from_str(raw).context("failed parsing Noctalia theme JSON")
        } else {
            toml::from_str(raw).context("failed parsing Noctalia theme TOML")
        }
    }
}

pub fn parse_hex_rgba(hex: &str, alpha: u8) -> [u8; 4] {
    let s = hex.trim().trim_start_matches('#');
    match s.len() {
        6 => {
            let r = u8::from_str_radix(&s[0..2], 16).unwrap_or(31);
            let g = u8::from_str_radix(&s[2..4], 16).unwrap_or(31);
            let b = u8::from_str_radix(&s[4..6], 16).unwrap_or(37);
            [r, g, b, alpha]
        }
        8 => {
            let r = u8::from_str_radix(&s[0..2], 16).unwrap_or(31);
            let g = u8::from_str_radix(&s[2..4], 16).unwrap_or(31);
            let b = u8::from_str_radix(&s[4..6], 16).unwrap_or(37);
            let a = u8::from_str_radix(&s[6..8], 16).unwrap_or(alpha);
            [r, g, b, a]
        }
        _ => [31, 31, 37, alpha],
    }
}

pub fn config_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("denrei")
}

pub fn config_file_path() -> PathBuf {
    config_dir().join("config.toml")
}

pub fn theme_file_path() -> PathBuf {
    config_dir().join("theme.toml")
}

pub fn noctalia_template_path() -> PathBuf {
    config_dir().join("noctalia.toml.tmpl")
}

pub fn data_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("denrei")
}

pub fn models_dir() -> PathBuf {
    data_dir().join("models")
}

pub fn model_file_path(model_name: &str) -> PathBuf {
    let clean = model_name
        .trim()
        .trim_start_matches("ggml-")
        .trim_end_matches(".bin");
    models_dir().join(format!("ggml-{clean}.bin"))
}

pub fn runtime_socket_path() -> PathBuf {
    if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir).join("denrei.sock");
        }
    }
    let uid = unsafe { libc::geteuid() };
    PathBuf::from(format!("/tmp/denrei-{uid}.sock"))
}

/// Initializes `~/.config/denrei/noctalia.toml.tmpl` and renders `~/.config/denrei/theme.toml`
/// from Noctalia's active wallpaper (if running) or fallback Noctalia wallpaper.
pub fn init_theme_files() -> Result<PathBuf> {
    let dir = config_dir();
    fs::create_dir_all(&dir)?;
    let tmpl_path = noctalia_template_path();
    let out_path = theme_file_path();
    fs::write(&tmpl_path, NOCTALIA_TEMPLATE_CONTENT)?;

    // Try querying active wallpaper from running Noctalia instance first
    let mut wallpaper = Command::new("noctalia")
        .args(["msg", "wallpaper-get"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty() && Path::new(s).exists());

    if wallpaper.is_none() {
        let fallback = "/usr/share/noctalia/assets/noctalia-wallpaper.png";
        if Path::new(fallback).exists() {
            wallpaper = Some(fallback.to_string());
        }
    }

    if let Some(wp) = wallpaper {
        let render_spec = format!("{}:{}", tmpl_path.display(), out_path.display());
        let mut cmd = Command::new("noctalia");
        cmd.args(["theme", &wp, "-r", &render_spec]);

        if let Some(scheme) = Command::new("noctalia")
            .args(["msg", "color-scheme-get"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .split_whitespace()
                    .nth(1)
                    .map(str::to_string)
            })
        {
            cmd.args(["--scheme", &scheme]);
        }

        let mode_flag = Command::new("noctalia")
            .args(["msg", "theme-mode-get"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                if String::from_utf8_lossy(&o.stdout).trim() == "light" {
                    "--light"
                } else {
                    "--dark"
                }
            })
            .unwrap_or("--dark");
        cmd.arg(mode_flag);

        let pure_black = Command::new("noctalia")
            .args(["msg", "config-get", "theme.pure_black_dark"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .is_some_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "true");
        if pure_black && mode_flag == "--dark" {
            cmd.arg("--pure-black");
        }

        let status = cmd.status();
        if let Ok(st) = status {
            if st.success() && out_path.exists() {
                return Ok(out_path);
            }
        }
    }

    // Fallback: serialize built-in Noctalia dark palette
    let content = toml::to_string_pretty(&ThemePalette::default())?;
    fs::write(&out_path, content)?;
    Ok(out_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_partial_config_with_defaults() {
        let toml_raw = r#"
            hold_threshold_ms = 240
            [stt]
            model = "small.en"
        "#;
        let cfg = Config::from_toml_str(toml_raw).unwrap();
        assert_eq!(cfg.hold_threshold_ms, 240);
        assert_eq!(cfg.stt.model, "small.en");
        assert_eq!(cfg.default_provider, "local");
        assert_eq!(
            cfg.get_provider("local").base_url,
            "http://127.0.0.1:8067/v1"
        );
    }

    #[test]
    fn parses_noctalia_toml_and_json_palettes() {
        let toml_theme = r##"
            primary = "#bdc2ff"
            surface_container = "#1f1f25"
            on_surface = "#e4e1e9"
        "##;
        let p1 = ThemePalette::from_str_auto(toml_theme).unwrap();
        assert_eq!(p1.primary, "#bdc2ff");
        assert_eq!(p1.surface_container, "#1f1f25");

        let json_theme = r##"{
            "primary": "#a8afff",
            "surface_container": "#121318"
        }"##;
        let p2 = ThemePalette::from_str_auto(json_theme).unwrap();
        assert_eq!(p2.primary, "#a8afff");
        assert_eq!(p2.surface_container, "#121318");
    }

    #[test]
    fn parses_hex_colors_cleanly() {
        assert_eq!(parse_hex_rgba("#bdc2ff", 240), [0xbd, 0xc2, 0xff, 240]);
        assert_eq!(parse_hex_rgba("1f1f25", 255), [0x1f, 0x1f, 0x25, 255]);
    }

    #[test]
    fn legacy_partial_toml_auto_synthesizes_agy_provider() {
        let toml_raw = r#"
            hold_threshold_ms = 240
            [stt]
            model = "small.en"
        "#;
        let cfg = Config::from_toml_str(toml_raw).unwrap();
        assert!(cfg.routing.enabled);
        assert!(cfg.routing.fallback_enabled);
        assert!(cfg.routing.fallback_providers.is_empty());
        let agy = cfg.providers.get("agy").expect("agy should be synthesized");
        assert_eq!(agy.kind, ProviderKind::Agy);
        assert_eq!(agy.model, "gemini-4-hydrogen-low");
        assert_eq!(cfg.get_provider("agy").kind, ProviderKind::Agy);
        assert_eq!(cfg.get_provider("agy").model, "gemini-4-hydrogen-low");
    }

    #[test]
    fn effective_default_model_precedence_and_auto_handling() {
        let toml_raw = r#"
            default_provider = "local"
            default_model = "  qwen3-32b  "

            [providers.local]
            model = "llama-3"

            [providers.agy]
            kind = "agy"
            model = "gemini-2.5-flash"

            [providers.empty_prov]
            model = "AUTO"
        "#;
        let cfg = Config::from_toml_str(toml_raw).unwrap();
        assert_eq!(
            cfg.effective_default_model("local"),
            Some("qwen3-32b".to_string())
        );
        assert_eq!(
            cfg.effective_default_model("agy"),
            Some("gemini-2.5-flash".to_string())
        );
        assert_eq!(cfg.effective_default_model("empty_prov"), None);

        let auto_top = r#"
            default_provider = "local"
            default_model = "auto"

            [providers.local]
            model = "auto"
        "#;
        let cfg2 = Config::from_toml_str(auto_top).unwrap();
        assert_eq!(cfg2.effective_default_model("local"), None);

        let empty_top = r#"
            default_provider = "local"
            default_model = ""

            [providers.local]
            model = "gemma-3"
        "#;
        let cfg3 = Config::from_toml_str(empty_top).unwrap();
        assert_eq!(
            cfg3.effective_default_model("local"),
            Some("gemma-3".to_string())
        );
    }

    #[test]
    fn explicit_routing_and_agy_overrides_deserialize() {
        let toml_raw = r#"
            default_provider = "agy"
            default_model = "gemini-4-hydrogen-high"

            [routing]
            enabled = false
            fallback_enabled = false
            fallback_providers = ["openrouter", "agy"]
            offline_provider = "offline_local"
            offline_model = "qwen3-8b"
            offline_model_patterns = ["qwen", "llama"]
            battery_provider = "agy"
            battery_model = "gemini-4-hydrogen-low"
            connectivity_probe_addrs = ["9.9.9.9:443"]
            connectivity_probe_timeout_ms = 1200
            probe_cache_ttl_secs = 15

            [providers.agy]
            kind = "agy"
            model = "gemini-4-hydrogen-low"
            agy_bin = "/usr/local/bin/agy"
            agy_disable_slash_commands = false
            agy_extra_args = ["--flag", "val"]
        "#;
        let cfg = Config::from_toml_str(toml_raw).unwrap();
        assert!(!cfg.routing.enabled);
        assert!(!cfg.routing.fallback_enabled);
        assert_eq!(cfg.routing.fallback_providers, vec!["openrouter", "agy"]);
        assert_eq!(cfg.routing.offline_provider, "offline_local");
        assert_eq!(cfg.routing.offline_model, "qwen3-8b");
        assert_eq!(cfg.routing.offline_model_patterns, vec!["qwen", "llama"]);
        assert_eq!(cfg.routing.connectivity_probe_addrs, vec!["9.9.9.9:443"]);
        assert_eq!(cfg.routing.connectivity_probe_timeout_ms, 1200);
        assert_eq!(cfg.routing.probe_cache_ttl_secs, 15);

        let agy = cfg.get_provider("agy");
        assert_eq!(agy.kind, ProviderKind::Agy);
        assert_eq!(agy.agy_bin, "/usr/local/bin/agy");
        assert!(!agy.agy_disable_slash_commands);
        assert_eq!(agy.agy_extra_args, vec!["--flag", "val"]);
        assert_eq!(
            cfg.effective_default_model("agy"),
            Some("gemini-4-hydrogen-high".to_string())
        );
    }
}
