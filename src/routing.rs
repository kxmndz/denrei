use crate::config::{is_loopback_url, Config, ProviderKind, RoutingConfig};
use futures_util::stream::FuturesUnordered;
use futures_util::StreamExt;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerSource {
    Ac,
    Battery,
    Unknown,
}

impl PowerSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ac => "ac",
            Self::Battery => "battery",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvState {
    pub online: bool,
    pub power: PowerSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingRule {
    OfflineLocal,
    BatteryAgy,
    Normal,
}

impl RoutingRule {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::OfflineLocal => "offline",
            Self::BatteryAgy => "battery",
            Self::Normal => "normal",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteDecision {
    pub rule: RoutingRule,
    pub provider_name: String,
    pub model_override: Option<String>,
    pub preferred_model_patterns: Vec<String>,
    pub locked: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderCandidate {
    pub provider_name: String,
    pub model_override: Option<String>,
    pub preferred_model_patterns: Vec<String>,
}

/// Detects the current system power source from `/sys/class/power_supply`.
pub fn detect_power_source() -> PowerSource {
    detect_power_source_from_dir(Path::new("/sys/class/power_supply"))
}

/// Detects power source by inspecting sysfs-style power supply entries in `dir`.
pub fn detect_power_source_from_dir(dir: &Path) -> PowerSource {
    let Ok(entries) = fs::read_dir(dir) else {
        return PowerSource::Unknown;
    };

    let mut saw_mains = false;
    let mut any_mains_online = false;
    let mut saw_battery = false;
    let mut any_battery_discharging = false;

    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(kind_raw) = fs::read_to_string(path.join("type")) else {
            continue;
        };
        let kind = kind_raw.trim();

        if kind.eq_ignore_ascii_case("Mains") {
            saw_mains = true;
            if let Ok(online_raw) = fs::read_to_string(path.join("online")) {
                if online_raw.trim() == "1" {
                    any_mains_online = true;
                }
            }
        } else if kind.eq_ignore_ascii_case("Battery") {
            saw_battery = true;
            if let Ok(status_raw) = fs::read_to_string(path.join("status")) {
                if status_raw.trim().eq_ignore_ascii_case("Discharging") {
                    any_battery_discharging = true;
                }
            }
        }
    }

    if any_mains_online {
        PowerSource::Ac
    } else if saw_mains || any_battery_discharging {
        PowerSource::Battery
    } else if saw_battery {
        PowerSource::Ac
    } else {
        PowerSource::Unknown
    }
}

/// Returns `true` if `/proc/net/route` or `/proc/net/ipv6_route` has an active non-loopback default route.
pub fn has_default_route() -> bool {
    if let Ok(v4) = fs::read_to_string("/proc/net/route") {
        if has_default_ipv4_route(&v4) {
            return true;
        }
    }
    if let Ok(v6) = fs::read_to_string("/proc/net/ipv6_route") {
        if has_default_ipv6_route(&v6) {
            return true;
        }
    }
    false
}

/// Parses `/proc/net/route` contents for an active non-loopback IPv4 default gateway.
pub fn has_default_ipv4_route(contents: &str) -> bool {
    for line in contents.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 4 {
            continue;
        }
        let iface = cols[0];
        let dest = cols[1];
        if iface == "lo" || dest != "00000000" {
            continue;
        }
        if let Ok(flags) = u32::from_str_radix(cols[3], 16) {
            if (flags & 0x1) != 0 {
                return true;
            }
        }
    }
    false
}

/// Parses `/proc/net/ipv6_route` contents for an active non-loopback IPv6 default gateway.
pub fn has_default_ipv6_route(contents: &str) -> bool {
    for line in contents.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 10 {
            continue;
        }
        let dest = cols[0];
        let prefix_len = cols[1];
        let iface = cols[9];
        if iface == "lo"
            || dest != "00000000000000000000000000000000"
            || prefix_len != "00"
        {
            continue;
        }
        if let Ok(flags) = u32::from_str_radix(cols[8], 16) {
            if (flags & 0x1) != 0 {
                return true;
            }
        }
    }
    false
}

/// Fast, non-blocking environment detection using sysfs power supply and procfs default routes.
pub fn detect_env_state_fast() -> EnvState {
    EnvState {
        online: has_default_route(),
        power: detect_power_source(),
    }
}

/// Cached two-stage environment detector (procfs default route + concurrent TCP reachability probe).
#[derive(Debug, Default)]
pub struct EnvProbeCache {
    cached: Mutex<Option<(Instant, bool)>>,
}

impl EnvProbeCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Detects live power source and network reachability, caching Stage-2 TCP probe results.
    pub async fn detect(&self, cfg: &RoutingConfig) -> EnvState {
        self.detect_with_route(cfg, true, has_default_route()).await
    }

    /// Detects live power source and network reachability, bypassing any cached Stage-2 probe result.
    pub async fn detect_fresh(&self, cfg: &RoutingConfig) -> EnvState {
        self.detect_with_route(cfg, false, has_default_route())
            .await
    }

    async fn detect_with_route(
        &self,
        cfg: &RoutingConfig,
        use_cache: bool,
        route_up: bool,
    ) -> EnvState {
        let power = detect_power_source();

        if !route_up {
            *self.cached.lock().await = None;
            return EnvState {
                online: false,
                power,
            };
        }

        if cfg.connectivity_probe_addrs.is_empty() {
            return EnvState {
                online: true,
                power,
            };
        }

        if use_cache {
            let ttl = Duration::from_secs(cfg.probe_cache_ttl_secs);
            let guard = self.cached.lock().await;
            if let Some((checked_at, reachable)) = *guard {
                if checked_at.elapsed() < ttl {
                    return EnvState {
                        online: reachable,
                        power,
                    };
                }
            }
        }

        let timeout = Duration::from_millis(cfg.connectivity_probe_timeout_ms.max(100));
        let mut futs = FuturesUnordered::new();
        for addr in &cfg.connectivity_probe_addrs {
            let addr = addr.trim().to_string();
            if addr.is_empty() {
                continue;
            }
            futs.push(async move { tokio::time::timeout(timeout, TcpStream::connect(&addr)).await });
        }

        let reachable = if futs.is_empty() {
            true
        } else {
            let mut any_ok = false;
            while let Some(res) = futs.next().await {
                if let Ok(Ok(_stream)) = res {
                    any_ok = true;
                    break;
                }
            }
            any_ok
        };

        *self.cached.lock().await = Some((Instant::now(), reachable));

        EnvState {
            online: reachable,
            power,
        }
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

/// Resolves the provider/model routing decision from config, environment state, and manual overrides.
pub fn resolve_route(
    cfg: &Config,
    env: EnvState,
    manual_provider: &str,
    manual_model: Option<&str>,
) -> RouteDecision {
    if cfg.routing.enabled && !env.online {
        let offline_provider = cfg.routing.offline_provider.trim();
        let provider_name = if offline_provider.is_empty() {
            "local".to_string()
        } else {
            offline_provider.to_string()
        };
        return RouteDecision {
            rule: RoutingRule::OfflineLocal,
            provider_name,
            model_override: clean_model(&cfg.routing.offline_model),
            preferred_model_patterns: cfg.routing.offline_model_patterns.clone(),
            locked: true,
        };
    }

    if cfg.routing.enabled && env.power == PowerSource::Battery {
        let battery_provider = cfg.routing.battery_provider.trim();
        let provider_name = if battery_provider.is_empty() {
            "agy".to_string()
        } else {
            battery_provider.to_string()
        };
        return RouteDecision {
            rule: RoutingRule::BatteryAgy,
            provider_name,
            model_override: clean_model(&cfg.routing.battery_model),
            preferred_model_patterns: Vec::new(),
            locked: true,
        };
    }

    let trimmed_manual = manual_provider.trim();
    let provider_name = if !trimmed_manual.is_empty() && cfg.providers.contains_key(trimmed_manual)
    {
        trimmed_manual.to_string()
    } else {
        cfg.default_provider.clone()
    };

    let model_override = manual_model
        .and_then(clean_model)
        .or_else(|| cfg.effective_default_model(&provider_name));

    RouteDecision {
        rule: RoutingRule::Normal,
        provider_name,
        model_override,
        preferred_model_patterns: Vec::new(),
        locked: false,
    }
}

/// Resolves ordered fallback provider candidates after `primary` fails before producing output.
pub fn resolve_fallback_candidates(
    cfg: &Config,
    env: EnvState,
    primary: &RouteDecision,
) -> Vec<ProviderCandidate> {
    if !cfg.routing.fallback_enabled {
        return Vec::new();
    }

    let mut raw_names: Vec<String> = Vec::new();
    if !cfg.routing.fallback_providers.is_empty() {
        raw_names.extend(cfg.routing.fallback_providers.iter().cloned());
    } else if env.online {
        raw_names.push(cfg.routing.battery_provider.clone());
        raw_names.push(cfg.default_provider.clone());
        raw_names.push(cfg.routing.offline_provider.clone());
        raw_names.extend(cfg.providers.keys().cloned());
    } else {
        raw_names.push(cfg.routing.offline_provider.clone());
        raw_names.push(cfg.default_provider.clone());
        raw_names.extend(cfg.providers.keys().cloned());
    }

    let offline_name = cfg.routing.offline_provider.trim();
    let battery_name = cfg.routing.battery_provider.trim();
    let mut seen = HashSet::new();
    let mut candidates = Vec::new();

    for raw in raw_names {
        let name = raw.trim();
        if name.is_empty() || name == primary.provider_name || !cfg.providers.contains_key(name) {
            continue;
        }
        if !seen.insert(name.to_string()) {
            continue;
        }

        let provider = cfg.get_provider(name);
        if !env.online
            && !(provider.kind == ProviderKind::Openai && is_loopback_url(&provider.base_url))
        {
            continue;
        }

        let (model_override, preferred_model_patterns) = if name == offline_name {
            (
                clean_model(&cfg.routing.offline_model)
                    .or_else(|| cfg.effective_default_model(name)),
                cfg.routing.offline_model_patterns.clone(),
            )
        } else if name == battery_name {
            (
                clean_model(&cfg.routing.battery_model)
                    .or_else(|| cfg.effective_default_model(name)),
                Vec::new(),
            )
        } else {
            (cfg.effective_default_model(name), Vec::new())
        };

        candidates.push(ProviderCandidate {
            provider_name: name.to_string(),
            model_override,
            preferred_model_patterns,
        });
    }

    candidates
}

/// Selects the first model matching `patterns` in priority order, falling back to `models.first()`.
pub fn select_preferred_model(models: &[String], patterns: &[String]) -> Option<String> {
    for pattern in patterns {
        let pat = pattern.trim().to_ascii_lowercase();
        if pat.is_empty() {
            continue;
        }
        if let Some(found) = models
            .iter()
            .find(|m| m.to_ascii_lowercase().contains(&pat))
        {
            return Some(found.clone());
        }
    }
    models.first().cloned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn sample_config() -> Config {
        Config::from_toml_str(
            r#"
            default_provider = "local"
            default_model = "qwen3-8b"

            [providers.local]
            base_url = "http://127.0.0.1:8067/v1"
            model = "auto"

            [providers.agy]
            base_url = "https://example.invalid/v1"
            model = "gemini-4-hydrogen-low"
            "#,
        )
        .unwrap()
    }

    #[test]
    fn resolve_route_offline_wins_over_battery() {
        let cfg = sample_config();
        let env = EnvState {
            online: false,
            power: PowerSource::Battery,
        };
        let decision = resolve_route(&cfg, env, "agy", Some("claude-sonnet"));
        assert_eq!(decision.rule, RoutingRule::OfflineLocal);
        assert_eq!(decision.rule.as_str(), "offline");
        assert_eq!(decision.provider_name, "local");
        assert!(decision.locked);
        assert_eq!(
            decision.preferred_model_patterns,
            cfg.routing.offline_model_patterns
        );
    }

    #[test]
    fn resolve_route_online_battery_forces_agy() {
        let cfg = sample_config();
        let env = EnvState {
            online: true,
            power: PowerSource::Battery,
        };
        let decision = resolve_route(&cfg, env, "local", Some("qwen3-8b"));
        assert_eq!(decision.rule, RoutingRule::BatteryAgy);
        assert_eq!(decision.rule.as_str(), "battery");
        assert_eq!(decision.provider_name, "agy");
        assert_eq!(
            decision.model_override.as_deref(),
            Some("gemini-4-hydrogen-low")
        );
        assert!(decision.preferred_model_patterns.is_empty());
        assert!(decision.locked);
    }

    #[test]
    fn resolve_route_online_ac_is_normal_with_fallbacks() {
        let cfg = sample_config();
        let env = EnvState {
            online: true,
            power: PowerSource::Ac,
        };

        // Empty / unknown manual provider falls back to default_provider + default_model.
        let decision_default = resolve_route(&cfg, env, "nonexistent", None);
        assert_eq!(decision_default.rule, RoutingRule::Normal);
        assert_eq!(decision_default.rule.as_str(), "normal");
        assert_eq!(decision_default.provider_name, "local");
        assert_eq!(decision_default.model_override.as_deref(), Some("qwen3-8b"));
        assert!(!decision_default.locked);

        // "auto" manual model also falls back to effective_default_model.
        let decision_auto = resolve_route(&cfg, env, "local", Some("auto"));
        assert_eq!(decision_auto.model_override.as_deref(), Some("qwen3-8b"));

        // Known manual provider + explicit manual model are honored.
        let decision_manual = resolve_route(&cfg, env, "agy", Some("custom-model"));
        assert_eq!(decision_manual.rule, RoutingRule::Normal);
        assert_eq!(decision_manual.provider_name, "agy");
        assert_eq!(
            decision_manual.model_override.as_deref(),
            Some("custom-model")
        );
        assert!(!decision_manual.locked);
    }

    #[test]
    fn resolve_route_disabled_bypasses_hard_rules() {
        let mut cfg = sample_config();
        cfg.routing.enabled = false;

        let env = EnvState {
            online: false,
            power: PowerSource::Battery,
        };
        let decision = resolve_route(&cfg, env, "agy", Some("manual-override"));
        assert_eq!(decision.rule, RoutingRule::Normal);
        assert_eq!(decision.provider_name, "agy");
        assert_eq!(decision.model_override.as_deref(), Some("manual-override"));
        assert!(!decision.locked);
    }

    #[test]
    fn select_preferred_model_respects_priority_and_fallbacks() {
        let patterns = vec!["  ".to_string(), "qwen".to_string(), "gemma".to_string()];

        let both = vec![
            "gemma-3-12b-it".to_string(),
            "Qwen2.5-14B-Instruct".to_string(),
            "llama3.2-3b".to_string(),
        ];
        assert_eq!(
            select_preferred_model(&both, &patterns).as_deref(),
            Some("Qwen2.5-14B-Instruct")
        );

        let only_gemma = vec!["llama3.2-3b".to_string(), "Gemma-3-4B".to_string()];
        assert_eq!(
            select_preferred_model(&only_gemma, &patterns).as_deref(),
            Some("Gemma-3-4B")
        );

        let none_matching = vec!["mistral-7b".to_string(), "phi-4".to_string()];
        assert_eq!(
            select_preferred_model(&none_matching, &patterns).as_deref(),
            Some("mistral-7b")
        );

        assert_eq!(select_preferred_model(&[], &patterns), None);
    }

    #[test]
    fn detect_power_source_from_dir_handles_sysfs_cases() {
        // AC online + Battery charging -> Ac
        let ac_online = tempdir().unwrap();
        fs::create_dir(ac_online.path().join("AC0")).unwrap();
        fs::write(ac_online.path().join("AC0/type"), "Mains\n").unwrap();
        fs::write(ac_online.path().join("AC0/online"), "1\n").unwrap();
        fs::create_dir(ac_online.path().join("BAT0")).unwrap();
        fs::write(ac_online.path().join("BAT0/type"), "Battery\n").unwrap();
        fs::write(ac_online.path().join("BAT0/status"), "Charging\n").unwrap();
        assert_eq!(
            detect_power_source_from_dir(ac_online.path()),
            PowerSource::Ac
        );
        assert_eq!(PowerSource::Ac.as_str(), "ac");

        // AC offline + Battery discharging -> Battery
        let ac_offline = tempdir().unwrap();
        fs::create_dir(ac_offline.path().join("AC0")).unwrap();
        fs::write(ac_offline.path().join("AC0/type"), "Mains\n").unwrap();
        fs::write(ac_offline.path().join("AC0/online"), "0\n").unwrap();
        fs::create_dir(ac_offline.path().join("BAT0")).unwrap();
        fs::write(ac_offline.path().join("BAT0/type"), "Battery\n").unwrap();
        fs::write(ac_offline.path().join("BAT0/status"), "Discharging\n").unwrap();
        assert_eq!(
            detect_power_source_from_dir(ac_offline.path()),
            PowerSource::Battery
        );
        assert_eq!(PowerSource::Battery.as_str(), "battery");

        // Battery-only discharging -> Battery
        let bat_discharging = tempdir().unwrap();
        fs::create_dir(bat_discharging.path().join("BAT0")).unwrap();
        fs::write(bat_discharging.path().join("BAT0/type"), "Battery\n").unwrap();
        fs::write(bat_discharging.path().join("BAT0/status"), "Discharging\n").unwrap();
        assert_eq!(
            detect_power_source_from_dir(bat_discharging.path()),
            PowerSource::Battery
        );

        // Battery-only full -> Ac
        let bat_full = tempdir().unwrap();
        fs::create_dir(bat_full.path().join("BAT0")).unwrap();
        fs::write(bat_full.path().join("BAT0/type"), "Battery\n").unwrap();
        fs::write(bat_full.path().join("BAT0/status"), "Full\n").unwrap();
        assert_eq!(
            detect_power_source_from_dir(bat_full.path()),
            PowerSource::Ac
        );

        // Empty / desktop / missing dir -> Unknown
        let empty = tempdir().unwrap();
        assert_eq!(
            detect_power_source_from_dir(empty.path()),
            PowerSource::Unknown
        );
        assert_eq!(
            detect_power_source_from_dir(&empty.path().join("missing")),
            PowerSource::Unknown
        );
        assert_eq!(PowerSource::Unknown.as_str(), "unknown");
    }

    #[test]
    fn parses_proc_net_ipv4_routes() {
        assert!(!has_default_ipv4_route(""));

        let header_only =
            "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n";
        assert!(!has_default_ipv4_route(header_only));

        let loopback_and_down = "\
Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT
lo\t00000000\t00000000\t0003\t0\t0\t0\t00000000\t0\t0\t0
wlan0\t00000000\t0101A8C0\t0002\t0\t0\t600\t00000000\t0\t0\t0
wlan0\t0001A8C0\t00000000\t0001\t0\t0\t600\t00FFFFFF\t0\t0\t0
";
        assert!(!has_default_ipv4_route(loopback_and_down));

        let active_default = "\
Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT
wlan0\t00000000\t0101A8C0\t0003\t0\t0\t600\t00000000\t0\t0\t0
";
        assert!(has_default_ipv4_route(active_default));
    }

    #[test]
    fn parses_proc_net_ipv6_routes() {
        assert!(!has_default_ipv6_route(""));

        let loopback_and_non_default = "\
00000000000000000000000000000000 00 00000000000000000000000000000000 00 00000000000000000000000000000000 00000100 00000000 00000000 00000003 lo
fe800000000000000000000000000000 40 00000000000000000000000000000000 00 00000000000000000000000000000000 00000100 00000000 00000000 00000001 wlan0
00000000000000000000000000000000 00 00000000000000000000000000000000 00 fe800000000000000000000000000001 00000100 00000000 00000000 00000002 wlan0
";
        assert!(!has_default_ipv6_route(loopback_and_non_default));

        let active_default = "\
00000000000000000000000000000000 00 00000000000000000000000000000000 00 fe800000000000000000000000000001 00000100 00000000 00000000 00000003 wlan0
";
        assert!(has_default_ipv6_route(active_default));
    }

    #[tokio::test]
    async fn env_probe_cache_fresh_bypasses_and_updates_cache() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();

        let cfg = RoutingConfig {
            connectivity_probe_addrs: vec![addr],
            connectivity_probe_timeout_ms: 200,
            probe_cache_ttl_secs: 60,
            ..RoutingConfig::default()
        };

        let cache = EnvProbeCache::new();
        assert!(cache.detect_with_route(&cfg, true, true).await.online);

        drop(listener);
        assert!(cache.detect_with_route(&cfg, true, true).await.online);

        assert!(!cache.detect_with_route(&cfg, false, true).await.online);
        assert!(!cache.detect_with_route(&cfg, true, true).await.online);

        assert!(!cache.detect_with_route(&cfg, true, false).await.online);
        assert!(cache.cached.lock().await.is_none());
    }

    #[test]
    fn resolve_fallback_candidates_online_ac_falls_back_to_agy() {
        let cfg = Config::from_toml_str(
            r#"
            default_provider = "local"
            default_model = "qwen3-8b"

            [providers.local]
            base_url = "http://127.0.0.1:8067/v1"
            model = "auto"

            [providers.openrouter]
            base_url = "https://openrouter.ai/api/v1"
            model = "openai/gpt-4o-mini"
            "#,
        )
        .unwrap();
        let env = EnvState {
            online: true,
            power: PowerSource::Ac,
        };
        let primary = resolve_route(&cfg, env, "local", None);
        assert_eq!(primary.provider_name, "local");

        let fallbacks = resolve_fallback_candidates(&cfg, env, &primary);
        assert_eq!(
            fallbacks,
            vec![
                ProviderCandidate {
                    provider_name: "agy".to_string(),
                    model_override: Some("gemini-4-hydrogen-low".to_string()),
                    preferred_model_patterns: Vec::new(),
                },
                ProviderCandidate {
                    provider_name: "openrouter".to_string(),
                    model_override: Some("openai/gpt-4o-mini".to_string()),
                    preferred_model_patterns: Vec::new(),
                },
            ]
        );
    }

    #[test]
    fn resolve_fallback_candidates_online_battery_falls_back_to_local() {
        let cfg = sample_config();
        let env = EnvState {
            online: true,
            power: PowerSource::Battery,
        };
        let primary = resolve_route(&cfg, env, "local", Some("qwen3-8b"));
        assert_eq!(primary.provider_name, "agy");

        let fallbacks = resolve_fallback_candidates(&cfg, env, &primary);
        assert_eq!(
            fallbacks,
            vec![ProviderCandidate {
                provider_name: "local".to_string(),
                model_override: Some("qwen3-8b".to_string()),
                preferred_model_patterns: cfg.routing.offline_model_patterns.clone(),
            }]
        );
    }

    #[test]
    fn resolve_fallback_candidates_offline_skips_remote_and_agy() {
        let cfg = Config::from_toml_str(
            r#"
            default_provider = "local"

            [providers.local]
            base_url = "http://127.0.0.1:8067/v1"

            [providers.backup_local]
            base_url = "http://localhost:11434/v1"
            model = "gemma3:4b"

            [providers.remote]
            base_url = "https://api.example.com/v1"
            model = "gpt-4o"

            [providers.agy]
            kind = "agy"
            model = "gemini-4-hydrogen-low"
            "#,
        )
        .unwrap();
        let env = EnvState {
            online: false,
            power: PowerSource::Battery,
        };
        let primary = resolve_route(&cfg, env, "local", None);
        assert_eq!(primary.provider_name, "local");

        let fallbacks = resolve_fallback_candidates(&cfg, env, &primary);
        assert_eq!(
            fallbacks,
            vec![ProviderCandidate {
                provider_name: "backup_local".to_string(),
                model_override: Some("gemma3:4b".to_string()),
                preferred_model_patterns: Vec::new(),
            }]
        );
    }

    #[test]
    fn resolve_fallback_candidates_honors_explicit_list_and_disabled_flag() {
        let mut cfg = Config::from_toml_str(
            r#"
            default_provider = "local"

            [routing]
            fallback_providers = ["local", "openrouter", "unknown", "openrouter", "agy"]

            [providers.local]
            base_url = "http://127.0.0.1:8067/v1"

            [providers.openrouter]
            base_url = "https://openrouter.ai/api/v1"
            model = "openai/gpt-4o-mini"

            [providers.agy]
            kind = "agy"
            model = "gemini-4-hydrogen-low"
            "#,
        )
        .unwrap();
        let env = EnvState {
            online: true,
            power: PowerSource::Ac,
        };
        let primary = resolve_route(&cfg, env, "local", None);
        let fallbacks = resolve_fallback_candidates(&cfg, env, &primary);
        assert_eq!(
            fallbacks
                .iter()
                .map(|c| c.provider_name.as_str())
                .collect::<Vec<_>>(),
            vec!["openrouter", "agy"]
        );

        cfg.routing.fallback_enabled = false;
        assert!(resolve_fallback_candidates(&cfg, env, &primary).is_empty());
    }
}
