//! CLI flag & environment variable parsing with fail-closed validation.
//!
//! Preserves 100% flag and environment-variable compatibility with `janght-spark`,
//! `janght-rtxpro`, and existing user scripts.

use std::net::SocketAddr;
use std::path::Path;

pub const MAX_SLOTS_CAP: u32 = 64;
pub const GLP_ALPHA_MAX: f32 = 8.0;

#[derive(Clone, Debug)]
pub struct ServeCli {
    pub lib_path: String,
    pub bind_addr: String,
    pub rank: u32,
    pub world_size: u32,
    pub pack_path: Option<String>,
    pub peers: Option<String>,
    pub verbs: Option<String>,
    pub tokenizer: Option<String>,
    pub max_slots: u32,
    pub glp_path: Option<String>,
    pub glp_alpha: Option<f32>,
    pub enable_vision: bool,
    pub vision_pack_path: Option<String>,
    pub worker_mode: bool,
    pub allow_scaffold: bool,
    pub allow_remote_bind: bool,
    pub api_key: Option<String>,
    pub model_name: Option<String>,
}

pub fn default_lib_path() -> String {
    let fname = if cfg!(target_os = "macos") {
        "libjanght_mock.dylib"
    } else {
        "libjanght_mock.so"
    };
    let primary = format!("../build/{fname}");
    if Path::new(&primary).exists() {
        return primary;
    }
    let alt = format!("target/build/{fname}");
    if Path::new(&alt).exists() {
        return alt;
    }
    primary
}

pub fn env_u32_first(names: &[&str], default: u32) -> u32 {
    for name in names {
        if let Ok(v) = std::env::var(name) {
            if let Ok(parsed) = v.trim().parse::<u32>() {
                return parsed;
            }
        }
    }
    default
}

pub fn env_trimmed(names: &[&str]) -> Option<String> {
    for name in names {
        if let Ok(v) = std::env::var(name) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

pub fn resolve_api_key(cli_key: Option<&str>) -> Option<String> {
    if let Some(k) = cli_key {
        let t = k.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    env_trimmed(&["JANGHT_API_KEY", "DS41_API_KEY"])
}

pub fn resolve_served_model_name(cli_name: Option<&str>, route_default: &str) -> String {
    if let Some(m) = cli_name {
        let t = m.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    if let Some(m) = env_trimmed(&["JANGHT_SERVED_MODEL_NAME", "DS41_SERVED_MODEL_NAME"]) {
        return m;
    }
    route_default.to_string()
}

pub fn parse_max_slots_str(raw: &str) -> Result<u32, String> {
    let trimmed = raw.trim();
    let v: u32 = trimmed
        .parse()
        .map_err(|_| format!("invalid --max-slots / DS41_MAX_SLOTS value '{raw}' (expected 1..={MAX_SLOTS_CAP})"))?;
    if v == 0 || v > MAX_SLOTS_CAP {
        return Err(format!(
            "invalid --max-slots / DS41_MAX_SLOTS value {v} (must be in 1..={MAX_SLOTS_CAP})"
        ));
    }
    Ok(v)
}

pub fn parse_tok_threads_str(raw: Option<&str>, avail_cpus: usize) -> usize {
    let default_threads = avail_cpus.clamp(1, 6);
    let Some(s) = raw else {
        return default_threads;
    };
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("auto") {
        return default_threads;
    }
    if t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false") || t == "0" || t == "1" {
        return 1;
    }
    match t.parse::<usize>() {
        Ok(n) if n > 0 => n.clamp(1, 32),
        _ => default_threads,
    }
}

pub fn parse_driver_coalesce_us(primary: Option<&str>, fallback: Option<&str>, max_slots: u32) -> u64 {
    for cand in [primary, fallback] {
        if let Some(s) = cand {
            if let Ok(v) = s.trim().parse::<u64>() {
                return v;
            }
        }
    }
    if max_slots <= 1 {
        0
    } else {
        1000
    }
}

pub fn parse_driver_burst_cap_us(raw: Option<&str>) -> u64 {
    if let Some(s) = raw {
        if let Ok(v) = s.trim().parse::<u64>() {
            return v;
        }
    }
    5000
}

pub fn is_loopback_bind(addr: &str) -> bool {
    let trimmed = addr.trim();
    if let Ok(sa) = trimmed.parse::<SocketAddr>() {
        return sa.ip().is_loopback();
    }
    if let Some((host, port_str)) = trimmed.rsplit_once(':') {
        if host.eq_ignore_ascii_case("localhost") && port_str.parse::<u16>().is_ok() {
            return true;
        }
    }
    false
}

pub fn validate_bind_addr(bind_addr: &str, allow_remote: bool) -> Result<(), String> {
    if !allow_remote && !is_loopback_bind(bind_addr) {
        return Err(format!(
            "refusing non-loopback --bind '{bind_addr}' without --allow-remote-bind"
        ));
    }
    Ok(())
}

pub fn parse_cli_args(args: &[String], env_max_slots: Option<&str>) -> Result<ServeCli, String> {
    let mut cfg = ServeCli {
        lib_path: default_lib_path(),
        bind_addr: "127.0.0.1:18899".to_string(),
        rank: 0,
        world_size: 4,
        pack_path: None,
        peers: None,
        verbs: None,
        tokenizer: None,
        max_slots: MAX_SLOTS_CAP,
        glp_path: None,
        glp_alpha: None,
        enable_vision: false,
        vision_pack_path: None,
        worker_mode: false,
        allow_scaffold: false,
        allow_remote_bind: false,
        api_key: None,
        model_name: None,
    };

    let mut cli_max_slots: Option<String> = None;
    let mut seen_glp = false;
    let mut seen_glp_alpha = false;
    let mut seen_vision_pack = false;

    let mut i = 1usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "--worker" => {
                cfg.worker_mode = true;
                i += 1;
                continue;
            }
            "--allow-scaffold" => {
                cfg.allow_scaffold = true;
                i += 1;
                continue;
            }
            "--allow-remote-bind" => {
                cfg.allow_remote_bind = true;
                i += 1;
                continue;
            }
            "--vision" => {
                cfg.enable_vision = true;
                i += 1;
                continue;
            }
            _ => {}
        }

        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v.to_string())),
            None => (arg.as_str(), None),
        };

        let mut take_val = || -> Result<String, String> {
            if let Some(v) = inline_val.clone() {
                Ok(v)
            } else if i + 1 < args.len() {
                i += 1;
                Ok(args[i].clone())
            } else {
                Err(format!("missing value for {flag}"))
            }
        };

        match flag {
            "--lib" => cfg.lib_path = take_val()?,
            "--bind" => cfg.bind_addr = take_val()?,
            "--rank" => {
                let raw = take_val()?;
                cfg.rank = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --rank '{raw}'"))?;
            }
            "--world-size" => {
                let raw = take_val()?;
                cfg.world_size = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --world-size '{raw}'"))?;
            }
            "--pack" => cfg.pack_path = Some(take_val()?),
            "--peers" => cfg.peers = Some(take_val()?),
            "--verbs" => cfg.verbs = Some(take_val()?),
            "--tokenizer" => cfg.tokenizer = Some(take_val()?),
            "--max-slots" => cli_max_slots = Some(take_val()?),
            "--api-key" => {
                let v = take_val()?;
                let t = v.trim();
                if !t.is_empty() {
                    cfg.api_key = Some(t.to_string());
                }
            }
            "--model-name" => {
                let v = take_val()?;
                let t = v.trim();
                if !t.is_empty() {
                    cfg.model_name = Some(t.to_string());
                }
            }
            "--vision-pack" => {
                if seen_vision_pack {
                    return Err("duplicate --vision-pack flag".to_string());
                }
                let v = take_val()?;
                if v.is_empty() || v.starts_with("--") {
                    return Err(format!("invalid --vision-pack path '{v}'"));
                }
                seen_vision_pack = true;
                cfg.vision_pack_path = Some(v);
                cfg.enable_vision = true;
            }
            "--glp" => {
                if seen_glp {
                    return Err("duplicate --glp flag".to_string());
                }
                let v = take_val()?;
                if v.is_empty() || v.starts_with("--") {
                    return Err(format!("invalid --glp path '{v}'"));
                }
                seen_glp = true;
                cfg.glp_path = Some(v);
            }
            "--glp-alpha" => {
                if seen_glp_alpha {
                    return Err("duplicate --glp-alpha flag".to_string());
                }
                let raw = take_val()?;
                let val: f32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --glp-alpha '{raw}'"))?;
                if !val.is_finite() || !(0.0..=GLP_ALPHA_MAX).contains(&val) {
                    return Err(format!(
                        "--glp-alpha must be finite in [0.0, {GLP_ALPHA_MAX}], got '{raw}'"
                    ));
                }
                let canonical = if val == 0.0 { 0.0 } else { val };
                seen_glp_alpha = true;
                cfg.glp_alpha = Some(canonical);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }

        i += 1;
    }

    if cfg.world_size == 0 {
        return Err("--world-size must be >= 1".to_string());
    }
    if cfg.rank >= cfg.world_size {
        return Err(format!(
            "--rank ({}) must be < --world-size ({})",
            cfg.rank, cfg.world_size
        ));
    }
    if cfg.rank != 0 {
        cfg.worker_mode = true;
    }
    if cfg.glp_alpha.is_some() && cfg.glp_path.is_none() {
        return Err("--glp-alpha requires --glp".to_string());
    }
    if cfg.lib_path.as_bytes().contains(&0) {
        return Err("--lib path contains interior NUL byte".to_string());
    }

    if let Some(raw) = cli_max_slots.as_deref().or(env_max_slots) {
        cfg.max_slots = parse_max_slots_str(raw)?;
    }

    if !cfg.worker_mode {
        validate_bind_addr(&cfg.bind_addr, cfg.allow_remote_bind)?;
        // A pack needs its real vocabulary. Byte IDs are only for scaffold tests.
        if !cfg.allow_scaffold && cfg.tokenizer.is_none() {
            if let Some(pack) = &cfg.pack_path {
                let path = Path::new(pack).with_file_name("tokenizer.json");
                if !path.is_file() {
                    return Err("no tokenizer.json beside --pack, supply --tokenizer".to_string());
                }
                cfg.tokenizer = Some(path.to_string_lossy().into_owned());
            }
        }
    }

    Ok(cfg)
}

pub fn parse_cli_from_env() -> Result<ServeCli, String> {
    let args: Vec<String> = std::env::args().collect();
    let env_slots = std::env::var("JANGHT_MAX_SLOTS")
        .ok()
        .or_else(|| std::env::var("DS41_MAX_SLOTS").ok());
    parse_cli_args(&args, env_slots.as_deref())
}
