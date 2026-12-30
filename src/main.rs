use anyhow::Result;
use clap::{Parser, Subcommand};
use denrei::config::{self, Config, ThemePalette};
use denrei::ipc::{self, IpcCommand, IpcResponse, TriggerMode};

#[derive(Debug, Parser)]
#[command(
    name = "denrei",
    version,
    about = "Fast Wayland layer-shell AI button daemon (hold-to-dictate, tap-to-prompt, raw dictation)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the background Wayland layer-shell & IPC daemon
    Daemon,
    /// Send a low-latency control event to the running daemon (<1ms, for compositor keybinds)
    Ctl {
        #[command(subcommand)]
        action: CtlAction,
    },
    /// Manage local offline Whisper GGML speech-to-text models
    Model {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// Generate ~/.config/denrei/noctalia.toml.tmpl and render ~/.config/denrei/theme.toml
    InitTheme,
}

#[derive(Debug, Subcommand)]
enum CtlAction {
    /// Key press trigger (starts pre-roll capture & hold-vs-tap timer)
    Press {
        #[arg(long, value_enum, default_value_t = TriggerMode::Query)]
        mode: TriggerMode,
    },
    /// Key release trigger (opens prompt bar on short tap, or transcribes on hold)
    Release,
    /// Toggle overlay or hands-free dictation
    Toggle {
        #[arg(long, value_enum, default_value_t = TriggerMode::Query)]
        mode: TriggerMode,
    },
    /// Immediately open the tap-to-type prompt bar
    Prompt,
    /// Immediately start hands-free raw dictation
    Dictate,
    /// Cancel active stream, recording, or dismiss overlay
    Cancel,
    /// Query current daemon state
    Status,
}

#[derive(Debug, Subcommand)]
enum ModelAction {
    /// List available Whisper GGML models and their local installation status
    List,
    /// Download a Whisper GGML model (defaults to configured stt.model, e.g. base.en)
    Download {
        /// Model name (tiny.en, base.en, base, small.en, small, large-v3-turbo-q5_0)
        name: Option<String>,
    },
    /// Print expected file path for a model
    Path { name: Option<String> },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Ctl { action } => run_ctl(action),
        Commands::Daemon => run_daemon_cmd(),
        Commands::Model { action } => run_model_cmd(action),
        Commands::InitTheme => {
            let _ = Config::write_default_if_missing()?;
            let theme_path = config::init_theme_files()?;
            println!("Generated Noctalia theme file: {}", theme_path.display());
            println!(
                "Template written to: {}",
                config::noctalia_template_path().display()
            );
            Ok(())
        }
    }
}

fn run_ctl(action: CtlAction) -> Result<()> {
    let cmd = match action {
        CtlAction::Press { mode } => IpcCommand::Press { mode },
        CtlAction::Release => IpcCommand::Release,
        CtlAction::Toggle { mode } => IpcCommand::Toggle { mode },
        CtlAction::Prompt => IpcCommand::Prompt,
        CtlAction::Dictate => IpcCommand::Dictate,
        CtlAction::Cancel => IpcCommand::Cancel,
        CtlAction::Status => IpcCommand::Status,
    };

    let sock = config::runtime_socket_path();
    let is_status = matches!(cmd, IpcCommand::Status);
    let resp = ipc::send_command(&sock, &cmd)?;

    match resp {
        IpcResponse::Ok { phase, message } => {
            if is_status {
                if let Some(msg) = message {
                    println!("phase={phase} ({msg})");
                } else {
                    println!("phase={phase}");
                }
            }
            Ok(())
        }
        IpcResponse::Error { message } => {
            anyhow::bail!("daemon error: {message}");
        }
    }
}

fn run_daemon_cmd() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("denrei=info")),
        )
        .init();

    // Defense in depth: ensure DRI_PRIME cannot cause any child library to wake the dGPU
    std::env::remove_var("DRI_PRIME");

    let _ = Config::write_default_if_missing()?;
    if !config::theme_file_path().exists() {
        let _ = config::init_theme_files();
    }

    let cfg = Config::load()?;
    let theme = ThemePalette::load();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;

    denrei::ui::run_daemon(cfg, theme, rt.handle().clone())
}

fn run_model_cmd(action: ModelAction) -> Result<()> {
    let cfg = Config::load().unwrap_or_default();
    match action {
        ModelAction::List => {
            println!(
                "{:<22} {:<10} {:<11} {}",
                "MODEL", "SIZE", "STATUS", "DESCRIPTION"
            );
            for (info, path, installed) in denrei::stt::list_models() {
                let status = if installed { "installed" } else { "available" };
                let active = if info.name == cfg.stt.model { "*" } else { " " };
                println!(
                    "{}{:<21} {:<10} {:<11} {} ({})",
                    active,
                    info.name,
                    info.size_hint,
                    status,
                    info.description,
                    path.display()
                );
            }
            Ok(())
        }
        ModelAction::Download { name } => {
            let model_name = name.unwrap_or(cfg.stt.model);
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            let path = rt.block_on(denrei::stt::download_model(&model_name))?;
            println!("Downloaded Whisper model to {}", path.display());
            Ok(())
        }
        ModelAction::Path { name } => {
            let model_name = name.unwrap_or(cfg.stt.model);
            println!("{}", config::model_file_path(&model_name).display());
            Ok(())
        }
    }
}
