use anyhow::{bail, Context, Result};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum, Default)]
#[serde(rename_all = "snake_case")]
pub enum TriggerMode {
    #[default]
    Query,
    Dictate,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum IpcCommand {
    Press { mode: TriggerMode },
    Release,
    Toggle { mode: TriggerMode },
    Prompt,
    Dictate,
    Cancel,
    Status,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum IpcResponse {
    Ok {
        phase: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
    Error {
        message: String,
    },
}

pub fn send_command(socket_path: &Path, cmd: &IpcCommand) -> Result<IpcResponse> {
    let mut stream = UnixStream::connect(socket_path).with_context(|| {
        format!(
            "could not connect to denrei daemon at {} (is `denrei daemon` running?)",
            socket_path.display()
        )
    })?;
    let read_timeout = if matches!(cmd, IpcCommand::Status) {
        Duration::from_secs(5)
    } else {
        Duration::from_secs(2)
    };
    stream.set_read_timeout(Some(read_timeout))?;
    stream.set_write_timeout(Some(Duration::from_secs(1)))?;

    let mut payload = serde_json::to_string(cmd)?;
    payload.push('\n');
    stream.write_all(payload.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    if line.trim().is_empty() {
        bail!("empty response from denrei daemon");
    }
    let resp: IpcResponse =
        serde_json::from_str(&line).context("invalid JSON response from denrei daemon")?;
    Ok(resp)
}

pub fn bind_listener(socket_path: &Path) -> Result<UnixListener> {
    if socket_path.exists() {
        // Probe if another daemon instance is actively serving
        if send_command(socket_path, &IpcCommand::Status).is_ok() {
            bail!(
                "another denrei daemon is already running on {}",
                socket_path.display()
            );
        }
        let _ = fs::remove_file(socket_path);
    }
    if let Some(parent) = socket_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let listener = UnixListener::bind(socket_path)
        .with_context(|| format!("failed binding Unix socket {}", socket_path.display()))?;
    listener.set_nonblocking(true)?;
    Ok(listener)
}

pub fn read_client_command(stream: &mut UnixStream) -> Result<IpcCommand> {
    stream.set_read_timeout(Some(Duration::from_millis(250)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let cmd: IpcCommand = serde_json::from_str(line.trim()).context("malformed IPC command")?;
    Ok(cmd)
}

pub fn write_client_response(stream: &mut UnixStream, resp: &IpcResponse) -> Result<()> {
    stream.set_write_timeout(Some(Duration::from_millis(250)))?;
    let mut payload = serde_json::to_string(resp)?;
    payload.push('\n');
    stream.write_all(payload.as_bytes())?;
    stream.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipc_roundtrip_over_unix_socket() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("test.sock");
        let listener = bind_listener(&sock).unwrap();

        let client_sock = sock.clone();
        let handle = std::thread::spawn(move || {
            send_command(
                &client_sock,
                &IpcCommand::Press {
                    mode: TriggerMode::Dictate,
                },
            )
            .unwrap()
        });

        let mut stream = loop {
            match listener.accept() {
                Ok((s, _)) => break s,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("accept failed: {e}"),
            }
        };
        stream.set_nonblocking(false).unwrap();
        let cmd = read_client_command(&mut stream).unwrap();
        assert_eq!(
            cmd,
            IpcCommand::Press {
                mode: TriggerMode::Dictate
            }
        );
        write_client_response(
            &mut stream,
            &IpcResponse::Ok {
                phase: "pending_press".to_string(),
                message: None,
            },
        )
        .unwrap();

        let resp = handle.join().unwrap();
        assert_eq!(
            resp,
            IpcResponse::Ok {
                phase: "pending_press".to_string(),
                message: None
            }
        );
    }
}
