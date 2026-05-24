//! Manages the Qwen3-ASR sidecar subprocess.
//!
//! Responsibilities:
//!   * Install: copy the bundled sidecar (server.py, pyproject.toml, uv.lock)
//!     from the read-only app bundle into the user data dir and run `uv sync`
//!     to create a venv with `torch + transformers + qwen-asr` pinned.
//!   * Start:   spawn `uv run uvicorn server:app --port <p>` with a free
//!     port in 8801..8810; poll `/health` until ok or 60 s timeout.
//!   * Stop:    SIGTERM then SIGKILL after 5 s grace. Wipes the PID file.
//!   * Drop:    stops the subprocess so it doesn't outlive Handy.
//!
//! `SidecarState` reflects what the user-visible UI should show. Transitions
//! happen serially under the state lock.

use std::fs;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use log::{debug, error, info, warn};
use serde::{Deserialize, Serialize};
use specta::Type;
use tauri::{AppHandle, Emitter, Manager};

use crate::audio_toolkit::Qwen3SidecarClient;

const SIDECAR_DIR_NAME: &str = "qwen3-asr-sidecar";
const VENV_DIR_NAME: &str = ".venv";
const PID_FILE_NAME: &str = "sidecar.pid";
const HEALTH_POLL_INTERVAL_MS: u64 = 200;
// uvicorn boots in <10s typically; with QWEN3_PRELOAD=0 we never wait for
// the actual model load here (that happens lazily on first transcribe).
const HEALTH_POLL_TIMEOUT_SECS: u64 = 30;
const STOP_GRACE_SECS: u64 = 5;
const PORT_RANGE_START: u16 = 8801;
const PORT_RANGE_END_EXCLUSIVE: u16 = 8811;

/// Maps Handy model IDs to the HuggingFace repo passed to the sidecar via
/// `QWEN3_ASR_MODEL`.
fn hf_repo_for_model(model_id: &str) -> Option<&'static str> {
    match model_id {
        "qwen3-asr-1.7b" => Some("Qwen/Qwen3-ASR-1.7B"),
        "qwen3-asr-0.6b" => Some("Qwen/Qwen3-ASR-0.6B"),
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Type, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SidecarState {
    NotInstalled,
    Installing { message: String },
    Idle,
    Starting { port: u16 },
    Running { port: u16, pid: u32, model_id: String },
    Failed { error: String },
}

impl SidecarState {
    #[allow(dead_code)]
    pub fn port(&self) -> Option<u16> {
        match self {
            SidecarState::Starting { port } | SidecarState::Running { port, .. } => Some(*port),
            _ => None,
        }
    }
    #[allow(dead_code)]
    pub fn is_running(&self) -> bool {
        matches!(self, SidecarState::Running { .. })
    }
}

#[derive(Debug, Clone, Serialize, Type)]
pub struct SidecarStatePayload {
    pub state: SidecarState,
}

pub struct Qwen3SidecarManager {
    app_handle: AppHandle,
    install_dir: PathBuf,
    state: Arc<RwLock<SidecarState>>,
    child: Arc<Mutex<Option<Child>>>,
    transition_lock: Arc<Mutex<()>>,
}

/// Lock a `Mutex` recovering from poison from a previous panic, matching the
/// pattern Handy uses for the transcription engine. Without this, one panic
/// inside a critical section bricks the manager for the rest of the app
/// session — the next caller hits the poisoned mutex and panics again.
fn poison_safe_lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| {
        warn!("qwen3 sidecar mutex was poisoned by a prior panic; recovering");
        p.into_inner()
    })
}

fn poison_safe_read<T>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    rw.read().unwrap_or_else(|p| {
        warn!("qwen3 sidecar rwlock was poisoned; recovering reader");
        p.into_inner()
    })
}

fn poison_safe_write<T>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    rw.write().unwrap_or_else(|p| {
        warn!("qwen3 sidecar rwlock was poisoned; recovering writer");
        p.into_inner()
    })
}

impl Qwen3SidecarManager {
    pub fn new(app_handle: &AppHandle) -> Result<Self> {
        let install_dir = resolve_install_dir(app_handle)?;
        fs::create_dir_all(&install_dir)
            .with_context(|| format!("create sidecar install dir {:?}", install_dir))?;

        let initial_state = if venv_is_installed(&install_dir) {
            SidecarState::Idle
        } else {
            SidecarState::NotInstalled
        };

        let manager = Self {
            app_handle: app_handle.clone(),
            install_dir,
            state: Arc::new(RwLock::new(initial_state)),
            child: Arc::new(Mutex::new(None)),
            transition_lock: Arc::new(Mutex::new(())),
        };

        // Best-effort: kill any orphaned sidecar from a previous Handy run.
        manager.reap_orphan_sidecar();
        Ok(manager)
    }

    #[allow(dead_code)]
    pub fn install_dir(&self) -> &Path {
        &self.install_dir
    }

    pub fn current_state(&self) -> SidecarState {
        poison_safe_read(&self.state).clone()
    }

    #[allow(dead_code)]
    pub fn current_port(&self) -> Option<u16> {
        poison_safe_read(&self.state).port()
    }

    fn set_state(&self, new: SidecarState) {
        {
            let mut s = poison_safe_write(&self.state);
            *s = new.clone();
        }
        let _ = self
            .app_handle
            .emit("qwen3-sidecar-state", SidecarStatePayload { state: new });
    }

    /// Copy bundled sidecar files (server.py / pyproject.toml / uv.lock) into
    /// the writable install dir and run `uv sync` to create the venv.
    /// Idempotent: if the venv already exists this is a no-op.
    pub fn ensure_installed(&self) -> Result<()> {
        let _guard = poison_safe_lock(&self.transition_lock);

        if venv_is_installed(&self.install_dir) {
            // Make sure state reflects reality (could be NotInstalled if
            // someone deleted the venv outside the app).
            self.set_state(SidecarState::Idle);
            return Ok(());
        }

        // Wrap the body so any error path lands the state in Failed.
        // Without this, a copy_bundled_sources error would leave state stuck
        // on "Installing" and the UI install button would stay disabled.
        let inner = || -> Result<()> {
            self.set_state(SidecarState::Installing {
                message: "Copying sidecar files…".into(),
            });
            self.copy_bundled_sources()
                .context("copy bundled sidecar sources")?;

            self.set_state(SidecarState::Installing {
                message: "Running uv sync (may take a few minutes)…".into(),
            });
            self.run_uv_sync().context("uv sync failed")?;

            self.set_state(SidecarState::Idle);
            Ok(())
        };

        match inner() {
            Ok(()) => Ok(()),
            Err(e) => {
                let msg = format!("{:#}", e);
                error!("qwen3 sidecar install failed: {}", msg);
                self.set_state(SidecarState::Failed { error: msg });
                Err(e)
            }
        }
    }

    fn copy_bundled_sources(&self) -> Result<()> {
        let resource_dir = self
            .app_handle
            .path()
            .resolve(
                format!("resources/{}", SIDECAR_DIR_NAME),
                tauri::path::BaseDirectory::Resource,
            )
            .context("resolve sidecar resource dir")?;

        debug!(
            "copying sidecar from {:?} to {:?}",
            resource_dir, self.install_dir
        );

        if !resource_dir.is_dir() {
            return Err(anyhow!(
                "bundled sidecar resource dir not found at {:?}. \
                 In dev mode, ensure src-tauri/resources/{}/ exists and Tauri \
                 has been (re)built so the resource is picked up.",
                resource_dir,
                SIDECAR_DIR_NAME
            ));
        }

        for entry in fs::read_dir(&resource_dir)
            .with_context(|| format!("read resource dir {:?}", resource_dir))?
        {
            let entry = entry?;
            let from = entry.path();
            let file_name = match from.file_name().and_then(|n| n.to_str()) {
                Some(n) => n.to_string(),
                None => continue,
            };
            // Don't copy a previously synced venv or transient junk.
            if file_name == ".venv" || file_name.starts_with('.') {
                continue;
            }
            let to = self.install_dir.join(&file_name);
            if from.is_dir() {
                copy_dir_recursive(&from, &to)?;
            } else {
                fs::copy(&from, &to)
                    .with_context(|| format!("copy {:?} -> {:?}", from, to))?;
            }
        }
        Ok(())
    }

    fn run_uv_sync(&self) -> Result<()> {
        let uv = find_uv()?;
        info!("running `{} sync` in {:?}", uv.display(), self.install_dir);
        let mut child = Command::new(&uv)
            .arg("sync")
            .current_dir(&self.install_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("spawn `{} sync`", uv.display()))?;

        // Stream stdout/stderr into the log so users see what's happening.
        if let Some(stdout) = child.stdout.take() {
            let reader = BufReader::new(stdout);
            thread::spawn(move || {
                for line in reader.lines().map_while(Result::ok) {
                    info!("[uv-sync] {}", line);
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let app = self.app_handle.clone();
            let reader = BufReader::new(stderr);
            thread::spawn(move || {
                for line in reader.lines().map_while(Result::ok) {
                    info!("[uv-sync] {}", line);
                    let _ = app.emit(
                        "qwen3-sidecar-install-progress",
                        serde_json::json!({ "line": line }),
                    );
                }
            });
        }

        let status = child.wait().context("wait on uv sync")?;
        if !status.success() {
            return Err(anyhow!("`uv sync` exited with {}", status));
        }
        Ok(())
    }

    /// Start the sidecar with the given model id. Reuses a running process
    /// if one is already serving the same model.
    pub fn start(&self, model_id: &str) -> Result<u16> {
        let _guard = poison_safe_lock(&self.transition_lock);

        let hf_model = hf_repo_for_model(model_id)
            .ok_or_else(|| anyhow!("unknown qwen3 model id: {}", model_id))?;

        // Reuse if already running with the right model.
        {
            let state = poison_safe_read(&self.state);
            if let SidecarState::Running {
                port,
                model_id: m, ..
            } = &*state
            {
                if m == model_id {
                    debug!("sidecar already running for {}, reusing", model_id);
                    return Ok(*port);
                }
            }
        }

        // Kill any existing process before launching a new one.
        self.stop_inner().ok();

        if !venv_is_installed(&self.install_dir) {
            return Err(anyhow!(
                "qwen3 sidecar not installed yet; call ensure_installed first"
            ));
        }

        let port = pick_free_port_in_range(PORT_RANGE_START, PORT_RANGE_END_EXCLUSIVE)?;
        self.set_state(SidecarState::Starting { port });
        info!(
            "starting qwen3 sidecar: model={} port={} dir={:?}",
            hf_model, port, self.install_dir
        );

        let uv = find_uv()?;
        let mut cmd = Command::new(&uv);
        cmd.arg("run")
            .arg("--frozen")
            .arg("uvicorn")
            .arg("server:app")
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--log-level")
            .arg("info")
            .arg("--no-access-log")
            .current_dir(&self.install_dir)
            .env("QWEN3_ASR_MODEL", hf_model)
            // Lazy-load on first transcribe instead of blocking startup.
            // With QWEN3_PRELOAD=1, /health would not respond at all until
            // the ~3.5 GB weight download completed (5+ min first time),
            // and `wait_for_health` would time out leaving the engine
            // stuck "loading" forever from the UI's point of view.
            .env("QWEN3_PRELOAD", "0")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().with_context(|| {
            format!("spawn uvicorn for qwen3 sidecar via `{}`", uv.display())
        })?;

        let pid = child.id();
        write_pid_file(&self.install_dir, pid).ok();

        // Pipe stdout/stderr into the log for diagnostics.
        if let Some(stdout) = child.stdout.take() {
            let reader = BufReader::new(stdout);
            thread::spawn(move || {
                for line in reader.lines().map_while(Result::ok) {
                    info!("[qwen3-sidecar] {}", line);
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let reader = BufReader::new(stderr);
            thread::spawn(move || {
                for line in reader.lines().map_while(Result::ok) {
                    info!("[qwen3-sidecar] {}", line);
                }
            });
        }

        *poison_safe_lock(&self.child) = Some(child);

        match self.wait_for_health(port) {
            Ok(()) => {
                self.set_state(SidecarState::Running {
                    port,
                    pid,
                    model_id: model_id.to_string(),
                });
                Ok(port)
            }
            Err(e) => {
                error!("sidecar failed to become healthy: {}", e);
                self.stop_inner().ok();
                self.set_state(SidecarState::Failed {
                    error: format!("sidecar health check failed: {}", e),
                });
                Err(e)
            }
        }
    }

    fn wait_for_health(&self, port: u16) -> Result<()> {
        let client = Qwen3SidecarClient::new(port);
        let deadline = Instant::now() + Duration::from_secs(HEALTH_POLL_TIMEOUT_SECS);
        loop {
            if let Ok(h) = client.health() {
                if h.ok {
                    info!("sidecar healthy: device={} model={}", h.device, h.model);
                    return Ok(());
                }
            }
            if Instant::now() >= deadline {
                return Err(anyhow!(
                    "sidecar did not become healthy within {} s",
                    HEALTH_POLL_TIMEOUT_SECS
                ));
            }
            // Bail early if the child has already exited.
            {
                let mut guard = poison_safe_lock(&self.child);
                if let Some(child) = guard.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        return Err(anyhow!(
                            "sidecar process exited prematurely with {}",
                            status
                        ));
                    }
                }
            }
            thread::sleep(Duration::from_millis(HEALTH_POLL_INTERVAL_MS));
        }
    }

    pub fn stop(&self) -> Result<()> {
        let _guard = poison_safe_lock(&self.transition_lock);
        self.stop_inner()?;
        self.set_state(SidecarState::Idle);
        Ok(())
    }

    fn stop_inner(&self) -> Result<()> {
        let mut guard = poison_safe_lock(&self.child);
        if let Some(mut child) = guard.take() {
            let pid = child.id();
            info!("stopping qwen3 sidecar pid={}", pid);
            // Best-effort graceful shutdown.
            let killed = kill_gracefully(&mut child, Duration::from_secs(STOP_GRACE_SECS));
            match killed {
                Ok(()) => debug!("sidecar exited cleanly"),
                Err(e) => warn!("could not stop sidecar cleanly: {}", e),
            }
        }
        let _ = fs::remove_file(self.install_dir.join(PID_FILE_NAME));
        Ok(())
    }

    /// Kill a stale sidecar from a previous Handy run (matching the pid file).
    fn reap_orphan_sidecar(&self) {
        let pid_path = self.install_dir.join(PID_FILE_NAME);
        let pid: u32 = match fs::read_to_string(&pid_path).ok().and_then(|s| s.trim().parse().ok()) {
            Some(p) => p,
            None => return,
        };
        debug!("found orphan sidecar pid {}, attempting kill", pid);
        #[cfg(unix)]
        unsafe {
            // SAFETY: libc::kill with a possibly-stale pid is safe — at
            // worst it errors with ESRCH.
            libc::kill(pid as i32, libc::SIGTERM);
        }
        let _ = fs::remove_file(&pid_path);
    }
}

impl Drop for Qwen3SidecarManager {
    fn drop(&mut self) {
        if Arc::strong_count(&self.child) > 1 {
            return;
        }
        let _ = self.stop_inner();
    }
}

fn resolve_install_dir(app: &AppHandle) -> Result<PathBuf> {
    let base = app
        .path()
        .app_data_dir()
        .context("resolve app data dir")?;
    Ok(base.join("sidecar"))
}

fn venv_is_installed(install_dir: &Path) -> bool {
    let venv = install_dir.join(VENV_DIR_NAME);
    let pyproject = install_dir.join("pyproject.toml");
    let uv_lock = install_dir.join("uv.lock");
    let server = install_dir.join("server.py");
    venv.is_dir() && pyproject.is_file() && uv_lock.is_file() && server.is_file()
}

fn find_uv() -> Result<PathBuf> {
    if let Ok(p) = which::which("uv") {
        return Ok(p);
    }
    // Common Homebrew locations on Apple Silicon and Intel.
    for candidate in [
        "/opt/homebrew/bin/uv",
        "/usr/local/bin/uv",
        "/usr/bin/uv",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(anyhow!(
        "`uv` not found on PATH or common locations; install via `brew install uv` or https://astral.sh/uv"
    ))
}

fn pick_free_port_in_range(start: u16, end_exclusive: u16) -> Result<u16> {
    for port in start..end_exclusive {
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Ok(port);
        }
    }
    Err(anyhow!(
        "no free port found in {}..{}",
        start,
        end_exclusive
    ))
}

fn write_pid_file(install_dir: &Path, pid: u32) -> Result<()> {
    let path = install_dir.join(PID_FILE_NAME);
    fs::write(&path, pid.to_string())
        .with_context(|| format!("write pid file {:?}", path))?;
    Ok(())
}

fn copy_dir_recursive(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let src = entry.path();
        let dst = to.join(entry.file_name());
        if src.is_dir() {
            copy_dir_recursive(&src, &dst)?;
        } else {
            fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

fn kill_gracefully(child: &mut Child, grace: Duration) -> Result<()> {
    #[cfg(unix)]
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill();
    }

    let deadline = Instant::now() + grace;
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) => return Ok(()),
            Ok(None) => thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(anyhow!("try_wait: {}", e)),
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn venv_check_requires_all_files() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path();
        assert!(!venv_is_installed(path));

        fs::create_dir_all(path.join(VENV_DIR_NAME)).unwrap();
        assert!(!venv_is_installed(path));
        fs::write(path.join("pyproject.toml"), "x").unwrap();
        fs::write(path.join("uv.lock"), "x").unwrap();
        fs::write(path.join("server.py"), "x").unwrap();
        assert!(venv_is_installed(path));
    }

    #[test]
    fn port_picker_returns_a_port_in_range() {
        let p = pick_free_port_in_range(40_000, 40_010).expect("free port");
        assert!((40_000..40_010).contains(&p));
    }

    #[test]
    fn state_serializes_to_tagged_json() {
        let s = SidecarState::Running {
            port: 8801,
            pid: 99,
            model_id: "qwen3-asr-1.7b".into(),
        };
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["kind"], "running");
        assert_eq!(v["port"], 8801);
        assert_eq!(v["model_id"], "qwen3-asr-1.7b");
    }

    #[test]
    fn hf_repo_lookup() {
        assert_eq!(hf_repo_for_model("qwen3-asr-1.7b"), Some("Qwen/Qwen3-ASR-1.7B"));
        assert_eq!(hf_repo_for_model("qwen3-asr-0.6b"), Some("Qwen/Qwen3-ASR-0.6B"));
        assert!(hf_repo_for_model("medium").is_none());
    }

    #[test]
    fn copy_bundled_sources_skips_venv_and_dotfiles() {
        let tmp_src = tempfile::tempdir().unwrap();
        let tmp_dst = tempfile::tempdir().unwrap();
        fs::create_dir_all(tmp_src.path().join(".venv")).unwrap();
        fs::write(tmp_src.path().join(".venv/marker"), "x").unwrap();
        fs::write(tmp_src.path().join("server.py"), "print('x')").unwrap();
        fs::write(tmp_src.path().join(".gitignore"), "junk").unwrap();
        fs::write(tmp_src.path().join("pyproject.toml"), "[x]").unwrap();

        // Replicate the filtering logic locally (private fn would require
        // an AppHandle to test end-to-end).
        for entry in fs::read_dir(tmp_src.path()).unwrap() {
            let entry = entry.unwrap();
            let from = entry.path();
            let name = from.file_name().unwrap().to_string_lossy().to_string();
            if name == ".venv" || name.starts_with('.') {
                continue;
            }
            let to = tmp_dst.path().join(&name);
            if from.is_dir() {
                copy_dir_recursive(&from, &to).unwrap();
            } else {
                fs::copy(&from, &to).unwrap();
            }
        }

        assert!(tmp_dst.path().join("server.py").exists());
        assert!(tmp_dst.path().join("pyproject.toml").exists());
        assert!(!tmp_dst.path().join(".venv").exists());
        assert!(!tmp_dst.path().join(".gitignore").exists());
    }
}
