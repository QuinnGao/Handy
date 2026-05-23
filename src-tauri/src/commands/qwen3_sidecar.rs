//! Tauri commands exposing the Qwen3 sidecar to the frontend.
use std::sync::Arc;

use tauri::State;

use crate::managers::qwen3_sidecar::{Qwen3SidecarManager, SidecarState};

#[tauri::command]
#[specta::specta]
pub fn get_qwen3_sidecar_state(
    manager: State<'_, Arc<Qwen3SidecarManager>>,
) -> Result<SidecarState, String> {
    Ok(manager.current_state())
}

/// Trigger sidecar install (uv sync). Runs on a background thread so the
/// async runtime isn't blocked. The frontend listens to
/// `qwen3-sidecar-state` events for progress.
#[tauri::command]
#[specta::specta]
pub async fn install_qwen3_sidecar(
    manager: State<'_, Arc<Qwen3SidecarManager>>,
) -> Result<(), String> {
    let m = manager.inner().clone();
    tokio::task::spawn_blocking(move || m.ensure_installed())
        .await
        .map_err(|e| format!("join error: {}", e))?
        .map_err(|e| e.to_string())
}

#[tauri::command]
#[specta::specta]
pub async fn stop_qwen3_sidecar(
    manager: State<'_, Arc<Qwen3SidecarManager>>,
) -> Result<(), String> {
    let m = manager.inner().clone();
    tokio::task::spawn_blocking(move || m.stop())
        .await
        .map_err(|e| format!("join error: {}", e))?
        .map_err(|e| e.to_string())
}
