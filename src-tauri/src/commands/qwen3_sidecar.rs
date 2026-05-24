//! Tauri commands exposing the Qwen3 sidecar to the frontend.
use std::sync::Arc;

use tauri::State;

use crate::managers::model::ModelManager;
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
/// `qwen3-sidecar-state` events for progress, then `models-refreshed`
/// once `is_downloaded` flips for the Qwen3 entries.
#[tauri::command]
#[specta::specta]
pub async fn install_qwen3_sidecar(
    manager: State<'_, Arc<Qwen3SidecarManager>>,
    model_manager: State<'_, Arc<ModelManager>>,
) -> Result<(), String> {
    let sidecar = manager.inner().clone();
    let models = model_manager.inner().clone();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        sidecar.ensure_installed().map_err(|e| e.to_string())?;
        // Flip the two Qwen3 model entries to is_downloaded=true so the
        // frontend's model picker (and switch_active_model's gating check)
        // see the change immediately.
        models
            .refresh_download_status()
            .map_err(|e| e.to_string())?;
        Ok(())
    })
    .await
    .map_err(|e| format!("join error: {}", e))?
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
