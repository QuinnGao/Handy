import React, { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

/**
 * Mirrors the Rust `SidecarState` enum. Tagged via `#[serde(tag = "kind",
 * rename_all = "snake_case")]` in `src-tauri/src/managers/qwen3_sidecar.rs`.
 *
 * We don't rely on the auto-generated `bindings.ts` here because the new
 * commands only land in that file after `bun run tauri dev` regenerates it;
 * the inline type lets this component compile against a fresh checkout.
 */
type SidecarState =
  | { kind: "not_installed" }
  | { kind: "installing"; message: string }
  | { kind: "idle" }
  | { kind: "starting"; port: number }
  | { kind: "running"; port: number; pid: number; model_id: string }
  | { kind: "failed"; error: string };

type SidecarStatePayload = { state: SidecarState };

export const Qwen3SidecarStatus: React.FC = () => {
  const { t } = useTranslation();
  const [state, setState] = useState<SidecarState>({ kind: "not_installed" });
  const [busy, setBusy] = useState(false);
  const [installLog, setInstallLog] = useState<string[]>([]);

  const refresh = useCallback(async () => {
    try {
      const s = await invoke<SidecarState>("get_qwen3_sidecar_state");
      setState(s);
    } catch (e) {
      // command may be missing if bindings haven't regenerated yet — that's
      // fine, state stays as not_installed
      console.warn("get_qwen3_sidecar_state unavailable:", e);
    }
  }, []);

  useEffect(() => {
    refresh();
    const stateUnsub = listen<SidecarStatePayload>(
      "qwen3-sidecar-state",
      (e) => setState(e.payload.state),
    );
    const progressUnsub = listen<{ line: string }>(
      "qwen3-sidecar-install-progress",
      (e) =>
        setInstallLog((prev) => [...prev.slice(-19), e.payload.line]),
    );
    return () => {
      stateUnsub.then((u) => u());
      progressUnsub.then((u) => u());
    };
  }, [refresh]);

  const install = useCallback(async () => {
    setBusy(true);
    setInstallLog([]);
    try {
      await invoke("install_qwen3_sidecar");
    } catch (e) {
      console.error("install_qwen3_sidecar failed:", e);
    } finally {
      setBusy(false);
      refresh();
    }
  }, [refresh]);

  const stop = useCallback(async () => {
    setBusy(true);
    try {
      await invoke("stop_qwen3_sidecar");
    } catch (e) {
      console.error("stop_qwen3_sidecar failed:", e);
    } finally {
      setBusy(false);
      refresh();
    }
  }, [refresh]);

  const renderStatus = () => {
    switch (state.kind) {
      case "not_installed":
        return t("settings.qwen3.notInstalled", "Not installed");
      case "installing":
        return `${t("settings.qwen3.installing", "Installing")} — ${state.message}`;
      case "idle":
        return t("settings.qwen3.idle", "Installed (not running)");
      case "starting":
        return `${t("settings.qwen3.starting", "Starting on port")} ${state.port}…`;
      case "running":
        return `${t("settings.qwen3.running", "Running")} · :${state.port} · ${state.model_id} · pid ${state.pid}`;
      case "failed":
        return `${t("settings.qwen3.failed", "Failed")} — ${state.error}`;
    }
  };

  const canInstall =
    state.kind === "not_installed" || state.kind === "failed";
  const canStop =
    state.kind === "running" || state.kind === "starting";

  return (
    <div className="flex flex-col gap-2 p-4 rounded-lg border border-slate-200 dark:border-slate-700">
      <div className="flex items-center justify-between">
        <div>
          <div className="font-medium">
            {t("settings.qwen3.title", "Qwen3-ASR sidecar")}
          </div>
          <div className="text-xs opacity-70">
            {t(
              "settings.qwen3.subtitle",
              "Local Python service for Qwen3-ASR (Mandarin + dialects + 30 languages)",
            )}
          </div>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            disabled={!canInstall || busy}
            onClick={install}
            className="px-3 py-1.5 rounded bg-blue-600 text-white disabled:opacity-40"
          >
            {state.kind === "installing"
              ? t("settings.qwen3.installingButton", "Installing…")
              : t("settings.qwen3.installButton", "Install")}
          </button>
          <button
            type="button"
            disabled={!canStop || busy}
            onClick={stop}
            className="px-3 py-1.5 rounded border border-slate-300 dark:border-slate-600 disabled:opacity-40"
          >
            {t("settings.qwen3.stopButton", "Stop")}
          </button>
        </div>
      </div>
      <div className="text-sm">{renderStatus()}</div>
      {state.kind === "installing" && installLog.length > 0 && (
        <pre className="text-xs whitespace-pre-wrap bg-slate-100 dark:bg-slate-900 rounded p-2 max-h-40 overflow-auto">
          {installLog.join("\n")}
        </pre>
      )}
    </div>
  );
};

export default Qwen3SidecarStatus;
