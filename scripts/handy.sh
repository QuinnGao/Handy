#!/usr/bin/env bash
# Handy (Qwen3 fork) build / dev / test helper.
#
# Centralises PATH setup (cargo + bun) and prerequisite checks so a fresh
# terminal can do `scripts/handy.sh build` without any manual setup.
#
# Usage:
#   scripts/handy.sh dev           # tauri dev (default)
#   scripts/handy.sh build         # tauri build → .dmg / .app
#   scripts/handy.sh check         # cargo check (fastest sanity)
#   scripts/handy.sh test          # cargo test + bun lint + bun build
#   scripts/handy.sh e2e           # tests/qwen3_e2e.sh (real llama-mtmd-cli)
#   scripts/handy.sh format        # prettier + cargo fmt
#   scripts/handy.sh clean         # nuke target/ + node_modules/ + dist/
#   scripts/handy.sh deps          # show prereq status and exit
#
# Environment overrides:
#   CMAKE_FIX=1     prepend CMAKE_POLICY_VERSION_MINIMUM=3.5 (needed on
#                   newer macOS where some C deps trip the cmake policy)

set -euo pipefail

# Resolve repo root regardless of CWD.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"

# ── PATH ──────────────────────────────────────────────────────────────────
# cargo + bun ship per-user, brew binaries land in /opt/homebrew/bin.
export PATH="$HOME/.cargo/bin:$HOME/.bun/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

color() {
  if [[ -t 1 ]]; then printf "\033[%sm%s\033[0m" "$1" "$2"; else printf "%s" "$2"; fi
}
info()  { echo "$(color "1;34" "[handy]") $*"; }
warn()  { echo "$(color "1;33" "[handy]") $*" >&2; }
fail()  { echo "$(color "1;31" "[handy]") $*" >&2; exit 1; }

# ── Prereqs ───────────────────────────────────────────────────────────────
check_prereqs() {
  local missing=0
  for bin in cargo bun llama-mtmd-cli; do
    if command -v "$bin" >/dev/null 2>&1; then
      info "$bin → $(command -v "$bin")"
    else
      missing=1
      case "$bin" in
        cargo) warn "cargo not found. Install: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" ;;
        bun)   warn "bun not found.   Install: curl -fsSL https://bun.sh/install | bash" ;;
        llama-mtmd-cli)
          warn "llama-mtmd-cli not found. Install: brew install llama.cpp"
          warn "  (only required at *runtime* when picking the Qwen3 model)"
          ;;
      esac
    fi
  done
  return "$missing"
}

# ── Cmake fix wrapper ────────────────────────────────────────────────────
maybe_cmake_fix() {
  if [[ "${CMAKE_FIX:-0}" == "1" ]]; then
    export CMAKE_POLICY_VERSION_MINIMUM=3.5
    info "CMAKE_POLICY_VERSION_MINIMUM=3.5 (per CMAKE_FIX=1)"
  fi
}

# ── Subcommands ──────────────────────────────────────────────────────────
cmd_dev() {
  check_prereqs || fail "missing prereqs above"
  maybe_cmake_fix
  cd "$REPO_ROOT"
  [[ -d node_modules ]] || { info "bun install (first run)"; bun install; }
  info "bun run tauri dev"
  exec bun run tauri dev
}

cmd_build() {
  check_prereqs || fail "missing prereqs above"
  maybe_cmake_fix
  cd "$REPO_ROOT"
  [[ -d node_modules ]] || { info "bun install (first run)"; bun install; }
  info "bun run tauri build (release, LTO+strip)"
  bun run tauri build
  info "Bundles:"
  ls -lh "$REPO_ROOT/src-tauri/target/release/bundle"/{dmg,macos}/* 2>/dev/null || true
}

cmd_check() {
  check_prereqs || true   # llama.cpp not needed for cargo check
  cd "$REPO_ROOT/src-tauri"
  info "cargo check"
  exec cargo check
}

cmd_test() {
  check_prereqs || true
  cd "$REPO_ROOT"
  info "cargo test --lib"
  (cd src-tauri && cargo test --lib)
  info "bun run lint"
  bun run lint
  info "bun run build (frontend type check + bundle)"
  bun run build
  info "all green"
}

cmd_e2e() {
  if ! command -v llama-mtmd-cli >/dev/null 2>&1; then
    fail "e2e needs llama-mtmd-cli — brew install llama.cpp"
  fi
  cd "$REPO_ROOT"
  exec bash tests/qwen3_e2e.sh
}

cmd_format() {
  cd "$REPO_ROOT"
  info "bun run format"
  exec bun run format
}

cmd_clean() {
  cd "$REPO_ROOT"
  info "rm -rf src-tauri/target node_modules dist"
  rm -rf src-tauri/target node_modules dist
  info "done"
}

cmd_deps() {
  check_prereqs || warn "one or more prereqs missing"
}

usage() {
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
}

main() {
  local sub="${1:-dev}"; shift || true
  case "$sub" in
    dev)    cmd_dev    "$@" ;;
    build)  cmd_build  "$@" ;;
    check)  cmd_check  "$@" ;;
    test)   cmd_test   "$@" ;;
    e2e)    cmd_e2e    "$@" ;;
    format) cmd_format "$@" ;;
    clean)  cmd_clean  "$@" ;;
    deps)   cmd_deps   "$@" ;;
    -h|--help|help) usage ;;
    *)      usage; fail "unknown subcommand: $sub" ;;
  esac
}

main "$@"
