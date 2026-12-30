#!/usr/bin/env bash
# Verify pre-baked Blender 5.1 Cycles Docker image contents (Pure Bash 3.2 safe).
set -euo pipefail

BLENDER_BIN="${BLENDER:-/usr/local/bin/blender}"
VENV_PY="${BTB_VENV:-/opt/btb-venv}/bin/python"

fail() {
  echo "[verify_image][FAIL] $*" >&2
  exit 1
}

echo "[verify_image] Checking Blender 5.1 binary..."
if [[ ! -x "$BLENDER_BIN" ]]; then
  BLENDER_BIN="$(command -v blender 2>/dev/null || true)"
fi
[[ -n "$BLENDER_BIN" && -x "$BLENDER_BIN" ]] || fail "blender binary not found"
BLENDER_LINE="$("$BLENDER_BIN" --version | head -n 1)"
echo "  blender: ${BLENDER_LINE}"
if [[ ! "$BLENDER_LINE" =~ Blender[[:space:]]+5\.[1-9] ]]; then
  fail "Expected Blender >= 5.1, got: ${BLENDER_LINE}"
fi

echo "[verify_image] Checking system CLI tools (ffmpeg, rsync, tmux)..."
for tool in ffmpeg rsync tmux; do
  command -v "$tool" >/dev/null 2>&1 || fail "Missing required tool: ${tool}"
  echo "  ${tool}: $(command -v "$tool")"
done

echo "[verify_image] Checking Noto CJK fonts..."
command -v fc-list >/dev/null 2>&1 || fail "fc-list not found"
CJK_COUNT="$(fc-list :lang=zh 2>/dev/null | wc -l | tr -d ' ')"
echo "  zh_fonts: ${CJK_COUNT}"
[[ "$CJK_COUNT" -gt 0 ]] || fail "No CJK fonts detected (fonts-noto-cjk missing)"

echo "[verify_image] Checking ${VENV_PY} packages..."
[[ -x "$VENV_PY" ]] || fail "Missing pre-baked Python venv at ${VENV_PY}"
"$VENV_PY" - <<'PY'
import sys
print("  python:", sys.version.split()[0], sys.executable)
for mod in ("numpy", "scipy", "numba", "PIL", "cv2", "OpenEXR", "skimage", "yaml", "btb_engine"):
    m = __import__(mod)
    print(f"  {mod}: {getattr(m, '__version__', 'ok')}")
PY

echo "[verify_image] Checking Blender 5.1 embedded Python import of btb_engine..."
"$BLENDER_BIN" -b --factory-startup --python-expr "import btb_engine, btb_engine.choreo, btb_engine.grasp, btb_engine.cycles_core, btb_engine.materials, btb_engine.particles, btb_engine.realism, btb_engine.lookdev_session, btb_engine.asset_cache; print('  blender_py btb_engine:', btb_engine.__version__)" || fail "Blender embedded Python failed to import btb_engine"

echo "[verify_image] PASS: All pre-baked Blender 5.1 + media + CJK + embedded btb_engine checks succeeded!"
