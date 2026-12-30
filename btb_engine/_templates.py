"""Project & Cloud Script Templates for `btb_engine.scaffold`.

All generated shell scripts are strictly macOS `/bin/bash 3.2` compatible and pre-wired with:
  - `--mode clip --clip <t0>-<t1>` 35s Sniper Mode
  - Hot-Pod Director Session (`--session-start` / `--use-session` / `--session-end`)
  - Pre-Baked Blender 5.1 Docker Image `< 1s` Fast-Path (`BTB_RUNPOD_IMAGE`, `/opt/btb-venv`)
  - Automatic macOS `chflags nohidden` and XHS/Douyin publish-kit bundling
"""
from __future__ import annotations

from typing import Any, Dict


def render_runpod_pod_py(default_pod_name: str = "btb-4090") -> str:
    return f'''#!/usr/bin/env python3
"""RunPod GPU Pod lifecycle CLI (pure Python 3 stdlib, zero pip dependencies).

Reads RUNPOD_API_KEY from environment or ~/.runpod_key and communicates with
https://api.runpod.io/graphql using `Authorization: Bearer <key>`.
NEVER prints or logs the API key.

Pre-Baked Docker Image Support:
  - Set `BTB_RUNPOD_IMAGE=ghcr.io/adamshen1007/btb-blender-cycles:5.1` or pass `--image`.
  - When `--image` is the stock RunPod PyTorch image, `templateId` defaults to `runpod-torch-v280`.
  - When `--image` is a custom pre-baked image, `templateId` is OMITTED automatically so RunPod
    boots `imageName` directly with `ports="22/tcp"`, `startSsh=True`, and `PUBLIC_KEY` env!
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

GRAPHQL_URL = "https://api.runpod.io/graphql"
DEFAULT_KEY_PATH = "~/.runpod_key"
DEFAULT_GPU = "NVIDIA GeForce RTX 4090"
STOCK_RUNPOD_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
DEFAULT_IMAGE = "ghcr.io/adamshen1007/btb-blender-cycles:5.1"
DEFAULT_TEMPLATE_ID = "runpod-torch-v280"
DEFAULT_SSH_PUB_KEY = "~/.ssh/id_ed25519.pub"
DEFAULT_POD_NAME = {default_pod_name!r}


def load_api_key(key_file: str = DEFAULT_KEY_PATH) -> str:
    env_val = os.environ.get("RUNPOD_API_KEY", "").strip().strip('"').strip("'")
    if env_val:
        return env_val
    path = os.path.expanduser(key_file)
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" in line:
                    k, v = line.split("=", 1)
                    if k.strip() == "RUNPOD_API_KEY":
                        token = v.strip().strip('"').strip("'")
                        if token:
                            return token
                else:
                    token = line.strip('"').strip("'")
                    if token:
                        return token
    raise RuntimeError(
        f"RunPod API key not found. Set RUNPOD_API_KEY or create {{path}} with RUNPOD_API_KEY=<token>."
    )


def _redact(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def gql_request(query: str, variables: Optional[Dict[str, Any]], api_key: str, timeout: int = 25) -> Dict[str, Any]:
    payload = json.dumps({{"query": query, "variables": variables or {{}}}}).encode("utf-8")
    req = urllib.request.Request(
        GRAPHQL_URL,
        data=payload,
        headers={{
            "Content-Type": "application/json",
            "Authorization": f"Bearer {{api_key}}",
            "User-Agent": "btb-runpod-pod/1.1",
        }},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise RuntimeError(_redact(f"RunPod GraphQL HTTP {{exc.code}}: {{body}}", api_key)) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(_redact(f"RunPod GraphQL network error: {{exc.reason}}", api_key)) from None

    data = json.loads(raw)
    if data.get("errors"):
        msg = json.dumps(data["errors"], ensure_ascii=False)
        raise RuntimeError(_redact(f"RunPod GraphQL error: {{msg}}", api_key))
    return data.get("data") or {{}}


MYSELF_QUERY = """
query MyselfStatus {{
  myself {{
    clientBalance
    currentSpendPerHr
    pods {{
      id
      name
      desiredStatus
      costPerHr
      machine {{ gpuDisplayName }}
      runtime {{
        uptimeInSeconds
        ports {{ ip isIpPublic privatePort publicPort type }}
      }}
    }}
  }}
}}
"""

GPU_PRICE_QUERY = """
query GpuPrice($gpuId: String!) {{
  gpuTypes(input: {{ id: $gpuId }}) {{
    id
    displayName
    memoryInGb
    secureCloud
    communityCloud
    securePrice
    communityPrice
    lowestPrice(input: {{ gpuCount: 1 }}) {{
      minimumBidPrice
      uninterruptablePrice
    }}
  }}
}}
"""

DEPLOY_MUTATION = """
mutation DeployPod($input: PodFindAndDeployOnDemandInput!) {{
  podFindAndDeployOnDemand(input: $input) {{
    id
    name
    desiredStatus
    costPerHr
    imageName
    machine {{ gpuDisplayName podHostId }}
  }}
}}
"""

STOP_MUTATION = """
mutation StopPod($input: PodStopInput!) {{
  podStop(input: $input) {{ id desiredStatus }}
}}
"""

TERMINATE_MUTATION = """
mutation TerminatePod($input: PodTerminateInput!) {{
  podTerminate(input: $input)
}}
"""


def _extract_ssh_endpoint(pod: Dict[str, Any]) -> Tuple[Optional[str], Optional[int]]:
    rt = pod.get("runtime") or {{}}
    for p in rt.get("ports") or []:
        if not isinstance(p, dict):
            continue
        if int(p.get("privatePort") or 0) == 22 and p.get("isIpPublic") and p.get("ip") and p.get("publicPort"):
            if str(p.get("type") or "tcp").lower() == "tcp":
                return str(p["ip"]), int(p["publicPort"])
    return None, None


def _probe_ssh_socket(ip: str, port: int, timeout: float = 5.0) -> bool:
    try:
        with socket.create_connection((ip, int(port)), timeout=timeout) as sock:
            sock.settimeout(timeout)
            banner = sock.recv(64)
            return banner.startswith(b"SSH-") or len(banner) > 0
    except OSError:
        return False


def _format_pod_row(pod: Dict[str, Any]) -> Dict[str, Any]:
    ip, port = _extract_ssh_endpoint(pod)
    rt = pod.get("runtime") or {{}}
    mach = pod.get("machine") or {{}}
    return {{
        "pod_id": pod.get("id"),
        "name": pod.get("name"),
        "status": pod.get("desiredStatus"),
        "gpu": mach.get("gpuDisplayName"),
        "cost_per_hr": pod.get("costPerHr"),
        "uptime_sec": rt.get("uptimeInSeconds"),
        "ip": ip,
        "host": f"root@{{ip}}" if ip else None,
        "port": port,
    }}


def _get_myself(api_key: str) -> Dict[str, Any]:
    return (gql_request(MYSELF_QUERY, None, api_key)).get("myself") or {{}}


def cmd_status(args: argparse.Namespace, api_key: str) -> int:
    me = _get_myself(api_key)
    pods = [_format_pod_row(p) for p in (me.get("pods") or [])]
    out = {{
        "balance_usd": round(float(me.get("clientBalance") or 0.0), 4),
        "spend_per_hr": round(float(me.get("currentSpendPerHr") or 0.0), 4),
        "pod_count": len(pods),
        "pods": pods,
    }}
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    print(f"RunPod Status: balance=${{out['balance_usd']:.2f}} | spend=${{out['spend_per_hr']:.2f}}/hr | active_pods={{out['pod_count']}}")
    for p in pods:
        ssh_str = f"ssh -p {{p['port']}} {{p['host']}}" if p["host"] and p["port"] else "(ssh pending)"
        print(f"  - {{p['pod_id']}} | {{p['name']}} | {{p['status']}} | {{p['gpu']}} | ${{float(p['cost_per_hr'] or 0):.2f}}/hr | {{ssh_str}}")
    if not pods:
        print("  (no active pods)")
    return 0


def _pick_gpu_price(gpu_info: Dict[str, Any], cloud: str) -> Tuple[Optional[float], str]:
    sp = gpu_info.get("securePrice")
    cp = gpu_info.get("communityPrice")
    lp = (gpu_info.get("lowestPrice") or {{}}).get("uninterruptablePrice")
    cloud_u = cloud.upper()
    if cloud_u == "SECURE":
        if not gpu_info.get("secureCloud"):
            return None, "SECURE unavailable"
        price = sp if sp is not None else lp
        return (float(price) if price is not None else None), "SECURE"
    if cloud_u == "COMMUNITY":
        if not gpu_info.get("communityCloud"):
            return None, "COMMUNITY unavailable"
        price = cp if cp is not None else lp
        return (float(price) if price is not None else None), "COMMUNITY"
    cands = []
    if gpu_info.get("communityCloud") and cp is not None:
        cands.append((float(cp), "COMMUNITY"))
    if gpu_info.get("secureCloud") and sp is not None:
        cands.append((float(sp), "SECURE"))
    if not cands and lp is not None:
        cands.append((float(lp), "ALL"))
    if not cands:
        return None, "unavailable"
    cands.sort(key=lambda x: x[0])
    return cands[0]


def _load_ssh_pub_key(pub_key_path: Optional[str]) -> Optional[str]:
    candidates = [os.path.expanduser(pub_key_path)] if pub_key_path else [
        os.path.expanduser(DEFAULT_SSH_PUB_KEY),
        os.path.expanduser("~/.ssh/id_rsa.pub"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                line = fh.read().strip()
                if line:
                    return line
    return None


def cmd_create(args: argparse.Namespace, api_key: Optional[str]) -> int:
    gpu_info: Dict[str, Any] = {{"id": args.gpu, "displayName": args.gpu}}
    est_price: Optional[float] = None
    cloud_note = "offline-dry-run"
    if api_key:
        try:
            gpu_data = gql_request(GPU_PRICE_QUERY, {{"gpuId": args.gpu}}, api_key)
            gpu_list: List[Dict[str, Any]] = gpu_data.get("gpuTypes") or []
            if not gpu_list:
                raise RuntimeError(f"GPU type not found on RunPod: {{args.gpu!r}}")
            gpu_info = gpu_list[0]
            est_price, cloud_note = _pick_gpu_price(gpu_info, args.cloud)
            if est_price is None:
                raise RuntimeError(f"GPU {{args.gpu!r}} has no available price for cloud={{args.cloud}} ({{cloud_note}})")
            if est_price > float(args.max_price):
                raise RuntimeError(
                    f"Refusing to deploy {{args.gpu!r}}: price ${{est_price:.2f}}/hr ({{cloud_note}}) "
                    f"exceeds --max-price ${{float(args.max_price):.2f}}/hr"
                )
        except RuntimeError:
            if not args.dry_run:
                raise
            cloud_note = "dry-run-price-check-skipped"

    deploy_input: Dict[str, Any] = {{
        "cloudType": args.cloud.upper(),
        "gpuTypeId": gpu_info["id"],
        "gpuCount": 1,
        "volumeInGb": 0,
        "containerDiskInGb": int(args.disk),
        "imageName": args.image,
        "name": args.name,
        "ports": "22/tcp",
        "startSsh": True,
        "supportPublicIp": True,
        "volumeMountPath": "/workspace",
    }}

    # CRITICAL: Attach stock templateId ONLY when booting STOCK_RUNPOD_IMAGE (unless explicitly passed).
    # Custom pre-baked GHCR images omit templateId so RunPod never overrides imageName!
    effective_template_id = args.template_id
    if effective_template_id is None:
        effective_template_id = DEFAULT_TEMPLATE_ID if args.image == STOCK_RUNPOD_IMAGE else ""
    if effective_template_id:
        deploy_input["templateId"] = effective_template_id

    pub_key = _load_ssh_pub_key(args.ssh_pub_key)
    if pub_key:
        deploy_input["env"] = [{{"key": "PUBLIC_KEY", "value": pub_key}}]

    if args.dry_run:
        preview = {{
            "dry_run": True,
            "gpu": gpu_info.get("displayName") or gpu_info["id"],
            "cloud": args.cloud.upper(),
            "estimated_cost_per_hr": round(est_price, 4) if est_price is not None else None,
            "max_price": round(float(args.max_price), 4),
            "cloud_note": cloud_note,
            "custom_image": args.image != STOCK_RUNPOD_IMAGE,
            "template_id_included": "templateId" in deploy_input,
            "ssh_pub_key_loaded": bool(pub_key),
            "input": deploy_input,
        }}
        if args.json:
            print(json.dumps(preview, indent=2, ensure_ascii=False))
        else:
            p_str = f"~${{est_price:.2f}}/hr" if est_price is not None else "(offline)"
            print(
                f"[dry-run] Would deploy {{preview['gpu']}} ({{args.cloud}}) @ {{p_str}} "
                f"(<= ${{float(args.max_price):.2f}}/hr max), template={{deploy_input.get('templateId', '<omitted>')}}, "
                f"image={{args.image}}, ssh_pub_key={{bool(pub_key)}}, disk={{args.disk}}GB"
            )
        return 0

    assert api_key is not None
    dep_res = gql_request(DEPLOY_MUTATION, {{"input": deploy_input}}, api_key)
    pod = dep_res.get("podFindAndDeployOnDemand") or {{}}
    pod_id = pod.get("id")
    if not pod_id:
        raise RuntimeError(f"RunPod podFindAndDeployOnDemand returned no pod id: {{dep_res}}")

    result: Dict[str, Any] = {{
        "pod_id": pod_id,
        "name": pod.get("name") or args.name,
        "status": pod.get("desiredStatus") or "RUNNING",
        "gpu": (pod.get("machine") or {{}}).get("gpuDisplayName") or gpu_info.get("displayName"),
        "cost_per_hr": pod.get("costPerHr") if pod.get("costPerHr") is not None else est_price,
        "ip": None,
        "host": None,
        "port": None,
    }}

    if args.wait:
        deadline = time.time() + max(10, int(args.timeout))
        while time.time() < deadline:
            me = _get_myself(api_key)
            match = next((p for p in (me.get("pods") or []) if p.get("id") == pod_id), None)
            if match is not None:
                row = _format_pod_row(match)
                result.update({{k: v for k, v in row.items() if v is not None}})
                if row["ip"] and row["port"] and _probe_ssh_socket(row["ip"], int(row["port"]), timeout=5.0):
                    break
            time.sleep(5)
        else:
            if not args.keep_on_timeout:
                try:
                    gql_request(TERMINATE_MUTATION, {{"input": {{"podId": pod_id}}}}, api_key)
                except Exception:
                    pass
            raise RuntimeError(f"Timed out after {{args.timeout}}s waiting for public SSH on pod {{pod_id}}")

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        ssh_str = f"ssh -p {{result['port']}} {{result['host']}}" if result["host"] and result["port"] else "(not waiting)"
        print(f"Created pod {{result['pod_id']}} ({{result['gpu']}}, ${{float(result['cost_per_hr'] or 0):.2f}}/hr): {{ssh_str}}")
    return 0


def cmd_stop(args: argparse.Namespace, api_key: str) -> int:
    res = gql_request(STOP_MUTATION, {{"input": {{"podId": args.pod_id}}}}, api_key)
    pod = res.get("podStop") or {{}}
    me = _get_myself(api_key)
    out = {{
        "pod_id": pod.get("id") or args.pod_id,
        "status": pod.get("desiredStatus") or "EXITED",
        "spend_per_hr": round(float(me.get("currentSpendPerHr") or 0.0), 4),
        "balance_usd": round(float(me.get("clientBalance") or 0.0), 4),
    }}
    print(json.dumps(out, indent=2, ensure_ascii=False) if args.json else f"Stopped pod {{out['pod_id']}}")
    return 0


def cmd_terminate(args: argparse.Namespace, api_key: str) -> int:
    gql_request(TERMINATE_MUTATION, {{"input": {{"podId": args.pod_id}}}}, api_key)
    remaining_ids: List[str] = []
    me: Dict[str, Any] = {{}}
    for _ in range(6):
        me = _get_myself(api_key)
        remaining_ids = [str(p.get("id")) for p in (me.get("pods") or [])]
        if args.pod_id not in remaining_ids:
            break
        time.sleep(2)
    verified_removed = args.pod_id not in remaining_ids
    out = {{
        "pod_id": args.pod_id,
        "terminated": True,
        "verified_removed": verified_removed,
        "remaining_pods": len(remaining_ids),
        "spend_per_hr": round(float(me.get("currentSpendPerHr") or 0.0), 4),
        "balance_usd": round(float(me.get("clientBalance") or 0.0), 4),
    }}
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(
            f"Terminated pod {{out['pod_id']}} (verified_removed={{verified_removed}}, "
            f"spend_per_hr=${{out['spend_per_hr']:.2f}}, balance=${{out['balance_usd']:.2f}})"
        )
    return 0 if verified_removed else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="RunPod GPU Pod lifecycle CLI (pure Python stdlib)")
    ap.add_argument("--key-file", default=DEFAULT_KEY_PATH)
    sub = ap.add_subparsers(dest="command", required=True)

    p_stat = sub.add_parser("status")
    p_stat.add_argument("--json", action="store_true")

    env_img = os.environ.get("BTB_RUNPOD_IMAGE", "").strip()
    p_create = sub.add_parser("create")
    p_create.add_argument("--gpu", default=DEFAULT_GPU)
    p_create.add_argument("--cloud", choices=("SECURE", "COMMUNITY", "ALL"), default="SECURE")
    p_create.add_argument("--disk", type=int, default=50)
    p_create.add_argument("--name", default=DEFAULT_POD_NAME)
    p_create.add_argument("--image", default=env_img or DEFAULT_IMAGE)
    p_create.add_argument("--template-id", default=None)
    p_create.add_argument("--ssh-pub-key", default=None)
    p_create.add_argument("--max-price", type=float, default=1.10)
    p_create.add_argument("--wait", action="store_true")
    p_create.add_argument("--timeout", type=int, default=300)
    p_create.add_argument("--keep-on-timeout", action="store_true")
    p_create.add_argument("--dry-run", action="store_true")
    p_create.add_argument("--json", action="store_true")

    p_stop = sub.add_parser("stop")
    p_stop.add_argument("pod_id")
    p_stop.add_argument("--json", action="store_true")

    p_term = sub.add_parser("terminate")
    p_term.add_argument("pod_id")
    p_term.add_argument("--json", action="store_true")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        api_key: Optional[str] = None
        try:
            api_key = load_api_key(args.key_file)
        except RuntimeError:
            if not (args.command == "create" and args.dry_run):
                raise
        if args.command == "status":
            assert api_key is not None
            return cmd_status(args, api_key)
        if args.command == "create":
            return cmd_create(args, api_key)
        if args.command == "stop":
            assert api_key is not None
            return cmd_stop(args, api_key)
        if args.command == "terminate":
            assert api_key is not None
            return cmd_terminate(args, api_key)
        ap.error(f"Unknown command: {{args.command}}")
    except Exception as exc:
        print(f"[runpod_pod][ERROR] {{exc}}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_setup_linux_gpu_sh() -> str:
    return r'''#!/usr/bin/env bash
# Setup headless Linux x86_64 GPU host (RunPod / AutoDL / Vast.ai) for BTB procedural 3D film pipeline.
# Includes < 1 second Pre-Baked Docker Image Fast-Path (ghcr.io/adamshen1007/btb-blender-cycles:5.1).
# Pure Bash 3.2 safe.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BLENDER_VER="${BLENDER_VER:-5.1.0}"
BLENDER_URL="${BLENDER_URL:-}"
PYTHON_VER="${PYTHON_VER:-3.12}"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
PREBAKED_VENV="${BTB_VENV:-/opt/btb-venv}"
CN_MIRROR=0
SKIP_APT=0
FORCE_BLENDER=0
BLENDER_DIR=""

usage() {
  cat <<'EOF'
Usage: bash cloud/setup_linux_gpu.sh [OPTIONS]

Options:
  --cn-mirror            Use China mirrors (Aliyun Blender + Tsinghua PyPI)
  --blender-ver <ver>    Blender version (default: 5.1.0)
  --blender-url <url>    Explicit Blender Linux x64 .tar.xz URL
  --blender-dir <dir>    Install dir (default: /opt/blender if root, else ~/.local/opt/blender)
  --python-ver <ver>     Python version for uv venv (default: 3.12)
  --venv <dir>           Virtualenv path (default: <repo>/.venv)
  --skip-apt             Skip apt-get
  --force-blender        Force re-download of Blender
  -h, --help             Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cn-mirror) CN_MIRROR=1; shift ;;
    --blender-ver) BLENDER_VER="$2"; shift 2 ;;
    --blender-url) BLENDER_URL="$2"; shift 2 ;;
    --blender-dir) BLENDER_DIR="$2"; shift 2 ;;
    --python-ver) PYTHON_VER="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --skip-apt) SKIP_APT=1; shift ;;
    --force-blender) FORCE_BLENDER=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

log() { printf '\n[setup] %s\n' "$*"; }
warn() { printf '[setup][WARN] %s\n' "$*" >&2; }

SUDO=""
if [[ "${EUID:-$(id -u)}" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi
if [[ -z "$BLENDER_DIR" ]]; then
  if [[ "${EUID:-$(id -u)}" -eq 0 || -n "$SUDO" ]]; then
    BLENDER_DIR="/opt/blender"
  else
    BLENDER_DIR="${HOME}/.local/opt/blender"
  fi
fi

export PATH="${HOME}/.local/bin:/usr/local/bin:${BLENDER_DIR}:${PATH}"

have_blender_51() {
  local bin="$1"
  [[ -x "$bin" ]] || return 1
  local ver
  ver="$("$bin" --version 2>/dev/null | head -n 1 || true)"
  [[ "$ver" =~ Blender[[:space:]]+5\.[1-9] ]]
}

# ------------------------------------------------------------------ 0. < 1s Pre-Baked Image Fast-Path!
if [[ "$FORCE_BLENDER" -eq 0 && -x "${PREBAKED_VENV}/bin/python" ]]; then
  FAST_BLENDER=""
  for cand in "${BLENDER:-}" "/usr/local/bin/blender" "/opt/blender/blender" "$(command -v blender 2>/dev/null || true)"; do
    if [[ -n "$cand" ]] && have_blender_51 "$cand"; then
      FAST_BLENDER="$cand"
      break
    fi
  done
  if [[ -n "$FAST_BLENDER" ]] \
    && command -v ffmpeg >/dev/null 2>&1 \
    && command -v rsync >/dev/null 2>&1 \
    && command -v tmux >/dev/null 2>&1; then
    CJK_OK=0
    if command -v fc-list >/dev/null 2>&1 && [[ "$(fc-list :lang=zh 2>/dev/null | wc -l | tr -d ' ')" -gt 0 ]]; then
      CJK_OK=1
    fi
    if [[ "$CJK_OK" -eq 1 ]] && "${PREBAKED_VENV}/bin/python" -c "import numpy, scipy, numba, PIL, cv2, OpenEXR, skimage, btb_engine" >/dev/null 2>&1; then
      if [[ ! -e "$VENV_DIR" ]]; then
        ln -s "$PREBAKED_VENV" "$VENV_DIR"
      fi
      log "PRE-BAKED IMAGE FAST-PATH (<1s): Blender=$("$FAST_BLENDER" --version | head -n 1) | venv=${PREBAKED_VENV} | ffmpeg+rsync+tmux+CJK OK!"
      exit 0
    fi
  fi
fi

# ------------------------------------------------------------------ 1. System packages
if [[ "$SKIP_APT" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
  log "Installing system packages..."
  APT_PKGS=(curl ca-certificates xz-utils ffmpeg tmux rsync fontconfig fonts-noto-cjk libxrender1 libxi6 libxkbcommon0 libxxf86vm1 libxfixes3 libsm6 libgl1 libegl1 libgomp1)
  if DEBIAN_FRONTEND=noninteractive $SUDO apt-get update -qq; then
    DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends "${APT_PKGS[@]}" || {
      for pkg in "${APT_PKGS[@]}"; do
        DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends "$pkg" || warn "Skipped: $pkg"
      done
    }
    command -v fc-cache >/dev/null 2>&1 && $SUDO fc-cache -f >/dev/null 2>&1 || true
  fi
fi

# ------------------------------------------------------------------ 2. Blender 5.1
BLENDER_SERIES="${BLENDER_VER%.*}"
BLENDER_ARCHIVE="blender-${BLENDER_VER}-linux-x64.tar.xz"
OFFICIAL_URL="https://download.blender.org/release/Blender${BLENDER_SERIES}/${BLENDER_ARCHIVE}"
CN_URL="https://mirrors.aliyun.com/blender/release/Blender${BLENDER_SERIES}/${BLENDER_ARCHIVE}"

BLENDER_BIN=""
if [[ "$FORCE_BLENDER" -eq 0 ]]; then
  for cand in "${BLENDER_DIR}/blender" "$(command -v blender 2>/dev/null || true)"; do
    if [[ -n "$cand" ]] && have_blender_51 "$cand"; then
      BLENDER_BIN="$cand"
      log "Found existing Blender >= 5.1 at ${BLENDER_BIN}"
      break
    fi
  done
fi

if [[ -z "$BLENDER_BIN" ]]; then
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  TARBALL="${TMP_DIR}/${BLENDER_ARCHIVE}"
  DL_URL="${BLENDER_URL:-$OFFICIAL_URL}"
  if [[ -z "$BLENDER_URL" && "$CN_MIRROR" -eq 1 ]]; then
    curl -fL --retry 3 "$CN_URL" -o "$TARBALL" || curl -fL --retry 3 "$OFFICIAL_URL" -o "$TARBALL"
  else
    curl -fL --retry 3 "$DL_URL" -o "$TARBALL"
  fi
  $SUDO mkdir -p "$(dirname "$BLENDER_DIR")"
  mkdir -p "${TMP_DIR}/extract"
  tar -xf "$TARBALL" -C "${TMP_DIR}/extract"
  INNER_DIR="$(find "${TMP_DIR}/extract" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  $SUDO rm -rf "$BLENDER_DIR"
  $SUDO mv "$INNER_DIR" "$BLENDER_DIR"
  BLENDER_BIN="${BLENDER_DIR}/blender"
  if [[ "${EUID:-$(id -u)}" -eq 0 || -n "$SUDO" ]]; then
    $SUDO ln -sf "$BLENDER_BIN" /usr/local/bin/blender
  else
    mkdir -p "${HOME}/.local/bin"
    ln -sf "$BLENDER_BIN" "${HOME}/.local/bin/blender"
  fi
  rm -rf "$TMP_DIR"
  trap - EXIT
fi

# ------------------------------------------------------------------ 3. uv + Python venv
if [[ "$CN_MIRROR" -eq 1 ]]; then
  export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
uv venv --python "$PYTHON_VER" --allow-existing "$VENV_DIR"
if [[ -f "${REPO_ROOT}/requirements.txt" ]]; then
  uv pip install --python "${VENV_DIR}/bin/python" -r "${REPO_ROOT}/requirements.txt"
fi
log "Setup complete! Blender=${BLENDER_BIN} | Venv=${VENV_DIR}"
'''


def render_run_xhs_pipeline_sh(slug: str, topic: str) -> str:
    return f'''#!/usr/bin/env bash
# End-to-end rendering & packaging pipeline for {slug} ({topic}).
# Pure Bash 3.2 safe. Supports --mode clip | preview | pure | reveal | dual + Pre-Baked /opt/btb-venv.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
REPO_ROOT="$(cd "${{SCRIPT_DIR}}/.." && pwd)"
BUILD_DIR="${{REPO_ROOT}}/build"
DIST_DIR="${{REPO_ROOT}}/dist"
SLUG="{slug}"

MODE="pure"
MODE_SET=0
QUALITY="final"
QUALITY_SET=0
CLIP_RANGE=""
DEVICE="${{CYCLES_DEVICE:-auto}}"
CLEANUP_EXR=0
NO_SUBS=0
SKIP_COVER=0
FORCE_ASSETS=0
DRY_RUN=0
WORKERS=""
STEP=""
SPP=""
BLENDER_BIN="${{BLENDER:-}}"
PY_BIN="${{PY:-}}"

usage() {{
  cat <<'EOF'
Usage: bash cloud/run_xhs_pipeline.sh [OPTIONS]

Options:
  --mode <m>        clip | preview | pure | reveal | dual | cover | full (default: pure)
  --clip <t0>-<t1>  Time window in seconds for --mode clip (e.g. 11.0-16.0)
  --quality <q>     final | preview (default: final; preview for clip/preview)
  --device <d>      auto | OPTIX | CUDA | METAL | CPU (default: auto)
  --cleanup-exr     Delete EXR cache after post-processing
  --no-subs         Disable HUD/subtitles on reveal track
  --workers <n>     Post-processing workers
  --step <n>        Frame step override (default: 2 for clip/preview, 1 otherwise)
  --spp <n>         Optional fixed Cycles samples override
  --skip-cover      Skip cover stills
  --force-assets    Regenerate track.npz and audio.wav
  --blender <path>  Explicit blender binary
  --python <path>   Explicit Python 3 binary
  --dry-run         Print planned commands without executing
  -h, --help        Show help
EOF
}}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; MODE_SET=1; shift 2 ;;
    --clip) CLIP_RANGE="$2"; shift 2 ;;
    --quality) QUALITY="$2"; QUALITY_SET=1; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --cleanup-exr) CLEANUP_EXR=1; shift ;;
    --no-subs) NO_SUBS=1; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --step) STEP="$2"; shift 2 ;;
    --spp) SPP="$2"; shift 2 ;;
    --skip-cover) SKIP_COVER=1; shift ;;
    --force-assets) FORCE_ASSETS=1; shift ;;
    --blender) BLENDER_BIN="$2"; shift 2 ;;
    --python) PY_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "$CLIP_RANGE" && "$MODE_SET" -eq 0 ]]; then
  MODE="clip"
fi
case "$MODE" in
  clip|preview|pure|reveal|dual|cover|full) ;;
  *) echo "[ERROR] Invalid --mode '$MODE'" >&2; exit 2 ;;
esac
if [[ "$MODE" == "clip" && -z "$CLIP_RANGE" ]]; then
  echo "[ERROR] --mode clip requires --clip <t0>-<t1>" >&2; exit 2
fi
if [[ "$MODE" == "preview" ]]; then
  QUALITY="preview"
  [[ -z "$STEP" ]] && STEP="2"
elif [[ "$MODE" == "clip" ]]; then
  [[ "$QUALITY_SET" -eq 0 ]] && QUALITY="preview"
  [[ -z "$STEP" ]] && STEP="2"
fi

log() {{ printf '\\n[pipeline %s] %s\\n' "$(date '+%H:%M:%S')" "$*"; }}
run_cmd() {{
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'; printf ' %q' "$@"; printf '\\n'; return 0
  fi
  "$@"
}}

cd "$REPO_ROOT"

# Resolve Python interpreter: repo .venv -> /opt/btb-venv -> python3
if [[ -z "$PY_BIN" ]]; then
  if [[ -x "${{REPO_ROOT}}/.venv/bin/python" ]]; then
    PY_BIN="${{REPO_ROOT}}/.venv/bin/python"
  elif [[ -x "${{BTB_VENV:-/opt/btb-venv}}/bin/python" ]]; then
    PY_BIN="${{BTB_VENV:-/opt/btb-venv}}/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
  else
    echo "[ERROR] python3 not found." >&2; exit 1
  fi
fi

if [[ -z "$BLENDER_BIN" ]]; then
  if command -v blender >/dev/null 2>&1; then
    BLENDER_BIN="$(command -v blender)"
  elif [[ -x "/opt/blender/blender" ]]; then
    BLENDER_BIN="/opt/blender/blender"
  else
    BLENDER_BIN="blender"
  fi
fi

mkdir -p "$BUILD_DIR" "$DIST_DIR"
log "Project=${{SLUG}} | Mode=${{MODE}} | Quality=${{QUALITY}} | Device=${{DEVICE}} | PY=${{PY_BIN}} | Blender=${{BLENDER_BIN}}"

if [[ "$FORCE_ASSETS" -eq 1 || ! -f "${{BUILD_DIR}}/track.npz" ]]; then
  run_cmd "$PY_BIN" "${{REPO_ROOT}}/src/film.py" "${{BUILD_DIR}}/track.npz"
fi
if [[ "$FORCE_ASSETS" -eq 1 || ! -f "${{BUILD_DIR}}/audio.wav" ]]; then
  run_cmd "$PY_BIN" "${{REPO_ROOT}}/src/audio.py" "${{BUILD_DIR}}/track.npz" "${{BUILD_DIR}}/audio.wav"
fi
run_cmd "$PY_BIN" "${{REPO_ROOT}}/tools/m3_audit.py" --track "${{BUILD_DIR}}/track.npz" --audio "${{BUILD_DIR}}/audio.wav" --out "${{BUILD_DIR}}/m3_audit.json"

if [[ "$MODE" == "clip" ]]; then
  OUT_MP4="${{DIST_DIR}}/${{SLUG}}_clip_${{CLIP_RANGE}}.mp4"
  OUT_SHEET="${{DIST_DIR}}/${{SLUG}}_clip_${{CLIP_RANGE}}_sheet.png"
  run_cmd "$PY_BIN" "${{REPO_ROOT}}/tools/local_playblast.py" --track "${{BUILD_DIR}}/track.npz" --audio "${{BUILD_DIR}}/audio.wav" --clip "$CLIP_RANGE" --out "$OUT_MP4"
  run_cmd "$PY_BIN" "${{REPO_ROOT}}/tools/make_contact_sheet.py" --video "$OUT_MP4" --out "$OUT_SHEET" --title "${{SLUG}} clip ${{CLIP_RANGE}}s"
else
  OUT_MP4="${{DIST_DIR}}/${{SLUG}}_${{MODE}}_9x16.mp4"
  OUT_SHEET="${{DIST_DIR}}/${{SLUG}}_${{MODE}}_sheet.png"
  if [[ -f "${{REPO_ROOT}}/src/render.py" ]]; then
    RENDER_ARGS=(--profile xhs_9x16 --pass final --quality "$QUALITY" --device "$DEVICE")
    [[ -n "$STEP" ]] && RENDER_ARGS+=(--step "$STEP")
    [[ -n "$SPP" ]] && RENDER_ARGS+=(--spp "$SPP")
    run_cmd "$BLENDER_BIN" -b --factory-startup -P "${{REPO_ROOT}}/src/render.py" -- "${{RENDER_ARGS[@]}}"
  else
    log "src/render.py not implemented yet — generating fast local playblast + contact sheet preview!"
    run_cmd "$PY_BIN" "${{REPO_ROOT}}/tools/local_playblast.py" --track "${{BUILD_DIR}}/track.npz" --audio "${{BUILD_DIR}}/audio.wav" --out "$OUT_MP4"
    run_cmd "$PY_BIN" "${{REPO_ROOT}}/tools/make_contact_sheet.py" --video "$OUT_MP4" --out "$OUT_SHEET" --title "${{SLUG}} ${{MODE}}"
  fi
fi

# Bundle publish kits into dist/
for kit in XHS_PUBLISH_KIT.md DOUYIN_PUBLISH_KIT.md; do
  if [[ -f "${{REPO_ROOT}}/xhs/${{kit}}" ]]; then
    run_cmd cp "${{REPO_ROOT}}/xhs/${{kit}}" "${{DIST_DIR}}/${{kit}}"
  fi
done
log "Pipeline complete -> ${{DIST_DIR}}"
'''


def render_sync_and_run_sh(slug: str, topic: str) -> str:
    return f'''#!/usr/bin/env bash
# Mac-side sync & RunPod orchestrator for {slug} ({topic}).
# Supports --auto-pod, --auto-terminate, Hot-Pod Director Session (--session-start / --use-session / --session-end),
# --mode clip --clip <t0>-<t1>, Pre-Baked Docker image (BTB_RUNPOD_IMAGE), and macOS chflags nohidden.
# Pure Bash 3.2 safe.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
REPO_ROOT="$(cd "${{SCRIPT_DIR}}/.." && pwd)"
SLUG="{slug}"
TOPIC_DEFAULT="{topic}"

HOST="${{CLOUD_HOST:-}}"
PORT="${{CLOUD_PORT:-22}}"
SSH_KEY="${{CLOUD_SSH_KEY:-}}"
REMOTE_DIR="${{REMOTE_DIR:-}}"
TMUX_SESSION="${{TMUX_SESSION:-{slug}}}"

LOCAL_EXPORT_ROOT="${{LOCAL_EXPORT_ROOT:-/Users/adam/Desktop/AI/Before the Build/素材}}"
TOPIC="${{EXPORT_TOPIC:-}}"
EXPORT_DIR="${{EXPORT_DIR:-}}"

DO_SYNC=1
DO_SETUP=0
DO_RUN=0
DO_PULL=0
FOREGROUND=0
CN_MIRROR=0
DRY_RUN=0

AUTO_POD=0
AUTO_TERMINATE=0
SESSION_START=0
USE_SESSION=0
SESSION_END=0
SESSION_FILE="${{REPO_ROOT}}/.runpod_session.json"
POD_ID="${{RUNPOD_POD_ID:-}}"
POD_GPU="NVIDIA GeForce RTX 4090"
POD_CLOUD="SECURE"
POD_DISK="50"
POD_NAME="${{SLUG}}-4090"
POD_IMAGE="${{BTB_RUNPOD_IMAGE:-ghcr.io/adamshen1007/btb-blender-cycles:5.1}}"
POD_MAX_PRICE="1.10"
POD_TIMEOUT="300"

MODE="pure"
MODE_SET=0
QUALITY="final"
QUALITY_SET=0
CLIP_RANGE=""
DEVICE="auto"
CLEANUP_EXR=0
NO_SUBS=0
WORKERS=""
STEP=""
SPP=""
SKIP_COVER=0
FORCE_ASSETS=0

usage() {{
  cat <<'EOF'
Usage: bash cloud/sync_and_run.sh [--host <user@host> | --auto-pod | --session-start | --use-session | --session-end] [OPTIONS]

RunPod & Hot-Pod Director Session:
  --auto-pod             Auto-create RunPod GPU pod (enables --setup)
  --auto-terminate       Terminate pod ONLY after rsync pull succeeds
  --session-start        Create hot pod -> sync -> setup ONCE -> save .runpod_session.json
  --use-session          Reuse hot pod (skip setup, 2s sync -> run -> pull)
  --session-end          Terminate hot pod, verify $0.00/hr, remove .runpod_session.json
  --image <img_ref>      Container image (default: env BTB_RUNPOD_IMAGE or stock RunPod PyTorch)
  --gpu <type>           GPU type (default: NVIDIA GeForce RTX 4090)
  --max-price <usd>      Max USD/hr (default: 1.10)

Pipeline:
  --run                  Run cloud/run_xhs_pipeline.sh remotely
  --mode <m>             clip | preview | pure | reveal | dual | cover | full
  --clip <t0>-<t1>       Time window in seconds for 35s Sniper Mode
  --quality <q>          final | preview
  --device <d>           auto | OPTIX | CUDA | METAL | CPU
  --cleanup-exr          Clean EXR cache after post
  --pull                 Pull dist/ to local BTB asset root
  --dry-run              Print commands without executing
  -h, --help             Show help
EOF
}}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    -p|--port) PORT="$2"; shift 2 ;;
    -i|--key) SSH_KEY="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    --topic) TOPIC="$2"; shift 2 ;;
    --export-dir) EXPORT_DIR="$2"; shift 2 ;;
    --export-root) LOCAL_EXPORT_ROOT="$2"; shift 2 ;;
    --auto-pod) AUTO_POD=1; DO_SETUP=1; shift ;;
    --auto-terminate) AUTO_TERMINATE=1; shift ;;
    --session-start) SESSION_START=1; shift ;;
    --use-session) USE_SESSION=1; shift ;;
    --session-end) SESSION_END=1; shift ;;
    --session-file) SESSION_FILE="$2"; shift 2 ;;
    --pod-id) POD_ID="$2"; shift 2 ;;
    --gpu) POD_GPU="$2"; shift 2 ;;
    --cloud) POD_CLOUD="$2"; shift 2 ;;
    --disk) POD_DISK="$2"; shift 2 ;;
    --pod-name) POD_NAME="$2"; shift 2 ;;
    --image) POD_IMAGE="$2"; shift 2 ;;
    --max-price) POD_MAX_PRICE="$2"; shift 2 ;;
    --setup) DO_SETUP=1; shift ;;
    --run) DO_RUN=1; shift ;;
    --foreground) FOREGROUND=1; shift ;;
    --pull) DO_PULL=1; shift ;;
    --no-sync) DO_SYNC=0; shift ;;
    --cn-mirror) CN_MIRROR=1; shift ;;
    --mode) MODE="$2"; MODE_SET=1; shift 2 ;;
    --clip) CLIP_RANGE="$2"; shift 2 ;;
    --quality) QUALITY="$2"; QUALITY_SET=1; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --cleanup-exr) CLEANUP_EXR=1; shift ;;
    --no-subs) NO_SUBS=1; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --step) STEP="$2"; shift 2 ;;
    --spp) SPP="$2"; shift 2 ;;
    --skip-cover) SKIP_COVER=1; shift ;;
    --force-assets) FORCE_ASSETS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

SESSION_CNT=$((SESSION_START + USE_SESSION + SESSION_END))
if [[ "$SESSION_CNT" -gt 1 ]]; then
  echo "[ERROR] Pass at most one of --session-start, --use-session, or --session-end." >&2
  exit 2
fi

if [[ -n "$CLIP_RANGE" && "$MODE_SET" -eq 0 ]]; then
  MODE="clip"
fi
if [[ "$MODE" == "clip" && -z "$CLIP_RANGE" ]]; then
  echo "[ERROR] --mode clip requires --clip <t0>-<t1>" >&2; exit 2
fi

run_cmd() {{
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'; printf ' %q' "$@"; printf '\\n'
  else
    "$@"
  fi
}}
log() {{ printf '\\n[sync] %s\\n' "$*"; }}

if [[ "$SESSION_END" -eq 1 ]]; then
  if [[ -f "$SESSION_FILE" ]]; then
    POD_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pod_id",""))' "$SESSION_FILE")"
  elif [[ "$DRY_RUN" -eq 1 ]]; then
    POD_ID="dryrun-session-pod"
  else
    echo "[ERROR] No active session file at ${{SESSION_FILE}}" >&2; exit 1
  fi
  run_cmd python3 "${{REPO_ROOT}}/cloud/runpod_pod.py" terminate "$POD_ID"
  run_cmd python3 "${{REPO_ROOT}}/cloud/runpod_pod.py" status --json
  run_cmd rm -f "$SESSION_FILE"
  exit 0
fi

if [[ "$USE_SESSION" -eq 1 ]]; then
  if [[ -f "$SESSION_FILE" ]]; then
    IFS=$'\\t' read -r POD_ID HOST PORT REMOTE_DIR < <(
      python3 - "$SESSION_FILE" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("\\t".join([str(d.get("pod_id","")), str(d.get("host","")), str(d.get("port","22")), str(d.get("remote_dir",""))]))
PY
    )
  elif [[ "$DRY_RUN" -eq 1 ]]; then
    POD_ID="dryrun-session-pod"; HOST="root@dryrun-session-pod"; PORT="22222"
  else
    echo "[ERROR] No active session at ${{SESSION_FILE}}; run --session-start first." >&2; exit 1
  fi
  DO_SETUP=0; AUTO_POD=0; AUTO_TERMINATE=0
  [[ "$DO_RUN" -eq 1 ]] && {{ FOREGROUND=1; DO_PULL=1; }}
fi

if [[ "$SESSION_START" -eq 1 ]]; then
  AUTO_POD=1; DO_SETUP=1; DO_SYNC=1; AUTO_TERMINATE=0
fi

if [[ -z "$REMOTE_DIR" ]]; then
  if [[ "$AUTO_POD" -eq 1 || "$USE_SESSION" -eq 1 ]]; then
    REMOTE_DIR="/workspace/${{SLUG}}"
  else
    REMOTE_DIR="~/${{SLUG}}"
  fi
fi

if [[ -z "$EXPORT_DIR" ]]; then
  TODAY_STR="$(date '+%Y-%m-%d')"
  if [[ -z "$TOPIC" ]]; then
    if [[ "$MODE" == "clip" ]]; then
      TOPIC="${{TOPIC_DEFAULT}}_Clip_${{CLIP_RANGE}}"
    elif [[ "$MODE" == "preview" ]]; then
      TOPIC="${{TOPIC_DEFAULT}}_Preview"
    else
      TOPIC="${{TOPIC_DEFAULT}}"
    fi
  fi
  EXPORT_DIR="${{LOCAL_EXPORT_ROOT}}/${{TODAY_STR}}_${{TOPIC}}"
fi

if [[ "$AUTO_POD" -eq 1 ]]; then
  CREATE_ARGS=(
    python3 "${{REPO_ROOT}}/cloud/runpod_pod.py" create
    --gpu "$POD_GPU" --cloud "$POD_CLOUD" --disk "$POD_DISK"
    --name "$POD_NAME" --image "$POD_IMAGE" --max-price "$POD_MAX_PRICE"
    --wait --timeout "$POD_TIMEOUT" --json
  )
  if [[ "$DRY_RUN" -eq 1 ]]; then
    run_cmd "${{CREATE_ARGS[@]}}" --dry-run
    HOST="root@dryrun-pod"; PORT="22222"; POD_ID="dryrun-pod"
  else
    POD_JSON="$("${{CREATE_ARGS[@]}}")"
    IFS=$'\\t' read -r POD_ID HOST PORT < <(
      python3 - "$POD_JSON" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(f"{{d['pod_id']}}\\t{{d['host']}}\\t{{d['port']}}")
PY
    )
  fi
fi

if [[ -z "$HOST" ]]; then
  echo "[ERROR] Provide --host, --auto-pod, --session-start, or --use-session." >&2; exit 2
fi

SSH_OPTS=(-p "$PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
if [[ -z "$SSH_KEY" && -f "${{HOME}}/.ssh/id_ed25519" ]]; then
  SSH_KEY="${{HOME}}/.ssh/id_ed25519"
fi
[[ -n "$SSH_KEY" ]] && SSH_OPTS+=(-i "$SSH_KEY")
RSYNC_SSH="ssh -p ${{PORT}} -o StrictHostKeyChecking=accept-new"
[[ -n "$SSH_KEY" ]] && RSYNC_SSH="${{RSYNC_SSH}} -i ${{SSH_KEY}}"

if [[ "$DO_SYNC" -eq 1 ]]; then
  log "Ensuring remote dir & rsync, then syncing repo -> ${{HOST}}:${{REMOTE_DIR}}"
  run_cmd ssh "${{SSH_OPTS[@]}}" "$HOST" "mkdir -p $(printf '%q' "$REMOTE_DIR") && (command -v rsync >/dev/null 2>&1 || (DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends rsync))"
  run_cmd rsync -az --delete \
    --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' --exclude '*.pyc' \
    --exclude '.runpod_session.json' --exclude 'build/' --exclude 'dist/' \
    -e "$RSYNC_SSH" "${{REPO_ROOT}}/" "${{HOST}}:${{REMOTE_DIR}}/"
fi

if [[ "$DO_SETUP" -eq 1 ]]; then
  SETUP_CMD="cd ${{REMOTE_DIR}} && bash cloud/setup_linux_gpu.sh"
  [[ "$CN_MIRROR" -eq 1 ]] && SETUP_CMD="${{SETUP_CMD}} --cn-mirror"
  run_cmd ssh "${{SSH_OPTS[@]}}" "$HOST" "$SETUP_CMD"
fi

if [[ "$SESSION_START" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
  python3 - "$SESSION_FILE" "$POD_ID" "$HOST" "$PORT" "$REMOTE_DIR" <<'PY'
import json, sys, time
p, pid, host, port, rdir = sys.argv[1:6]
with open(p, "w", encoding="utf-8") as fh:
    json.dump({{"pod_id": pid, "host": host, "port": int(port), "remote_dir": rdir, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}}, fh, indent=2)
PY
  log "Hot-Pod Director Session ready -> ${{SESSION_FILE}}"
fi

if [[ "$DO_RUN" -eq 1 ]]; then
  PIPE_CMD="cd ${{REMOTE_DIR}} && bash cloud/run_xhs_pipeline.sh --mode ${{MODE}} --quality ${{QUALITY}} --device ${{DEVICE}}"
  [[ -n "$CLIP_RANGE" ]] && PIPE_CMD="${{PIPE_CMD}} --clip ${{CLIP_RANGE}}"
  [[ "$CLEANUP_EXR" -eq 1 ]] && PIPE_CMD="${{PIPE_CMD}} --cleanup-exr"
  [[ "$NO_SUBS" -eq 1 ]] && PIPE_CMD="${{PIPE_CMD}} --no-subs"
  [[ -n "$WORKERS" ]] && PIPE_CMD="${{PIPE_CMD}} --workers ${{WORKERS}}"
  [[ -n "$STEP" ]] && PIPE_CMD="${{PIPE_CMD}} --step ${{STEP}}"
  [[ -n "$SPP" ]] && PIPE_CMD="${{PIPE_CMD}} --spp ${{SPP}}"
  [[ "$SKIP_COVER" -eq 1 ]] && PIPE_CMD="${{PIPE_CMD}} --skip-cover"
  [[ "$FORCE_ASSETS" -eq 1 ]] && PIPE_CMD="${{PIPE_CMD}} --force-assets"
  if [[ "$FOREGROUND" -eq 1 || "$AUTO_TERMINATE" -eq 1 ]]; then
    run_cmd ssh "${{SSH_OPTS[@]}}" "$HOST" "$PIPE_CMD"
    DO_PULL=1
  else
    TMUX_SH="bash -lc $(printf '%q' "$PIPE_CMD")"
    REMOTE_TMUX="tmux has-session -t $(printf '%q' "$TMUX_SESSION") 2>/dev/null && tmux kill-session -t $(printf '%q' "$TMUX_SESSION"); tmux new-session -d -s $(printf '%q' "$TMUX_SESSION") $(printf '%q' "$TMUX_SH")"
    run_cmd ssh "${{SSH_OPTS[@]}}" "$HOST" "$REMOTE_TMUX"
  fi
fi

if [[ "$DO_PULL" -eq 1 ]]; then
  log "Pulling remote dist/ -> ${{EXPORT_DIR}}"
  run_cmd mkdir -p "$EXPORT_DIR"
  run_cmd rsync -avz -e "$RSYNC_SSH" "${{HOST}}:${{REMOTE_DIR}}/dist/" "${{EXPORT_DIR}}/"
  if [[ "$(uname -s)" == "Darwin" && "$DRY_RUN" -eq 0 ]]; then
    chflags -R nohidden "$EXPORT_DIR" 2>/dev/null || true
  fi
  if [[ "$AUTO_TERMINATE" -eq 1 && -n "$POD_ID" ]]; then
    run_cmd python3 "${{REPO_ROOT}}/cloud/runpod_pod.py" terminate "$POD_ID"
  fi
fi
'''


def render_xhs_publish_kit(slug: str, topic: str, animal_cn: str, season_cn: str, prop_cn: str) -> str:
    """Render 100% Xiaohongshu audit-safe pure publish kit (ZERO AI/tool/model/platform words!)."""
    return f"""# 小红书发布素材包 · 《{season_cn} · {animal_cn}第一视角》纯净版

> **统一本地素材目录**：`/Users/adam/Desktop/AI/Before the Build/素材/<YYYY-MM-DD>_{topic}/`
> **内容原则**：纯实景治愈画面，无片头大字、无角落图标、无任何外部工具、站外网站或跨平台词。

---

## 一、 对应本地素材交付物

| 文件名 | 规格 | 用途 |
|---|---|---|
| `{slug}_pure_9x16.mp4` | `1080×1920` 9:16 竖屏 · 30fps · 30.0s | **主发正片**（苏醒观景 → 慢动作光影瞬间 → 近景抱持互动 → 转身归巢闭眼） |
| `cover_xhs_3x4_pure.png` | `1080×1440` 3:4 竖版静帧 | **首推封面**：双爪捧起{prop_cn}的近景瞬间 |
| `cover_xhs_3x4_slowmo.png` | `1080×1440` 3:4 竖版静帧 | **备选封面**：{season_cn}逆光慢动作飞舞瞬间 |

---

## 二、 3 套 100% 过审纯净发布套装

### 套装 A：第一视角治愈流（首推 · 主词：`{animal_cn}第一视角`）

**标题（≤20 字 · 全角 `｜` 分隔 · 前 14 字命中主词）：**
```text
{animal_cn}第一视角逛{season_cn}｜声音太治愈了
```

**正文（约 150 字 · 首段命中主词）：**
```text
🎧 强烈建议戴耳机看，这套{animal_cn}第一视角短片连脚步声和捧起{prop_cn}的细碎声响都很解压。

从温暖安静的小窝里慢慢睁开眼，外面正是{season_cn}最舒服的光线。
晃晃悠悠走过小径留下一串清晰小脚印，在逆光慢下来的一刻看空气里缓缓飘散的光点，再小心捧起眼前的{prop_cn}细细打量品尝。

30秒没有台词也没有喧闹背景音，只有干净的自然声场，下班睡前吸一口电子氧吧。

下一期想体验哪种小生命的第一视角？
A. 雨夜屋檐小猫  B. 竹林细雨青蛙  C. 深秋林间狐狸
评论区留个字母，赞最高的下一期就安排。
```

**分层标签（7 个 · 含 `#零号蓝图` + 主词）：**
```text
#零号蓝图 #{animal_cn}第一视角 #{season_cn} #治愈系短片 #{animal_cn} #自然白噪音 #戴耳机看
```

**置顶评论（发后 1 分钟自评置顶）：**
```text
先占楼！戴耳机看{animal_cn}第一视角真的太上头了，你们更喜欢脚踩小路的细碎声，还是捧起{prop_cn}那一刻的清脆动静？下期想看哪只小动物，评论区直接留名字就行。
```

---

### 套装 B：极简氛围 · 睡前高完播流（主词：`第一视角`）

**标题：**
```text
借你30秒{season_cn}第一视角｜听见自然声了
```

**正文：**
```text
借你30秒，走进{season_cn}当一只只关心光影和{prop_cn}的小{animal_cn}。

00:00 窝口慢慢睁眼看清晨微光
00:08 逆光慢动作飞舞瞬间
00:14 双爪稳稳捧起{prop_cn}细品慢尝
00:23 转身沿着来时的小脚印走回暖窝闭眼

把音量调大一点，脚步声和自然风声特别助眠。
下一期最想换哪只小动物的眼睛看世界？评论区告诉我。
```

**分层标签：**
```text
#零号蓝图 #第一视角 #{season_cn}治愈 #睡前解压 #听声辨位 #自然美学
```
"""


def render_douyin_publish_kit(slug: str, topic: str, animal_cn: str, season_cn: str, prop_cn: str) -> str:
    """Render Douyin / Bilibili reveal publish kit (explicitly contrasts with Seedance; ZERO Sora!)."""
    return f"""# 抖音 / B站 / 视频号 发布素材包 · 《{season_cn} · {animal_cn}第一视角》四阶段反差版（`--mode reveal`）

> **系列定位**：`Before the Build`（`《零号蓝图》`）纯代码造物实验室新作。
> **统一本地素材目录**：`/Users/adam/Desktop/AI/Before the Build/素材/<YYYY-MM-DD>_{topic}/`

---

## 一、 对应交付物清单

| 文件名 | 规格 | 用途 |
|---|---|---|
| `{slug}_reveal_9x16.mp4` | `1080×1920` 9:16 竖屏 · 30fps · 28.4s | **抖音 / B站主发正片**（0.20× 慢动作钩子 → 真实 Python 源码 → 线框 → 白模 → 光追成片 + 180°转身回巢） |
| `cover_douyin_9x16.png` | `1080×1920` 9:16 竖版封面 | 避让抖音顶 14% / 底 24% / 右 14% 安全区 |
| `cover_3x4_split.png` | `1080×1440` 3:4 分屏对比图 | B站动态与视频号卡片 |

---

## 二、 3 套即拿即用抖音短文案（≤2 行 · 国内锚点统一用 `Seedance`）

### 方案 1：硬核反差流（首推）
```text
不用Seedance、0建模、0实拍：纯Python物理光追算出{season_cn}{animal_cn}第一视角，连脚步和{prop_cn}声都是代码算的！
#零号蓝图 #纯代码3D #Blender #{animal_cn} #线框渲染对比
```

### 方案 2：四阶段一镜到底流
```text
从数学公式长出整片{season_cn}、动态脚印和{animal_cn}双爪：源码→线框→白模→光追一镜到底，戴耳机看！
#零号蓝图 #程序化生成 #Blender #AI编程 #治愈系动画
```

### 方案 3：系列 IP 听劝点菜流
```text
纯代码造物实验室新番：听评论区劝造了一只{season_cn}{animal_cn}，下期想看雨夜小猫、竹林青蛙还是深秋狐狸？
#零号蓝图 #纯代码造物 #{animal_cn} #AI视频 #治愈系动画
```

---

## 三、 抖音置顶评论脚本（发后 1 分钟自评置顶）

```text
给刚刷到的小伙伴划 3 个细节👇
1. 这不是 Seedance 类视频生成模型“画”出来的，而是纯 Python 驱动 Blender Cycles 物理渲染算出来的，所以能拉出像素级 1:1 对齐的线框和白模。
2. 48kHz 立体声环境音、脚步声和近景{prop_cn}清脆声全部由同一份运动轨迹实时信号合成，零外部采样。
3. 评论区点菜下一期「纯代码造物实验室」：A. 雨夜屋檐小猫  B. 竹林细雨青蛙  C. 深秋红叶狐狸，赞最高的直接安排！
```

---

## 四、 合规自检 Checklist

- [ ] **主动勾选 AI 生成声明**：抖音发布页点击 **【自主声明】→ 勾选【内容由AI生成】**。
- [ ] **原声保留**：关闭背景音乐叠加，保留 100% 48kHz 程序化 ASMR 音轨。
"""


def render_tools_playblast_py(slug: str) -> str:
    return f'''#!/usr/bin/env python3
"""Instant (< 2s) local POV + top-down HUD wireframe playblast from build/track.npz + build/audio.wav.

Usage:
  python3 tools/local_playblast.py [--track build/track.npz] [--audio build/audio.wav] [--clip 11.0-16.0] [--out dist/{slug}_playblast.mp4]
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btb_engine.cycles_core import equisolid_k  # noqa: E402


def parse_clip(spec: Optional[str], dur: float, fps: int) -> Tuple[int, int, float, float]:
    nf = int(round(dur * fps))
    if not spec:
        return 0, nf - 1, 0.0, dur
    a_s, b_s = spec.split("-", 1)
    t0, t1 = float(a_s.strip()), float(b_s.strip())
    if not (0.0 <= t0 < t1 <= dur + 1e-4):
        raise ValueError(f"--clip {{spec!r}} out of range [0, {{dur}}]")
    i0 = max(0, min(nf - 1, int(round(t0 * fps))))
    i1 = max(i0, min(nf - 1, int(round(t1 * fps))))
    return i0, i1, t0, t1


def main() -> int:
    ap = argparse.ArgumentParser(description="Instant local POV + top-down HUD wireframe playblast")
    ap.add_argument("--track", default=os.path.join(REPO_ROOT, "build", "track.npz"))
    ap.add_argument("--audio", default=os.path.join(REPO_ROOT, "build", "audio.wav"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "dist", f"{slug}_playblast.mp4"))
    ap.add_argument("--clip", default=None, help="Optional slice '<t0>-<t1>' in seconds")
    ap.add_argument("--no-audio", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    tr = dict(np.load(args.track))
    eye = tr["eye"]
    R_cam = tr["R"]
    fwd = tr["fwd"]
    slow = tr["slow"]
    lid = tr["lid"]
    steps = tr["steps"]
    prop_loc = tr["prop_loc"]
    prop_vis = tr["prop_vis"]

    nf = len(eye)
    fps = 30
    dur = nf / float(fps)
    i0, i1, t0, t1 = parse_clip(args.clip, dur, fps)

    W_POV, H_POV = 540, 960
    W_MAP = 540
    W_OUT, H_OUT = W_POV + W_MAP, H_POV
    K = equisolid_k("xhs_9x16", W_POV)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH")

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{{W_OUT}}x{{H_OUT}}", "-r", str(fps), "-i", "-",
    ]
    use_audio = (not args.no_audio) and os.path.isfile(args.audio)
    if use_audio:
        cmd += ["-ss", f"{{t0:.4f}}", "-t", f"{{(i1 - i0 + 1) / float(fps):.4f}}", "-i", args.audio, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out]

    # Precompute simple world grid & path points
    gx = np.linspace(-1.0, 6.0, 15)
    gy = np.linspace(-2.5, 2.5, 11)
    path_xy = eye[:, 1, :2]

    def proj_pt(p_w: np.ndarray, e: np.ndarray, R: np.ndarray) -> Optional[Tuple[int, int]]:
        d = p_w - e
        dist = float(np.linalg.norm(d)) + 1e-12
        z = float(d @ (-R[:, 2]))
        if z <= 0.05:
            return None
        x = float(d @ R[:, 0])
        y = float(d @ R[:, 1])
        th = math.acos(max(-1.0, min(1.0, z / dist)))
        rr = math.hypot(x, y) + 1e-12
        rp = K * math.sin(th * 0.5)
        u = int(round(W_POV * 0.5 + rp * (x / rr)))
        v = int(round(H_POV * 0.5 - rp * (y / rr)))
        if -80 <= u <= W_POV + 80 and -80 <= v <= H_POV + 80:
            return u, v
        return None

    def map_xy(x: float, y: float) -> Tuple[int, int]:
        mx = int(round(W_POV + 60 + ((x + 1.0) / 7.0) * (W_MAP - 120)))
        my = int(round(H_OUT * 0.5 - (y / 5.0) * (H_OUT * 0.72)))
        return mx, my

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    canvas = np.zeros((H_OUT, W_OUT, 3), dtype=np.uint8)

    try:
        for i in range(i0, i1 + 1):
            t_sec = i / float(fps)
            canvas[:] = (22, 24, 30)
            e = eye[i, 1]
            R = R_cam[i, 1]
            f = fwd[i, 1]

            # Left panel: POV ground grid + footsteps + hero prop
            for xval in gx[::2]:
                p0 = proj_pt(np.array([xval, -2.0, 0.0]), e, R)
                p1 = proj_pt(np.array([xval, +2.0, 0.0]), e, R)
                if p0 and p1:
                    cv2.line(canvas, p0, p1, (45, 55, 68), 1, cv2.LINE_8)
            for yval in gy[::2]:
                p0 = proj_pt(np.array([-0.5, yval, 0.0]), e, R)
                p1 = proj_pt(np.array([5.5, yval, 0.0]), e, R)
                if p0 and p1:
                    cv2.line(canvas, p0, p1, (45, 55, 68), 1, cv2.LINE_8)

            # Active footsteps in POV & map
            for row in steps:
                if row[0] <= t_sec:
                    sp = proj_pt(np.array([row[1], row[2], 0.01]), e, R)
                    if sp:
                        cv2.circle(canvas, sp, 5, (235, 195, 90), -1, cv2.LINE_8)
                    cv2.circle(canvas, map_xy(row[1], row[2]), 4, (235, 195, 90), -1, cv2.LINE_8)

            if float(prop_vis[i]) > 0.5:
                pp = proj_pt(prop_loc[i, 1], e, R)
                if pp:
                    cv2.circle(canvas, pp, 14, (120, 230, 150), 2, cv2.LINE_8)
                    cv2.putText(canvas, "PROP", (pp[0] - 18, pp[1] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 240, 170), 1)
                cv2.circle(canvas, map_xy(float(prop_loc[i, 1, 0]), float(prop_loc[i, 1, 1])), 6, (120, 230, 150), -1, cv2.LINE_8)

            # Eyelid veil
            lval = float(lid[i])
            if lval > 0.02:
                bar_h = int(round(H_POV * 0.48 * lval))
                canvas[:bar_h, :W_POV] = (8, 8, 10)
                canvas[H_POV - bar_h :, :W_POV] = (8, 8, 10)

            # Right panel: Top-down trajectory map + gaze arrow
            cv2.line(canvas, (W_POV, 0), (W_POV, H_OUT), (70, 80, 96), 2)
            pts_map = np.array([map_xy(float(p[0]), float(p[1])) for p in path_xy[::3]], dtype=np.int32)
            cv2.polylines(canvas, [pts_map], False, (80, 110, 145), 2, cv2.LINE_8)
            cur_m = map_xy(float(e[0]), float(e[1]))
            gaze_m = map_xy(float(e[0] + f[0] * 0.65), float(e[1] + f[1] * 0.65))
            cv2.circle(canvas, cur_m, 7, (70, 220, 255), -1, cv2.LINE_8)
            cv2.arrowedLine(canvas, cur_m, gaze_m, (70, 220, 255), 2, cv2.LINE_8, tipLength=0.3)

            # HUD telemetry
            tag = f"f{{i+1:04d}} t={{t_sec:5.2f}}s slow={{float(slow[i]):.2f}}x lid={{lval:.2f}}"
            cv2.putText(canvas, tag, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 248), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"TOP-DOWN | {slug}", (W_POV + 18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (190, 210, 235), 1, cv2.LINE_AA)
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()

    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {{rc}}")
    dt = time.perf_counter() - t_start
    print(f"[playblast] Wrote {{args.out}} ({{i1 - i0 + 1}}f in {{dt:.2f}}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_tools_contact_sheet_py() -> str:
    return r'''#!/usr/bin/env python3
"""Generate a 4x3 dark-slate storyboard contact sheet from any MP4 video (PIL + ffprobe + ffmpeg)."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import List

from PIL import Image, ImageDraw


def _probe_duration(video_path: str) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 30.0
    out = subprocess.check_output(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", video_path],
        text=True,
    ).strip()
    return max(0.1, float(out))


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a 4x3 dark-slate storyboard contact sheet")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--tile-w", type=int, default=360)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH")

    dur = _probe_duration(args.video)
    n_tiles = args.cols * args.rows
    times = [dur * (k + 0.5) / float(n_tiles) for k in range(n_tiles)]

    with tempfile.TemporaryDirectory() as tmp:
        def _grab(idx: int) -> str:
            dst = os.path.join(tmp, f"t_{idx:02d}.png")
            subprocess.run(
                [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{times[idx]:.3f}", "-i", args.video, "-frames:v", "1", dst],
                check=True,
            )
            return dst

        with ThreadPoolExecutor(max_workers=min(6, n_tiles)) as ex:
            paths: List[str] = list(ex.map(_grab, range(n_tiles)))

        imgs = [Image.open(p).convert("RGB") for p in paths]
        aspect = imgs[0].height / max(imgs[0].width, 1)
        tw = int(args.tile_w)
        th = max(2, int(round(tw * aspect)))
        pad = 16
        hdr = 56
        cw = args.cols * tw + (args.cols + 1) * pad
        ch = hdr + args.rows * th + (args.rows + 1) * pad

        sheet = Image.new("RGB", (cw, ch), (18, 22, 29))
        draw = ImageDraw.Draw(sheet)
        title = args.title or os.path.basename(args.video)
        draw.text((pad, 18), f"{title}  |  {dur:.2f}s  ({args.cols}x{args.rows})", fill=(230, 236, 245))

        for k, im in enumerate(imgs):
            r, c = divmod(k, args.cols)
            x0 = pad + c * (tw + pad)
            y0 = hdr + pad + r * (th + pad)
            tile = im.resize((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(tile, (x0, y0))
            draw.rectangle([x0 + 6, y0 + 6, x0 + 98, y0 + 26], fill=(10, 14, 20))
            draw.text((x0 + 12, y0 + 10), f"t={times[k]:5.2f}s", fill=(120, 235, 220))

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        sheet.save(args.out)
    print(f"[contact_sheet] Wrote {args.out} ({cw}x{ch})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_tools_m3_audit_py() -> str:
    return r'''#!/usr/bin/env python3
"""Automated M3 Choreography & 48kHz Audio Gate Audit powered by `btb_engine`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from btb_engine.audio_bus import verify_audio_sync  # noqa: E402
from btb_engine.choreo import assert_loop_continuity, assert_zero_moonwalk  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated M3 track + 48kHz audio audit")
    ap.add_argument("--track", default=os.path.join(REPO_ROOT, "build", "track.npz"))
    ap.add_argument("--audio", default=os.path.join(REPO_ROOT, "build", "audio.wav"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "build", "m3_audit.json"))
    ap.add_argument("--max-offset-ms", type=float, default=5.0)
    args = ap.parse_args()

    tr = dict(np.load(args.track))
    issues: List[str] = []

    required_keys = ("eye", "R", "fwd", "tau", "slow", "lid", "steps", "prop_loc", "prop_quat", "prop_vis")
    for k in required_keys:
        if k not in tr:
            issues.append(f"Missing track key: {k}")
        elif not np.all(np.isfinite(tr[k])):
            issues.append(f"Track key {k} contains NaN/Inf")

    eye = tr["eye"]
    R = tr["R"]
    fwd = tr["fwd"]
    tau = tr["tau"]
    slow = tr["slow"]
    lid = tr["lid"]
    steps = tr["steps"]

    if len(eye) != 900:
        issues.append(f"Expected 900 frames, got {len(eye)}")
    if not bool(np.all(np.diff(tau.ravel()) > 0.0)):
        issues.append("tau is not strictly monotonically increasing")

    # Orthonormality check on center shutter rotations
    RtR = np.einsum("nji,njk->nik", R[:, 1], R[:, 1])
    orth_err = float(np.max(np.abs(RtR - np.eye(3)[None, :, :])))
    if orth_err > 1e-5:
        issues.append(f"Camera R orthogonality error {orth_err:.2e} > 1e-5")

    moonwalk_res: Dict[str, Any] = {}
    try:
        moonwalk_res = assert_zero_moonwalk(eye, fwd, fps=30.0)
    except AssertionError as exc:
        issues.append(str(exc))
        moonwalk_res = {"ok": False, "error": str(exc)}

    loop_res: Dict[str, Any] = {}
    try:
        loop_res = assert_loop_continuity(eye, fwd, lid)
    except AssertionError as exc:
        issues.append(str(exc))
        loop_res = {"ok": False, "error": str(exc)}

    event_times: List[float] = []
    if len(steps):
        event_times.extend(float(v) for v in steps[:, 0])
    if "pluck_pop_time" in tr:
        event_times.append(float(np.asarray(tr["pluck_pop_time"]).ravel()[0]))
    if "peel_times" in tr:
        event_times.extend(float(v) for v in np.asarray(tr["peel_times"]).ravel())
    if "bite_times" in tr:
        event_times.extend(float(v) for v in np.asarray(tr["bite_times"]).ravel())

    audio_res = verify_audio_sync(args.audio, event_times, max_offset_ms=args.max_offset_ms)
    if not audio_res["ok"]:
        issues.append(
            f"Audio sync/format failed (sr={audio_res['sample_rate']}, peak={audio_res['peak_dbfs']}dBFS, "
            f"max_offset={audio_res['max_abs_offset_ms']}ms)"
        )

    report = {
        "ok": len(issues) == 0,
        "frames": int(len(eye)),
        "min_slow": round(float(np.min(slow)), 4),
        "orth_err": orth_err,
        "moonwalk": moonwalk_res,
        "loop": loop_res,
        "audio": audio_res,
        "issues": issues,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    status = "PASS" if report["ok"] else "FAIL"
    print(
        f"[m3_audit] {status} | frames={report['frames']} | min_slow={report['min_slow']}x | "
        f"moonwalk_min_dot={moonwalk_res.get('min_dot')} | loop_eye_mm={loop_res.get('eye_err_m', 0)*1000:.2f} | "
        f"audio_max_offset={audio_res['max_abs_offset_ms']}ms peak={audio_res['peak_dbfs']}dBFS"
    )
    if issues:
        for iss in issues:
            print(f"  - {iss}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_tools_compliance_lint_py() -> str:
    return r'''#!/usr/bin/env python3
"""Automated XHS / Douyin Publish-Kit & Cycles Code Compliance Linter.

Checks:
  1. `xhs/XHS_PUBLISH_KIT.md`: ZERO forbidden AI/tool/model/platform words.
  2. `xhs/DOUYIN_PUBLISH_KIT.md`: Uses `Seedance` and contains ZERO `Sora`.
  3. All Python files under `src/`: ZERO `ShaderNodeAmbientOcclusion`.
"""
from __future__ import annotations

import os
import re
import sys
from typing import List

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

XHS_FORBIDDEN_WORDS = (
    "python",
    "blender",
    "cycles",
    "github",
    "runpod",
    "rtx",
    "4090",
    "seedance",
    "sora",
    "opus",
    "claude",
    "gpt",
    "openai",
    "抖音",
    "b站",
    "bilibili",
    "纯代码",
    "代码",
    "源码",
    "渲染",
    "算法",
    "大模型",
    "人工智能",
)


def _strip_local_path_header(text: str) -> str:
    # Allow the canonical macOS local directory hint line (> **统一本地素材目录**...)
    lines = []
    for ln in text.splitlines():
        if "统一本地素材目录" in ln:
            continue
        lines.append(ln)
    return "\n".join(lines)


def main() -> int:
    issues: List[str] = []

    xhs_path = os.path.join(REPO_ROOT, "xhs", "XHS_PUBLISH_KIT.md")
    if not os.path.isfile(xhs_path):
        issues.append(f"Missing {xhs_path}")
    else:
        raw_xhs = _strip_local_path_header(open(xhs_path, "r", encoding="utf-8").read())
        low_xhs = raw_xhs.lower()
        for w in XHS_FORBIDDEN_WORDS:
            if w in low_xhs:
                issues.append(f"XHS_PUBLISH_KIT.md contains forbidden word: {w!r}")
        if re.search(r"(?<![a-zA-Z])ai(?![a-zA-Z])", low_xhs):
            issues.append("XHS_PUBLISH_KIT.md contains forbidden standalone word: 'AI'")

    dy_path = os.path.join(REPO_ROOT, "xhs", "DOUYIN_PUBLISH_KIT.md")
    if not os.path.isfile(dy_path):
        issues.append(f"Missing {dy_path}")
    else:
        raw_dy = open(dy_path, "r", encoding="utf-8").read()
        if "Seedance" not in raw_dy:
            issues.append("DOUYIN_PUBLISH_KIT.md must reference 'Seedance' as domestic anchor")
        if re.search(r"\bsora\b", raw_dy, flags=re.IGNORECASE):
            issues.append("DOUYIN_PUBLISH_KIT.md contains forbidden word 'Sora' (use 'Seedance')")

    src_dir = os.path.join(REPO_ROOT, "src")
    if os.path.isdir(src_dir):
        for root, _, files in os.walk(src_dir):
            for fn in files:
                if fn.endswith(".py"):
                    fp = os.path.join(root, fn)
                    txt = open(fp, "r", encoding="utf-8").read()
                    if "ShaderNodeAmbientOcclusion" in txt:
                        issues.append(f"{fp} contains forbidden ShaderNodeAmbientOcclusion")

    if issues:
        print("[compliance_lint] FAIL:", file=sys.stderr)
        for iss in issues:
            print(f"  - {iss}", file=sys.stderr)
        return 1

    print("[compliance_lint] PASS: XHS pure copy clean (0 forbidden words), Douyin uses Seedance (0 Sora), 0 AO nodes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_tools_lookdev_gate_py() -> str:
    return r'''#!/usr/bin/env python3
"""Thin CLI wrapper around `btb_engine.lookdev_gate` for Reference-First Photorealism Auditing.

Usage:
  python3 tools/lookdev_gate.py audit <img.png> [--mode macro_forest|wet_stream|snow_sunlit] [--json]
  python3 tools/lookdev_gate.py compare --refs r1.png --renders c1.png --out board.png
"""
from __future__ import annotations

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from btb_engine.lookdev_gate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_tools_qa_delivery_py() -> str:
    return r'''#!/usr/bin/env python3
"""Thin CLI wrapper around `btb_engine.qa_delivery` (loop seam, flicker, & BS.1770-4 audio audit).

Usage:
  python3 tools/qa_delivery.py seam <first.png> <second.png> <last.png> [--json]
  python3 tools/qa_delivery.py flicker <f1.png> <f2.png> <f3.png> ... [--cuts 10] [--json]
  python3 tools/qa_delivery.py audio <master.wav> [--seam-wave seam.png] [--json]
"""
from __future__ import annotations

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from btb_engine.qa_delivery import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
'''
