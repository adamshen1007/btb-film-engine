"""Content-Addressed Atomic Asset Cache (`AssetCache`, Blender-5.1-Python import-safe).

Uses ONLY Python stdlib + NumPy:
  - Deterministic SHA-256 keys (`make_key(name, version, **parts)`)
  - Crash-safe atomic writes (`.tmp` + `os.replace`)
  - `.npz` array storage, `.json` metadata storage, `.bin` raw byte storage
  - Automatic LRU touch on reads and `prune_lru(max_bytes)` eviction
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


def _canonicalize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return str(obj)
        return round(obj, 12)
    if isinstance(obj, np.generic):
        return _canonicalize(obj.item())
    if isinstance(obj, np.ndarray):
        h = hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest()
        return {"__ndarray__": True, "dtype": str(obj.dtype), "shape": list(obj.shape), "sha256": h}
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes__": True, "sha256": hashlib.sha256(bytes(obj)).hexdigest()}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    return str(obj)


class AssetCache:
    """SHA-256 content-addressed atomic disk cache with LRU pruning."""

    def __init__(self, root_dir: str) -> None:
        self.root_dir = os.path.abspath(root_dir)
        os.makedirs(self.root_dir, exist_ok=True)

    @staticmethod
    def make_key(name: str, version: Union[str, int], **parts: Any) -> str:
        """Compute deterministic SHA-256 hex digest over `(name, version, parts)`."""
        payload = {
            "name": str(name),
            "version": str(version),
            "parts": _canonicalize(parts),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _path_for(self, key: str, ext: str) -> str:
        clean_key = str(key).strip()
        if not clean_key or "/" in clean_key or "\\" in clean_key or ".." in clean_key:
            raise ValueError(f"Invalid cache key: {key!r}")
        subdir = os.path.join(self.root_dir, clean_key[:2])
        os.makedirs(subdir, exist_ok=True)
        return os.path.join(subdir, f"{clean_key}.{ext.lstrip('.')}")

    @staticmethod
    def _touch(path: str) -> None:
        try:
            now = time.time()
            os.utime(path, (now, now))
        except OSError:
            pass

    @staticmethod
    def _atomic_write_bytes(target_path: str, data: bytes) -> str:
        parent = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".btb_cache_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return target_path

    # ------------------------------------------------------------------ Typed Store / Fetch
    def put_bytes(self, key: str, data: Union[bytes, bytearray]) -> str:
        dst = self._path_for(key, "bin")
        return self._atomic_write_bytes(dst, bytes(data))

    def get_bytes(self, key: str) -> Optional[bytes]:
        dst = self._path_for(key, "bin")
        if not os.path.isfile(dst):
            return None
        self._touch(dst)
        with open(dst, "rb") as fh:
            return fh.read()

    def put_json(self, key: str, obj: Any) -> str:
        dst = self._path_for(key, "json")
        raw = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return self._atomic_write_bytes(dst, raw)

    def get_json(self, key: str) -> Optional[Any]:
        dst = self._path_for(key, "json")
        if not os.path.isfile(dst):
            return None
        self._touch(dst)
        with open(dst, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def put_array(
        self,
        key: str,
        data: Union[np.ndarray, Dict[str, np.ndarray]],
        *,
        compressed: bool = False,
    ) -> str:
        """Atomically store a NumPy ndarray or dict of ndarrays as `.npz`."""
        dst = self._path_for(key, "npz")
        parent = os.path.dirname(os.path.abspath(dst))
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".btb_cache_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "wb") as fh:
                arrays = data if isinstance(data, dict) else {"arr_0": np.asarray(data)}
                if compressed:
                    np.savez_compressed(fh, **arrays)
                else:
                    np.savez(fh, **arrays)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, dst)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return dst

    def get_array(self, key: str) -> Optional[Union[np.ndarray, Dict[str, np.ndarray]]]:
        """Load cached `.npz`; returns single ndarray if stored via single array, else dict of ndarrays."""
        dst = self._path_for(key, "npz")
        if not os.path.isfile(dst):
            return None
        self._touch(dst)
        with np.load(dst, allow_pickle=False) as z:
            keys = list(z.files)
            if keys == ["arr_0"]:
                return z["arr_0"].copy()
            return {k: z[k].copy() for k in keys}

    def has(self, key: str, ext: Optional[str] = None) -> bool:
        exts = (ext,) if ext else ("npz", "json", "bin")
        for e in exts:
            if os.path.isfile(self._path_for(key, e)):
                return True
        return False

    def _iter_entries(self) -> List[Tuple[float, int, str]]:
        entries: List[Tuple[float, int, str]] = []
        if not os.path.isdir(self.root_dir):
            return entries
        for root, _, files in os.walk(self.root_dir):
            for fn in files:
                if fn.startswith(".btb_cache_") and fn.endswith(".tmp"):
                    continue
                fp = os.path.join(root, fn)
                try:
                    st = os.stat(fp)
                except OSError:
                    continue
                entries.append((float(st.st_mtime), int(st.st_size), fp))
        return entries

    def stats(self) -> Dict[str, int]:
        entries = self._iter_entries()
        return {
            "entry_count": len(entries),
            "total_bytes": sum(sz for _, sz, _ in entries),
        }

    def prune_lru(self, max_bytes: int) -> Dict[str, int]:
        """Evict least-recently-used entries until total cache size `<= max_bytes`."""
        limit = max(0, int(max_bytes))
        entries = self._iter_entries()
        entries.sort(key=lambda item: (item[0], item[2]))  # oldest mtime first
        total = sum(sz for _, sz, _ in entries)
        evicted = 0
        freed = 0

        for _, sz, fp in entries:
            if total <= limit:
                break
            try:
                os.unlink(fp)
                total -= sz
                freed += sz
                evicted += 1
            except OSError:
                continue

        return {
            "evicted_count": evicted,
            "freed_bytes": freed,
            "remaining_bytes": max(0, total),
        }


__all__ = ["AssetCache"]
