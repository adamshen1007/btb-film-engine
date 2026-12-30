"""Lightweight Searchable API Catalog for `btb_engine` (stdlib only — zero external deps).

CLI:
  python3 -m btb_engine.catalog [query] [--limit 20] [--json]
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

CATALOG_MODULES: Tuple[str, ...] = (
    "btb_engine.choreo",
    "btb_engine.grasp",
    "btb_engine.cycles_core",
    "btb_engine.materials",
    "btb_engine.particles",
    "btb_engine.realism",
    "btb_engine.lookdev_session",
    "btb_engine.asset_cache",
    "btb_engine.audio_bus",
    "btb_engine.lookdev_gate",
    "btb_engine.qa_delivery",
    "btb_engine.scaffold",
    "btb_engine.catalog",
)


def _collect_entries() -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for mod_name in CATALOG_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue

        exported = getattr(mod, "__all__", None)
        names = list(exported) if exported is not None else [n for n in dir(mod) if not n.startswith("_")]
        seen = set()
        for name in names:
            if name in seen or name.startswith("_"):
                continue
            seen.add(name)
            obj = getattr(mod, name, None)
            if obj is None:
                continue
            if not (inspect.isfunction(obj) or inspect.isclass(obj)):
                continue
            # Skip symbols simply re-imported from other modules unless explicitly listed in __all__
            if exported is None and getattr(obj, "__module__", "") != mod_name:
                continue
            try:
                sig = str(inspect.signature(obj))
            except (TypeError, ValueError):
                sig = "()"
            full_doc = inspect.getdoc(obj) or ""
            summary = full_doc.splitlines()[0].strip() if full_doc else ""
            entries.append(
                {
                    "module": mod_name,
                    "name": name,
                    "qualname": f"{mod_name}.{name}",
                    "kind": "class" if inspect.isclass(obj) else "function",
                    "signature": f"{name}{sig}",
                    "doc": summary,
                    "_full_doc": full_doc.lower(),
                }
            )
    return entries


def search_catalog(query: str = "", limit: int = 20) -> List[Dict[str, Any]]:
    """Introspect and search `btb_engine` public functions & classes with signatures and docstrings."""
    entries = _collect_entries()
    tokens = [tok.strip().lower() for tok in str(query).split() if tok.strip()]

    scored: List[Tuple[int, str, Dict[str, Any]]] = []
    for e in entries:
        if not tokens:
            score = 1
        else:
            name_l = e["name"].lower()
            mod_l = e["module"].lower()
            sig_l = e["signature"].lower()
            doc_l = e["_full_doc"]
            haystack = f"{mod_l} {name_l} {sig_l} {doc_l}"
            if not all(tok in haystack for tok in tokens):
                continue
            score = 0
            for tok in tokens:
                if tok == name_l:
                    score += 100
                elif tok in name_l:
                    score += 40
                if tok in mod_l:
                    score += 20
                if tok in sig_l:
                    score += 10
                if tok in doc_l:
                    score += 5
        clean = {k: v for k, v in e.items() if not k.startswith("_")}
        scored.append((score, clean["qualname"], clean))

    scored.sort(key=lambda item: (-item[0], item[1]))
    cap = max(1, int(limit))
    return [item[2] for item in scored[:cap]]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Search btb_engine public functions and classes")
    ap.add_argument("query", nargs="?", default="", help="Optional space-separated search keywords")
    ap.add_argument("--limit", type=int, default=20, help="Max results (default: 20)")
    ap.add_argument("--json", action="store_true", help="Output structured JSON")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    results = search_catalog(query=args.query, limit=args.limit)
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0
    if not results:
        print(f"[catalog] No matches for {args.query!r}")
        return 0
    for r in results:
        print(f"[{r['kind']}] {r['module']}.{r['signature']}")
        if r["doc"]:
            print(f"    {r['doc']}")
    return 0


__all__ = ["CATALOG_MODULES", "search_catalog", "build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
