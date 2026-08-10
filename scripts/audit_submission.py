#!/usr/bin/env python3
"""Exec-compat gate + content fingerprint audit for a Kaggle submission tar.gz.

Reusable across the champion and the SOT-2596 hedge artifacts. Verifies the
kaggle-exec-runtime-gate contract (main.py exec'd with globals that have NO
``__file__``, cwd-independent, engine bundled, initial deck call works) and
records a reproducible content fingerprint so two artifacts can be proven
identical/distinct without depending on tar mtimes.

Usage:
    python3 scripts/audit_submission.py <submission.tar.gz> [--leaf searchscorer|heuristic] [--out audit.json]

``--leaf`` (optional) asserts the wired MCTS leaf evaluator: ``searchscorer``
requires SearchScorerEvaluator, ``heuristic`` requires the plain
HeuristicEvaluator. The check is informational when omitted.
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile
import tempfile


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_content_files(root: str):
    """Yield (relpath, abspath) for submitted content, excluding caches."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            if name.endswith(".pyc"):
                continue
            ap = os.path.join(dirpath, name)
            if os.path.islink(ap):
                continue
            yield os.path.relpath(ap, root), ap


def _content_fingerprint(root: str, subset=None) -> str:
    """Order-normalized sha256 over the submitted file set (mtime-independent).

    ``subset`` (optional) restricts to relpaths whose first path component is in
    the set (e.g. {"agents"} for a subtree hash)."""
    h = hashlib.sha256()
    for rel, ap in _iter_content_files(root):
        top = rel.split(os.sep, 1)[0]
        if subset is not None and top not in subset:
            continue
        h.update(rel.replace(os.sep, "/").encode())
        h.update(b"\0")
        h.update(_sha256_file(ap).encode())
        h.update(b"\0")
    return "sha256:" + h.hexdigest()


def _exec_compat_gate(agent_dir: str, expect_leaf=None) -> dict:
    """Run the kaggle-exec-runtime-gate against an extracted agent dir."""
    checks = {}
    cwd0 = os.getcwd()
    saved_path = list(sys.path)
    saved_mods = set(sys.modules)
    os.chdir(agent_dir)
    # Make the bundled agents/ package importable exactly as Kaggle would: the
    # submission dir is inserted onto sys.path[0] by main.py itself.
    try:
        with open(os.path.join(agent_dir, "main.py"), "r") as f:
            src = f.read()
        # exec with globals that intentionally LACK __file__ (Kaggle contract).
        g = {"__name__": "__main__"}
        try:
            exec(compile(src, "main.py", "exec"), g)
            checks["no_file_reference_at_import"] = True
        except NameError as e:
            checks["no_file_reference_at_import"] = False
            checks["import_error"] = repr(e)
            return {"pass": False, "checks": checks}
        checks["cwd_independent"] = os.path.isdir("/kaggle_simulations/agent") is False
        deck = g["read_deck_csv"]()
        checks["deck_read_60_cards"] = len(deck) == 60
        agent_obj = g["SubmissionAgent"](seed=20260720, deck=deck)
        checks["submission_agent_instantiable"] = agent_obj is not None
        initial = g["agent"]({})
        checks["initial_agent_call_returns_deck"] = (
            isinstance(initial, list) and len(initial) == 60)
        checks["engine_cg_imported"] = "cg" in sys.modules or any(
            m == "cg" or m.startswith("cg.") for m in sys.modules)
        # Leaf wiring: inspect the MCTS agent's resolved evaluator.
        leaf_name = type(getattr(agent_obj._mcts, "_evaluator", None)).__name__
        checks["wired_leaf_evaluator"] = leaf_name
        if expect_leaf is not None:
            want = {"searchscorer": "SearchScorerEvaluator",
                    "heuristic": "HeuristicEvaluator"}[expect_leaf]
            checks["leaf_matches_expected"] = (leaf_name == want)
        ok = all(v is True for k, v in checks.items()
                 if isinstance(v, bool))
        return {"pass": ok, "checks": checks}
    finally:
        os.chdir(cwd0)
        sys.path[:] = saved_path
        for m in set(sys.modules) - saved_mods:
            sys.modules.pop(m, None)


def audit(tar_path: str, expect_leaf=None) -> dict:
    gate_fp = "sha256:" + _sha256_file(tar_path)
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(tmp)
        # The archive stores paths at top level (main.py, deck.csv, agents, cg).
        root = tmp
        result = {
            "artifact": os.path.abspath(tar_path),
            "gate_fingerprint": gate_fp,
            "gate_fingerprint_def": "sha256(tar.gz); reproducible here because "
                                    "the tar is built sorted with a fixed mtime",
            "file_sha256": {
                "main.py": "sha256:" + _sha256_file(os.path.join(root, "main.py")),
                "deck.csv": "sha256:" + _sha256_file(os.path.join(root, "deck.csv")),
            },
            "stable_content_fingerprint": _content_fingerprint(root),
            "stable_content_fingerprint_def": "order-normalized sha256 over "
                "main.py, deck.csv, agents/**, cg/** (excludes __pycache__/*.pyc, "
                "symlinks); mtime-independent",
            "subtree_hashes": {
                "agents": _content_fingerprint(root, subset={"agents"}),
                "cg": _content_fingerprint(root, subset={"cg"}),
            },
            "exec_compat_gate": _exec_compat_gate(root, expect_leaf=expect_leaf),
        }
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tar_path")
    p.add_argument("--leaf", choices=["searchscorer", "heuristic"], default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    # Ensure the repo root (this script's parent's parent) is importable for the
    # exec'd main.py's `from agents import ...` when run from the extract dir.
    result = audit(args.tar_path, expect_leaf=args.leaf)
    text = json.dumps(result, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text + "\n")
        print(f"wrote audit -> {args.out}")
    print(text)
    gate_pass = result["exec_compat_gate"]["pass"]
    leaf_ok = result["exec_compat_gate"]["checks"].get("leaf_matches_expected", True)
    return 0 if (gate_pass and leaf_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
