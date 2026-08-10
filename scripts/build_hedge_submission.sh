#!/bin/bash
# Build the INDEPENDENT-METHOD HEDGE submission artifact (SOT-2596).
#
# The hedge is the champion determinized-MCTS agent with the opt-in
# SearchScorer static-evaluation leaf turned ON (SOT-2559/2577, merged &
# default-OFF). Its play behaviour is METHOD-INDEPENDENT of the champion: a
# different leaf-value function (attribute-only attacker-readiness /
# board-resilience / prize-pressure terms) drives MCTS leaf evaluation.
#
# It NEVER touches the champion's shipped main.py / deck.csv. Instead it
# GENERATES a hedge main.py by inserting a single key into FABLE_CONFIG:
#     "leaf_scorer": "searchscorer",
# and packages that generated file (+ the byte-identical champion deck.csv,
# agents/, cg/) into submission_hedge.tar.gz. The champion working tree is left
# untouched, so `git diff --exit-code main.py deck.csv` stays clean.
#
# The tar is built reproducibly (sorted names, fixed mtime/owner) so the gate
# fingerprint sha256(submission_hedge.tar.gz) is stable across rebuilds.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$REPO/.hedge_build"
ARCHIVE="$REPO/submission_hedge.tar.gz"
LEAF_SPEC="${HEDGE_LEAF_SCORER:-searchscorer}"

for required in main.py deck.csv agents cg; do
  if [ ! -e "$REPO/$required" ]; then
    echo "missing required submission path: $required" >&2
    exit 1
  fi
done

# Regenerate a clean build dir.
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# Generate the hedge main.py: champion main.py + leaf_scorer key in FABLE_CONFIG.
python3 - "$REPO/main.py" "$BUILD_DIR/main.py" "$LEAF_SPEC" <<'PY'
import sys
src, dst, leaf = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(src, "r").read()
marker = "FABLE_CONFIG = {\n"
if marker not in text:
    raise SystemExit("FABLE_CONFIG opener not found in champion main.py")
inject = '    "leaf_scorer": "%s",  # SOT-2596 hedge: opt-in SearchScorer leaf ON\n' % leaf
if '"leaf_scorer"' in text:
    raise SystemExit("champion main.py already sets leaf_scorer; refusing to double-inject")
text = text.replace(marker, marker + inject, 1)
open(dst, "w").write(text)
print("generated hedge main.py with leaf_scorer=%r" % leaf)
PY

# The remaining files are byte-identical to the champion package.
cp "$REPO/deck.csv" "$BUILD_DIR/deck.csv"
# cg/ and agents/ may contain symlinks to the shared runtime; deref contents.
cp -rL "$REPO/agents" "$BUILD_DIR/agents"
cp -rL "$REPO/cg" "$BUILD_DIR/cg"

# Strip caches so the package matches build_submission.sh's exclusions.
find "$BUILD_DIR" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$BUILD_DIR" -name '*.pyc' -delete 2>/dev/null || true

# Reproducible tar (sorted, fixed mtime/owner) so the gate fingerprint is stable.
tar --sort=name --mtime='UTC 2020-01-01' --owner=0 --group=0 --numeric-owner \
  -C "$BUILD_DIR" -czf "$ARCHIVE" \
  main.py deck.csv agents cg
gzip -t "$ARCHIVE"

listing="$(mktemp)"
trap 'rm -f -- "$listing"' EXIT
tar -tzf "$ARCHIVE" > "$listing"
grep -Fx 'main.py' "$listing" >/dev/null
grep -Fx 'deck.csv' "$listing" >/dev/null
if grep -E '(^|/)(\.env($|\.)|\.git/|vendor/|tests/|eval/|venv/|access_token|kaggle\.json|__pycache__/|.*\.pyc$)' "$listing"; then
  echo "hedge submission contains a forbidden path" >&2
  exit 1
fi

echo "hedge submission archive: $ARCHIVE"
echo "gate_fingerprint(sha256): $(sha256sum "$ARCHIVE" | cut -d' ' -f1)"
