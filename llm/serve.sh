#!/usr/bin/env bash
# Fetch the model files if they are missing, then serve. `prepare` stops after
# the fetch. docs/llm.md
set -euo pipefail
. /app/versions.env

fetch() { # <file> <sha256>
  local out=/models/$1
  [[ -f $out ]] && return
  echo "downloading $1"
  curl -fL --retry 5 -C - ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} -o "$out.part" "$HF_BASE/$1"
  echo "$2  $out.part" | sha256sum -c --quiet || { echo "$1.part is damaged: delete it and retry" >&2; exit 1; }
  mv "$out.part" "$out"
}
fetch "$TARGET" "$TARGET_SHA"
fetch "$DRAFT" "$DRAFT_SHA"
[[ ${1:-} == prepare ]] && exit

# Tuning from glimmer-turbo's run.sh. Tree drafts need exactly one slot (-np 1).
export SPEC_TREE_N=32 SPEC_TREE_GROW=0.01,0.5,0.8,0.1
exec /app/bin/llama-server --host 0.0.0.0 --port 8000 --alias muse-glimmer --metrics \
  -m "/models/$TARGET" -ngl 999 -fa on -np 1 -c "$MAX_LEN" -b 1536 -ctk q8_0 -ctv q8_0 \
  --model-draft "/models/$DRAFT" -ngld 999 --spec-type draft-dflash --spec-draft-n-max 15 \
  --jinja --temp 1.0 --top-p 0.95 --top-k 64
