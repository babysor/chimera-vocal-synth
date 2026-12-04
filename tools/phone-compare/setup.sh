#!/usr/bin/env bash
# Experiment 166 setup: a second phoneme recogniser next to the current judge.
# Nothing here touches tools/phone-post/ or any judge. Model weights live in
# caches, never in git. KoelLabs/xlsr-english-01 is gated AGPL-3.0: accepting
# its terms and logging in are the account holder's actions, not this script's.
set -euo pipefail

cache="$HOME/.cache/chimera-phone-compare"
mkdir -p "$cache"
venv="$cache/.venv"
[ -x "$venv/bin/python" ] || uv venv -q --python 3.12 "$venv"
# CPU torch is enough for the phase-1 clips (14 short wavs); the install is
# still ~0.8 GB, which is why this is a setup step and not part of compare.py.
uv pip install -q --python "$venv/bin/python" \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1"
uv pip install -q --python "$venv/bin/python" \
  "transformers==4.46.3" "onnxruntime==1.32.0" "numpy" "huggingface_hub"
py="$venv/bin/python"

# The current judge's weights, reused read-only. Its own setup checks sha256.
if [ ! -f "$HOME/.cache/chimera-phone/phonemes_int8.onnx" ]; then
  echo "meta weights missing: run tools/phone-post/setup.sh first" >&2
  exit 1
fi

# HuBERT-base phoneme CTC, int8 ONNX (Apache-2.0). The fixed second recogniser.
# Weights never go in git. sha256 pinned the same way as tools/phone-post/setup.sh.
hubert="$cache/hubert"
mkdir -p "$hubert"
sum=87d0debefeef6ebbc2b5e5bcdafeeebf171714c424abe517c66cedac198eba06
if [ ! -f "$hubert/hubert_phoneme_int8.onnx" ]; then
  src="$HOME/.cache/chimera-xcheck/hubert/hubert_phoneme_int8.onnx"
  if [ -f "$src" ] && [ "$(sha256sum "$src" | cut -d' ' -f1)" = "$sum" ]; then
    cp "$src" "$hubert/hubert_phoneme_int8.onnx"
    cp "$HOME/.cache/chimera-xcheck/hubert/vocab.json" "$hubert/vocab.json"
  else
    curl -fsSL -o "$hubert/hubert_phoneme_int8.onnx" \
      "https://huggingface.co/ron-jo/hubert-base-phoneme-en-onnx/resolve/main/hubert_phoneme_int8.onnx"
    curl -fsSL -o "$hubert/vocab.json" \
      "https://huggingface.co/Peacockery/hubert-base-phoneme-en/resolve/main/vocab.json"
  fi
fi
got=$(sha256sum "$hubert/hubert_phoneme_int8.onnx" | cut -d' ' -f1)
if [ "$got" != "$sum" ]; then
  echo "hubert_phoneme_int8.onnx: sha256 $got, expected $sum" >&2
  exit 1
fi
echo "hubert ready: $py tools/phone-compare/compare.py frames --backend hubert --out <dir> <wavs...>"

# Koel gate check. A 401/403 here is expected until the terms are accepted.
if ! "$py" - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download("KoelLabs/xlsr-english-01", "vocab.json")
PY
then
  cat >&2 <<'EOF'
KoelLabs/xlsr-english-01 is not reachable with the current credentials.
1. Accept the AGPL-3.0 terms at https://huggingface.co/KoelLabs/xlsr-english-01
2. Log in:  hf auth login   (or export HF_TOKEN=...)
3. Rerun this script. Until then compare.py answers with the Meta backends
   only, and experiment 166 stays at phase 1a. Do not mirror the weights
   into the repo or substitute another model under the Koel name.
EOF
  exit 2
fi
echo "run: $py tools/phone-compare/compare.py frames --backend koel --out <dir> <wavs...>"
echo "     $py tools/phone-compare/compare.py frames --backend meta-int8 --out <dir> <wavs...>"
