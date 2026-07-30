#!/usr/bin/env bash
# Fetch the reference GPT-2 (124M) checkpoint from Hugging Face (~500 MB).
set -euo pipefail
dir="${1:-gpt2}"
base="https://huggingface.co/openai-community/gpt2/resolve/main"
mkdir -p "$dir"
for f in model.safetensors vocab.json merges.txt; do
  echo "fetching $f ..."
  curl -fL "$base/$f" -o "$dir/$f"
done
echo "done. run: go build -o loupe . && ./loupe -model $dir -prompt 'Hello world'"
