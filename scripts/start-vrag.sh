#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f .venv/bin/activate ]]; then
  echo "Run bash scripts/setup-codespace.sh first." >&2
  exit 1
fi
source .venv/bin/activate
export OLLAMA_HOST=127.0.0.1:11434
if ! curl -fsS --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  nohup ollama serve > /tmp/vrag-ollama.log 2>&1 < /dev/null &
  for ((i=0; i<60; i++)); do
    if curl -fsS --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi
if ! curl -fsS --max-time 5 http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "Ollama did not start; inspect /tmp/vrag-ollama.log." >&2
  exit 1
fi
for model in llama3 moondream; do
  if ! ollama show "$model" >/dev/null 2>&1; then
    ollama pull "$model"
  fi
done
echo "Open the forwarded port 8501 in the Codespaces Ports tab."
exec python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
