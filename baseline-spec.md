# Local Multimodal AI Stack — Implementation Briefing

**Target operator:** AI coding agent (Claude Code, Cursor, similar)
**Target environment:** `gruntus` — RTX 4090 24GB, 64GB RAM, Ubuntu 22.04, Tailscale active
**Client:** M5 MacBook Pro 14" 128GB on same Tailnet
**Date authored:** 2026-04-29
**Centrepiece model:** NVIDIA Nemotron 3 Nano Omni 30B-A3B (released 2026-04-28)
**Architecture pattern:** single multimodal model, no sub-agents

---

## 1. Mission

Build a private, Tailscale-only chat interface on `gruntus` that:

1. Runs Nemotron 3 Nano Omni locally as the *only* model (text + vision + audio + video, native multimodal)
2. Provides a polished web UI accessible from the M5 MacBook over Tailscale
3. Handles office documents (PDF, DOCX, XLSX, PPTX) with table fidelity
4. Performs web research via Exa.ai, both as a UI-level search provider and as an MCP tool the model can call autonomously
5. Persists across reboots
6. Has no public exposure — Tailscale ACL restricted

This is a **single-user, single-model deployment**. No reasoning sub-agent. No Nemotron 3 Super remote brain. The Omni model handles everything.

---

## 2. Acceptance gates

Each phase must pass its gate before proceeding. Do not fabricate evidence; if a gate fails, stop and report.

| Gate | Criterion | Test |
|---|---|---|
| **G0** | NVFP4 path viability confirmed OR fallback chosen | `vllm serve` loads model without OOM AND a 1-token generation completes |
| **G1** | vLLM serves text completions | `curl /v1/chat/completions` with text-only message returns a response |
| **G2** | vLLM serves vision completions | Same endpoint with `image_url` content block returns a description |
| **G3** | Docling parses table-heavy PDF | POST a known PDF to `docling-serve`, output Markdown contains table rows as `|` separated |
| **G4** | Postgres + pgvector reachable | `psql` connects, `CREATE EXTENSION vector` succeeds |
| **G5** | LibreChat loads in local browser | `http://localhost:3080` serves UI; admin user creatable |
| **G6** | LibreChat → vLLM streams a response | Send prompt in UI, response streams (not buffered) |
| **G7** | Exa MCP tool call works | Model invokes `web_search_exa` and returns results |
| **G8** | All services survive reboot | `sudo reboot`, then G5 + G6 still pass within 90s of login |
| **G9** | Tailscale ACL restricts access | Curl from non-tailnet IP fails; curl from tailnet succeeds |
| **G10** | M5 client reaches UI | Safari on M5 loads UI via Tailscale MagicDNS hostname |

---

## 3. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ M5 MacBook Pro (Tailnet client)                             │
│ Browser → http://gruntus.tailnet.ts.net:3080                │
└────────────────────┬────────────────────────────────────────┘
                     │ Tailscale mesh (WireGuard)
┌────────────────────┴────────────────────────────────────────┐
│ gruntus (Ubuntu 22.04, RTX 4090)                            │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ LibreChat (port 3080)                                │   │
│  │   • UI + agent orchestration                         │   │
│  │   • RAG via PGVector                                 │   │
│  │   • MCP client → Exa MCP                             │   │
│  │   • Document loader → Docling                        │   │
│  └─────┬──────────────────┬──────────────┬──────────────┘   │
│        │                  │              │                  │
│  ┌─────┴────────┐   ┌─────┴───────┐  ┌───┴────────────┐     │
│  │ vLLM (8000)  │   │ Docling     │  │ Postgres       │     │
│  │ + Nemotron 3 │   │ (5001)      │  │ + pgvector     │     │
│  │ Nano Omni    │   │             │  │ (5432)         │     │
│  │              │   │             │  │                │     │
│  │ GPU: RTX     │   │ CPU/GPU     │  │ CPU            │     │
│  │ 4090 24GB    │   │             │  │                │     │
│  └──────────────┘   └─────────────┘  └────────────────┘     │
│                                                             │
│  External: Exa MCP at https://mcp.exa.ai/mcp                │
│           Anthropic API (optional, for Opus 4.7 escapes)    │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Prerequisites checklist

Before starting, verify on `gruntus`:

```bash
# NVIDIA driver — needs ≥ 535 for CUDA 12.x
nvidia-smi | head -3

# Docker
docker --version

# NVIDIA Container Toolkit
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi

# Tailscale
tailscale status

# Disk space — need ≥ 80 GB free for models, images, Postgres, logs
df -h /

# Python 3.11+ for any local scripts
python3 --version

# Hugging Face CLI (for model download)
hf --version || pip install --user huggingface-hub[cli,hf_xet]
```

If any of these fail, stop and surface the specific failure.

---

## 5. Phase 0 — Reality check (NVFP4 on Ada Lovelace)

**Why this phase exists:** Nemotron 3 Nano Omni dropped 2026-04-28. NVFP4 is Blackwell-first. Ada Lovelace (RTX 4090) supports NVFP4 but the optimisation work and FlashInfer kernels are catching up. **Do not commit to NVFP4 without confirming it loads on this specific hardware first.**

### 5.1 Download the NVFP4 weights (smallest first)

```bash
mkdir -p /opt/models
cd /opt/models

# Approximate size: ~16 GB
hf download nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 \
  --local-dir ./nemotron-omni-nvfp4 \
  --max-workers 8

du -sh ./nemotron-omni-nvfp4
test -f ./nemotron-omni-nvfp4/config.json && echo "OK"
```

### 5.2 Smoke-test load with vLLM container

Use the NVIDIA-published vLLM container (≥ v0.20.0 — this is the minimum for Nemotron 3 Nano Omni audio support):

```bash
docker run --rm --gpus all \
  -v /opt/models:/models \
  -p 8000:8000 \
  --ipc=host \
  --name vllm-smoketest \
  vllm/vllm-openai:v0.20.0 \
  --model /models/nemotron-omni-nvfp4 \
  --served-model-name nemotron-omni \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.92 \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser nano_v3
```

Watch the logs. **Expected outcome:** model loads in 30–90s, server reports "Application startup complete" on port 8000.

**Failure modes and what they mean:**

- `CUDA out of memory` during weight load → NVFP4 weights + KV cache too large for 24 GB. Lower `--gpu-memory-utilization` to 0.85 and `--max-model-len` to 16384. If still failing, **abort NVFP4 path, go to fallback (§5.4)**.
- `RuntimeError: NVFP4 not supported on this device` → vLLM/FlashInfer kernel hasn't shipped for Ada yet. **Go to fallback (§5.4).**
- Server hangs on "Capturing CUDA graph" for >5 minutes → known vLLM v0.20 issue with hybrid Mamba-Transformer on Ada. Add `--enforce-eager` to bypass CUDA graphs. Throughput drops ~15% but loads.

### 5.3 G0 verification — single-token generation

In a second terminal:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemotron-omni",
    "messages": [{"role": "user", "content": "Say the word OK and stop."}],
    "max_tokens": 5,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

**G0 passes if:** response JSON contains a `content` field with text. Stop the smoketest container before proceeding.

### 5.4 Fallback path: Unsloth GGUF Q4_K_M via llama.cpp

If NVFP4 fails, use this instead. Sacrifice ~15% throughput for stability.

```bash
hf download unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF \
  --include "*Q4_K_M*" \
  --local-dir /opt/models/nemotron-omni-gguf \
  --max-workers 8
```

Replace all subsequent `vllm` commands with `llama-server`. The OpenAI endpoint shape is the same so LibreChat config doesn't change. See §10 for the llama.cpp fallback systemd unit.

**If you took the fallback, mark it in the install log and skip §6.1's vLLM-specific tuning.**

---

## 6. Phase 1 — Production vLLM service

### 6.1 Configuration

Create `/opt/vllm/run-vllm.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

exec docker run --rm --gpus all \
  -v /opt/models:/models \
  -v /opt/vllm/cache:/root/.cache \
  -p 127.0.0.1:8000:8000 \
  --ipc=host \
  --name vllm \
  -e VLLM_ATTENTION_BACKEND=FLASHINFER \
  -e VLLM_USE_FLASHINFER_MOE_FP8=1 \
  vllm/vllm-openai:v0.20.0 \
  --model /models/nemotron-omni-nvfp4 \
  --served-model-name nemotron-omni \
  --max-model-len 65536 \
  --max-num-seqs 4 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8 \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser nano_v3
```

Note the binding to `127.0.0.1` — vLLM is *not* exposed to Tailscale directly. Only LibreChat (the UI) is.

Make executable: `chmod +x /opt/vllm/run-vllm.sh`

### 6.2 G1 verification — text completion

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemotron-omni",
    "messages": [
      {"role": "user", "content": "Summarise the difference between WireGuard and OpenVPN in one sentence."}
    ],
    "max_tokens": 256,
    "temperature": 0.2,
    "chat_template_kwargs": {"enable_thinking": false}
  }' | jq .choices[0].message.content
```

**G1 passes if:** response is a coherent one-sentence answer.

### 6.3 G2 verification — vision

Find any test image (e.g., a screenshot). Convert to base64 or use a publicly accessible URL.

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemotron-omni",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe what you see in one sentence."},
        {"type": "image_url", "image_url": {"url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/1200px-Cat03.jpg"}}
      ]
    }],
    "max_tokens": 200,
    "chat_template_kwargs": {"enable_thinking": false}
  }' | jq .choices[0].message.content
```

**G2 passes if:** response describes a cat.

### 6.4 Recommended sampling parameters (record for LibreChat config)

Per the official Nemotron 3 Nano Omni model card:

- **Thinking mode** (long docs, multimodal reasoning): `temperature=0.6, top_p=0.95, max_tokens=20480, reasoning_budget=16384, grace_period=1024`
- **Instruct mode** (general chat, fast): `temperature=0.2, top_k=1, enable_thinking=false`

Default LibreChat preset to instruct mode for snappy chat; provide a "Deep Reasoning" preset for thinking mode.

---

## 7. Phase 2 — Docling sidecar

### 7.1 Run Docling-serve

Use the official IBM image (`quay.io/ds4sd/docling-serve` or upstream `quay.io/docling-project/docling-serve`):

Create `/opt/docling/run-docling.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

exec docker run --rm \
  --gpus all \
  -p 127.0.0.1:5001:5001 \
  --name docling \
  -e DOCLING_SERVE_ENABLE_UI=true \
  quay.io/ds4sd/docling-serve:latest
```

GPU access is optional but speeds up layout analysis ~3×. If vLLM is starved for VRAM (Phase 5 OOM), drop `--gpus all` and run Docling CPU-only.

### 7.2 G3 verification — table-heavy PDF

Download a known table-heavy test PDF (or use an SOH analysis doc):

```bash
# Pick any PDF with a table
curl -O https://arxiv.org/pdf/2512.20856.pdf  # The Nemotron 3 white paper

curl -X POST http://localhost:5001/v1alpha/convert/file \
  -F "files=@2512.20856.pdf" \
  -F "to_formats=md" \
  -F "do_table_structure=true" \
  -o output.json

# Extract the markdown
jq -r '.document.md_content' output.json | head -100
```

**G3 passes if:** output Markdown contains table rows formatted with `|` separators (not flattened to prose).

---

## 8. Phase 3 — Postgres + pgvector

### 8.1 Run Postgres with pgvector

```bash
mkdir -p /opt/postgres/data

docker run -d \
  --name postgres \
  --restart unless-stopped \
  -e POSTGRES_PASSWORD="$(openssl rand -hex 24 | tee /opt/postgres/pw)" \
  -e POSTGRES_DB=librechat \
  -p 127.0.0.1:5432:5432 \
  -v /opt/postgres/data:/var/lib/postgresql/data \
  pgvector/pgvector:pg16
```

The password is written to `/opt/postgres/pw` — LibreChat will need it. Restrict permissions: `chmod 600 /opt/postgres/pw`.

### 8.2 G4 verification

```bash
PGPASSWORD=$(cat /opt/postgres/pw) psql -h 127.0.0.1 -U postgres -d librechat -c "CREATE EXTENSION IF NOT EXISTS vector; SELECT 1;"
```

**G4 passes if:** output shows `?column? = 1` and no errors.

---

## 9. Phase 4 — LibreChat

### 9.1 Clone and configure

```bash
cd /opt
git clone https://github.com/danny-avila/LibreChat.git librechat
cd librechat

# Pin to a known-good tag — check the GitHub releases page for the latest
# Avoid `main` for production; pin to the most recent stable release.
git checkout v0.7.x  # AGENT: replace with current latest stable tag

cp .env.example .env
cp librechat.example.yaml librechat.yaml
```

### 9.2 Edit `.env`

Required values to set or change:

```bash
HOST=0.0.0.0
PORT=3080

# Postgres (RAG store)
RAG_API_URL=http://rag_api:8000
POSTGRES_DB=librechat
POSTGRES_USER=postgres
POSTGRES_PASSWORD=<contents of /opt/postgres/pw>

# JWT — generate fresh
JWT_SECRET=<openssl rand -hex 32>
JWT_REFRESH_SECRET=<openssl rand -hex 32>
CREDS_KEY=<openssl rand -hex 32>
CREDS_IV=<openssl rand -hex 16>

# Registration — disable after first user
ALLOW_REGISTRATION=true
ALLOW_EMAIL_LOGIN=true

# Optional cloud provider keys for fallback to Opus 4.7
ANTHROPIC_API_KEY=<julian's key, optional>

# Exa for UI-level search injection
EXA_API_KEY=<julian's exa key>

# RAG embeddings — keep on local model, no cloud calls
EMBEDDINGS_PROVIDER=ollama
EMBEDDINGS_MODEL=nomic-embed-text
# AGENT: alternative — use the local vLLM endpoint with a separate embedding
# model loaded. For initial deploy, consider running ollama JUST for embeddings
# (NOT for chat) since LibreChat's RAG embedding code expects this shape. This
# is the one place Ollama earns its keep — purely as an embedding server,
# no chat. Document this exception clearly.
```

### 9.3 Edit `librechat.yaml`

Add the local Nemotron endpoint as a custom OpenAI-compatible provider:

```yaml
version: 1.2.1
cache: true

endpoints:
  custom:
    - name: "Nemotron 3 Nano Omni (local)"
      apiKey: "not-needed"
      baseURL: "http://host.docker.internal:8000/v1"
      models:
        default: ["nemotron-omni"]
        fetch: false
      titleConvo: true
      titleModel: "nemotron-omni"
      modelDisplayLabel: "Nemotron Omni"
      iconURL: "https://huggingface.co/nvidia.png"

  # Optional cloud fallback for hard reasoning
  anthropic:
    apiKey: "${ANTHROPIC_API_KEY}"
    models:
      default:
        - claude-opus-4-7
        - claude-sonnet-4-5
      fetch: true

# MCP servers — Exa as the primary research tool
mcpServers:
  exa:
    type: "streamable-http"
    url: "https://mcp.exa.ai/mcp"
    headers:
      x-api-key: "${EXA_API_KEY}"

# Document loader — Docling sidecar
fileConfig:
  endpoints:
    "Nemotron 3 Nano Omni (local)":
      fileLimit: 10
      fileSizeLimit: 100  # MB
      supportedMimeTypes:
        - "application/pdf"
        - "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        - "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        - "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        - "image/.*"
  serverFileSizeLimit: 100
  avatarSizeLimit: 5

# Web search — UI-level Exa
webSearch:
  serperApiKey: ""
  searchProvider: "exa"
  exaApiKey: "${EXA_API_KEY}"
  scraperType: "firecrawl"  # or "exa"
```

### 9.4 docker-compose.yml — minimal

LibreChat ships a Compose file. Edit it to:
1. Remove the bundled Postgres service (we're using ours from §8)
2. Point to `host.docker.internal:8000` for vLLM (or use `--network host` and `localhost`)
3. Add Docling URL as env var: `DOCLING_API_URL=http://host.docker.internal:5001`

Bring it up:

```bash
docker compose up -d
docker compose logs -f api  # watch for "Server listening on port 3080"
```

### 9.5 G5 verification

Open `http://localhost:3080` in a browser on `gruntus` (or `ssh -L 3080:localhost:3080 gruntus`). Register the admin user. **G5 passes if:** registration succeeds and chat UI loads.

After the admin user is created, set `ALLOW_REGISTRATION=false` in `.env` and `docker compose restart api`.

### 9.6 G6 verification

In the LibreChat UI, select "Nemotron 3 Nano Omni (local)" from the model picker. Send: *"What is 2+2? Answer in one word."*

**G6 passes if:** response streams (token-by-token visible) and arrives within 5 seconds.

### 9.7 G7 verification — Exa MCP

In the LibreChat UI, enable the Exa MCP tool for the conversation (Tools panel). Send: *"Use Exa to find news from the last 7 days about NVIDIA Nemotron and summarise the top result."*

**G7 passes if:** the model emits a tool call to `web_search_exa` (visible in the tool-call indicator), receives results, and summarises them with a real URL citation.

---

## 10. Phase 5 — systemd persistence

Create `/etc/systemd/system/vllm.service`:

```ini
[Unit]
Description=vLLM serving Nemotron 3 Nano Omni
Requires=docker.service
After=docker.service

[Service]
Type=simple
ExecStartPre=-/usr/bin/docker rm -f vllm
ExecStart=/opt/vllm/run-vllm.sh
ExecStop=/usr/bin/docker stop vllm
Restart=on-failure
RestartSec=10
TimeoutStartSec=300

[Install]
WantedBy=multi-user.target
```

Repeat the pattern for `docling.service` and (if used) `llama-server.service` (fallback path).

For LibreChat and Postgres, use Docker Compose's own restart policy (`restart: unless-stopped` in compose file) plus a oneshot systemd unit that runs `docker compose up -d` on boot.

```bash
sudo systemctl daemon-reload
sudo systemctl enable vllm docling
sudo systemctl start vllm docling
```

### G8 verification

```bash
sudo reboot
# Wait for SSH to come back, then:
sleep 60
curl -sf http://localhost:8000/v1/models | jq .data[0].id
curl -sf http://localhost:5001/health
curl -sf http://localhost:3080/api/config
```

**G8 passes if:** all three return non-error responses within 90 seconds of login.

---

## 11. Phase 6 — Tailscale ACL

The default Tailscale ACL is permissive ("anyone in your tailnet can reach anything"). For a single-user setup that's acceptable, but lock down the listener anyway.

### 11.1 Verify what's exposed

```bash
ss -tlnp | grep -E ':(3080|8000|5001|5432)'
```

Expected: `8000`, `5001`, `5432` bound to `127.0.0.1` (loopback only). Only `3080` should be on `0.0.0.0`.

If anything else is on `0.0.0.0`, fix the relevant `run-*.sh` script's port binding before continuing.

### 11.2 Tailscale serve

For TLS-via-Tailscale:

```bash
sudo tailscale serve --bg --https=443 http://localhost:3080
tailscale serve status
```

This makes LibreChat available at `https://gruntus.<your-tailnet>.ts.net` with automatic HTTPS via Tailscale's cert magic. **No public exposure.**

### 11.3 G9 verification

From the M5 (in another terminal):

```bash
# Should succeed (over Tailnet)
curl -sf https://gruntus.<your-tailnet>.ts.net | head -20

# Should fail (force public IP)
curl -sf --resolve gruntus.example:443:<gruntus-public-ip> https://gruntus.example
```

**G9 passes if:** first curl returns HTML, second times out or refuses.

---

## 12. Phase 7 — M5 client setup

Minimal — just a browser bookmark.

1. Bookmark `https://gruntus.<tailnet>.ts.net` in Safari/Chrome on the M5
2. (Optional) Create a Raycast quicklink for one-keystroke access
3. (Optional) Add Enchanted as a native macOS chat client pointed at the same vLLM endpoint via Tailscale — useful for quick prompts when the browser is overkill

### G10 verification

Open the bookmark on M5. **G10 passes if:** UI loads and a test prompt to Nemotron Omni returns a response.

---

## 13. Day-2 operations

### Logs

```bash
# vLLM (and any container)
docker logs -f vllm --tail 100

# LibreChat
docker compose -f /opt/librechat/docker-compose.yml logs -f api

# systemd-managed
journalctl -u vllm -f
```

### Model swap

To try a different quantization or a different model entirely, edit `/opt/vllm/run-vllm.sh`, change `--model` path, then:

```bash
sudo systemctl restart vllm
```

### Disk space

Nemotron 3 Nano Omni weights ≈ 16 GB (NVFP4) or 18 GB (Q4_K_M GGUF). vLLM cache grows over time:

```bash
du -sh /opt/vllm/cache
docker system prune -a --volumes  # caution: removes all unused images
```

### Updating vLLM

vLLM is moving fast for Nemotron support. Pin the image tag (`v0.20.0` here); only bump after testing the new version doesn't regress G0–G2.

---

## 14. Known issues and watchlist

| Issue | Symptom | Mitigation |
|---|---|---|
| NVFP4 on Ada Lovelace immature | OOM, slow CUDA graph capture, kernel errors | Fall back to Unsloth Q4_K_M GGUF + llama.cpp (§5.4) |
| Mamba layers + CUDA graphs flaky | Hang at "Capturing CUDA graph" | Add `--enforce-eager` to vLLM args |
| KV cache pressure on 4090 | OOM at long context | Lower `--max-model-len` to 32768; use `--kv-cache-dtype fp8` |
| Docling slow on first PDF | 30-60s cold start | Pre-warm with a dummy doc on service start |
| Exa MCP 401 errors | Header not propagated | Check `librechat.yaml` headers field uses lowercase `x-api-key` |
| LibreChat RAG embeddings | Confusing config | Run a tiny Ollama instance ONLY for `nomic-embed-text` — Ollama's only acceptable role in this stack |

---

## 15. Out of scope

Explicitly **not** included in this build:

- Public internet exposure of any service
- Multi-user authentication beyond LibreChat's built-in auth
- Sub-agent orchestration with Nemotron 3 Super or Ultra (intentional — single model design)
- Audio output / TTS (not yet a requirement)
- Fine-tuning Nemotron on Julian's domain data (separate project)
- Backup and DR for chat history (LibreChat conversations are local-only by design)
- Monitoring / Prometheus / Grafana (add later if useful)

---

## 16. References

| Resource | URL |
|---|---|
| Nemotron 3 Nano Omni model card (NVFP4) | `https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` |
| Unsloth GGUF (fallback) | `https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF` |
| NVIDIA vLLM cookbook for Nemotron | `https://github.com/NVIDIA-NeMo/Nemotron/tree/main/usage-cookbook/Nemotron-3-Nano` |
| vLLM Nemotron 3 Nano docs | `https://docs.vllm.ai/projects/recipes/en/latest/NVIDIA/Nemotron-3-Nano-30B-A3B.html` |
| LibreChat | `https://github.com/danny-avila/LibreChat` |
| LibreChat config docs | `https://www.librechat.ai/docs/configuration/librechat_yaml` |
| Docling | `https://github.com/DS4SD/docling` |
| Docling-serve | `https://github.com/DS4SD/docling-serve` |
| Exa MCP server | `https://exa.ai/docs/reference/exa-mcp` |
| pgvector | `https://github.com/pgvector/pgvector` |
| Tailscale serve | `https://tailscale.com/kb/1242/tailscale-serve` |

---

## 17. Implementation log expectations

The implementing agent must produce, alongside the working stack:

1. A run log of every command executed, with timestamps, in `/opt/install-log.md`
2. A note of which path was taken (NVFP4 primary or GGUF fallback) and why
3. The output of each Gn verification, copy-pasted, with the exact command used
4. Any deviation from this briefing and the reason
5. A 1-page handoff doc listing where each service runs, ports, log locations, and the systemd unit names

If a gate fails twice with the documented mitigation, **stop and surface the failure** rather than improvising. This is a Ceetrix-style discipline: no fabricated evidence, no skipped gates.
