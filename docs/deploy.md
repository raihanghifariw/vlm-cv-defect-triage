# Deployment Guide

## Current Deployment (v1.0)

The system runs as a single Streamlit process on a local Windows machine. No containerization, no services, no network exposure.

### Prerequisites

- Windows 10/11 (64-bit)
- Python 3.10+
- NVIDIA GPU with CUDA 12.x (optional but strongly recommended)
- 16GB RAM minimum
- 20GB free disk space (model + datasets)

### Installation

```powershell
# 1. Install Ollama
# Download from https://ollama.com and run installer

# 2. Pull the model
ollama pull llava
# For faster inference on GTX 1650:
ollama pull llava:7b-q4_0

# 3. Clone / unzip project
cd "C:\Users\DELL\Downloads\AI Project ME\vlm_defect_triage"

# 4. Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# 5. Install dependencies
pip install -r requirements.txt

# 6. Start Ollama service (keep this terminal open)
ollama serve

# 7. Run dashboard (separate terminal)
streamlit run app.py --server.port 8501
```

Open `http://localhost:8501`.

---

## v1.1 Deployment Changes (Month 2)

### Switch to quantized model

```powershell
ollama pull llava:7b-q4_0
# Change DEFAULT_MODEL in modules/vlm_engine.py to "llava:7b-q4_0"
# Expected: reduces latency from 60-90s to 15-25s on GTX 1650
```

### Persistent SQLite history

```powershell
# No extra installation needed — sqlite3 is in Python stdlib
# inspection_history.db is created automatically on first run
# Location: vlm_defect_triage/inspection_history.db
```

### Windows Task Scheduler for nightly jobs (Month 3+)

```powershell
# Register nightly ground truth update
$action = New-ScheduledTaskAction -Execute "python" `
    -Argument '"C:\...\scripts\update_ground_truth.py"' `
    -WorkingDirectory "C:\Users\DELL\Downloads\AI Project ME\vlm_defect_triage"
$trigger = New-ScheduledTaskTrigger -Daily -At "02:00AM"
Register-ScheduledTask -TaskName "VLM_UpdateGroundTruth" -Action $action -Trigger $trigger
```

---

## v2.0 Deployment (Month 9)

### Inference Microservice

The Streamlit app no longer calls Ollama directly. Instead it POSTs to a FastAPI service.

```
vlm_defect_triage/
├── app.py                  # Streamlit client
├── inference_server.py     # FastAPI + asyncio job queue
└── start_all.ps1           # Starts Ollama + inference server + Streamlit
```

**start_all.ps1:**
```powershell
# Start Ollama
Start-Process -NoNewWindow ollama -ArgumentList "serve"
Start-Sleep -Seconds 3

# Start inference server
Start-Process -NoNewWindow python -ArgumentList "inference_server.py"
Start-Sleep -Seconds 2

# Start Streamlit
streamlit run app.py --server.port 8501
```

**inference_server.py endpoints:**
```
POST /analyze        { image_b64, config }  → { job_id }
GET  /result/{id}    → { status, result }   (poll)
GET  /health         → { status, model, queue_depth }
GET  /metrics        → { p95_latency, defect_rate, uptime }
```

### Environment variables (inference_server.py)

```
OLLAMA_URL=http://localhost:11434/api/generate
DEFAULT_MODEL=llava:7b-q4_0
MAX_QUEUE_DEPTH=10
REQUEST_TIMEOUT=120
```

---

## Multi-Station Deployment (Month 12)

For 4 concurrent inspection stations sharing one GPU machine:

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Station 1   │    │  Station 2   │    │  Station 3   │    │  Station 4   │
│  Streamlit   │    │  Streamlit   │    │  Streamlit   │    │  Streamlit   │
│  :8501       │    │  :8502       │    │  :8503       │    │  :8504       │
└──────┬───────┘    └──────┬───────┘    └──────┬───────┘    └──────┬───────┘
       └──────────────────┴───────────────────┴──────────────────┘
                                    │
                        POST /analyze (with station_id)
                                    │
                        ┌───────────▼──────────────┐
                        │  Inference Microservice   │
                        │  asyncio queue (FIFO)     │
                        │  SQLite: shared DB        │
                        │  Single Ollama instance   │
                        └──────────────────────────┘
```

- Add `station_id` field to all API payloads and SQLite records
- Add HTTP Basic Auth to inference_server.py before multi-station deployment
- Shared `inspection_history.db` requires WAL mode: `PRAGMA journal_mode=WAL`

---

## Rollback Procedure

```powershell
# Rollback to previous git tag
cd "C:\Users\DELL\Downloads\AI Project ME\vlm_defect_triage"
git tag                      # list tags
git checkout v1.0            # rollback

# Rollback Ollama model
ollama list                  # see available models
# Edit modules/vlm_engine.py DEFAULT_MODEL to previous version
```

---

## Known Deployment Issues

| Issue | Symptom | Fix |
|-------|---------|-----|
| Ollama not running | ConnectionError on first analysis | Run `ollama serve` in a terminal |
| VRAM overflow | Inference > 5 minutes, GPU util 100% | Switch to `llava:7b-q4_0` |
| Port conflict | Streamlit fails to start | `--server.port 8502` |
| Windows Defender | First run blocked | Add Python and Ollama to exclusions |
| Model not found | "model not found" error | `ollama pull llava` |
---
