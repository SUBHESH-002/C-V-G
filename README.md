# Cloud Video Generator

A **private, open-source, multimodal video generation engine** that runs entirely
on **free-tier GPUs** (Google Colab · Kaggle · Hugging Face Spaces) through a
Gradio web interface.

Generate videos from text prompts, animate still images, and restyle existing
videos — all inside one VRAM-aware pipeline that keeps only **one model in GPU
memory at a time** to stay inside the 16 GB T4 ceiling.

---

## Feature overview

| Mode | What it does | Model (hosted on your account) |
|---|---|---|
| **Text → Video** | Generates frames directly from a text prompt | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` *(public)* |
| **Image → Video** | Treats your image as Frame 0 and animates it | `DEAD002/stable-video-diffusion-img2vid-xt` *(private fork)* |
| **Long text → Prompt** | Compresses a long passage into a tight prompt | `Qwen/Qwen2.5-1.5B-Instruct` *(public)* — runs before Text→Video |
| **Video → Video** | Extracts frames, restyles with ControlNet, re-stitches | `DEAD002/stable-diffusion-v1-5` + `lllyasviel/control_v11p_sd15_*` *(public)* |

Additional features added on top of the base engine:

- **Password-protected UI** — Gradio `auth=` login via environment variables (no hardcoded credentials)
- **Explicit video download button** — appears after every generation job
- **System Status tab** — pre-flight health check: GPU, Hub connectivity, model repo accessibility, local cache status, package versions
- **Proper error handling** — all generation paths wrapped with friendly `gr.Error` messages including OOM detection
- **Unique temp-file outputs** — concurrent users no longer overwrite each other's videos
- **HF Bucket caching guide** — save your `$HF_HOME` to `DEAD002/Bucket-1` so sessions skip 15+ GB re-downloads

---

## Project structure

```
cloud-video-engine/
├── app.py                   # Gradio UI — entrypoint for all 3 platforms
├── pipeline_manager.py      # Lazy-loads / evicts models to respect 16 GB VRAM ceiling
├── requirements.txt         # All Python dependencies
├── .env.example             # Template — copy to .env and fill in credentials
├── .gitignore               # Keeps .env, outputs, and pycache out of git
├── modules/
│   ├── text_to_video.py     # Text → Video generation
│   ├── image_to_video.py    # Image → Video (SVD)
│   ├── video_to_video.py    # Video → Video (ControlNet frame-by-frame)
│   └── prompt_optimizer.py  # Long text → prompt via local Qwen LLM
└── utils/
    ├── video_io.py          # Frame extraction / re-stitching (OpenCV + imageio)
    └── health_check.py      # Pre-flight system + model connectivity checker
```

---

## One-time setup (do this before your first run)

### 1 — HuggingFace account + token

You need a free HuggingFace account to access your private model forks.

1. Create an account at <https://huggingface.co/join>
2. Go to <https://huggingface.co/settings/tokens> → **New token** → **Read** access is enough
3. Copy the token — it starts with `hf_`

### 2 — Your private model forks

Two models that were originally gated (public license acceptance required) have
been duplicated to the `DEAD002` account as private repositories so no one else
can download them through your app:

| Fork repo | Original |
|---|---|
| `DEAD002/stable-video-diffusion-img2vid-xt` | `stabilityai/stable-video-diffusion-img2vid-xt` |
| `DEAD002/stable-diffusion-v1-5` | `stable-diffusion-v1-5/stable-diffusion-v1-5` |

No license acceptance page is shown for private repos — your `HF_TOKEN` is the only gate.

### 3 — Environment variables

| Variable | Purpose | Required? |
|---|---|---|
| `HF_TOKEN` | Accesses your private model forks on HuggingFace | **Yes** (Image→Video and Video→Video will 401 without it) |
| `APP_USERNAME` | Gradio login username | Optional (defaults to `admin`) |
| `APP_PASSWORD` | Gradio login password | Strongly recommended on any public URL |

> **Never hardcode these in source files.** Set them as environment variables
> before launching. See platform-specific steps below.

---

## Running the app

### Platform 1 — Google Colab

1. Runtime → Change runtime type → **T4 GPU**
2. Paste this into a cell and run:

```python
# ── Clone and install ──────────────────────────────────────────────────────
!git clone https://github.com/SUBHESH-002/cloud-video-engine.git
%cd cloud-video-engine
!pip install -q -r requirements.txt

# ── Persistent model cache on Google Drive (skip 15 GB re-download) ────────
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ["HF_HOME"] = "/content/drive/MyDrive/hf_cache"

# OR — use your HF Bucket (even faster, no Drive quota used):
# !hf bucket sync hf://buckets/DEAD002/Bucket-1/hf_cache /content/hf_cache
# os.environ["HF_HOME"] = "/content/hf_cache"

# ── Credentials ────────────────────────────────────────────────────────────
os.environ["HF_TOKEN"]      = "hf_xxxxxxxxxxxxxxxxxxxx"   # your HF token
os.environ["APP_USERNAME"]  = "admin"
os.environ["APP_PASSWORD"]  = "your-secret-password"

# ── ngrok token (needed if Gradio share link fails) ─────────────────────────
# Get a free token at: https://dashboard.ngrok.com/get-started/your-authtoken
# The app tries Gradio share first; if it fails it auto-falls back to ngrok.
os.environ["NGROK_TOKEN"]   = "your_ngrok_authtoken_here"

# ── Launch ─────────────────────────────────────────────────────────────────
!python app.py
# The app tries 3 methods in order:
#   1. Gradio share link (*.gradio.live)  ← fastest, works when HF share API is up
#   2. ngrok tunnel (*.ngrok-free.app)    ← fallback if Gradio share is down
#   3. Local only (127.0.0.1:7860)        ← fallback if pyngrok not installed
#
# The public URL + login credentials are printed clearly to the cell output.
```

3. After your session ends (save model cache to bucket so you don't re-download):
```python
# Run this in a new cell BEFORE the session times out
!hf bucket sync /content/hf_cache hf://buckets/DEAD002/Bucket-1/hf_cache
```

---

### Platform 2 — Kaggle Notebooks

1. Settings → Accelerator → **GPU T4 x2**
2. Settings → Internet → **On**
3. Add your secrets in **Add-ons → Secrets**:
   - `HF_TOKEN`, `APP_USERNAME`, `APP_PASSWORD`
4. Paste this into a code cell:

```python
# ── Clone and install ──────────────────────────────────────────────────────
import subprocess, os
subprocess.run(["git", "clone", "https://github.com/SUBHESH-002/cloud-video-engine.git"])
os.chdir("cloud-video-engine")
subprocess.run(["pip", "install", "-q", "-r", "requirements.txt"])

# ── Credentials from Kaggle Secrets ────────────────────────────────────────
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
os.environ["HF_TOKEN"]     = secrets.get_secret("HF_TOKEN")
os.environ["APP_USERNAME"] = secrets.get_secret("APP_USERNAME")
os.environ["APP_PASSWORD"] = secrets.get_secret("APP_PASSWORD")

# ── Model cache ────────────────────────────────────────────────────────────
os.environ["HF_HOME"] = "/kaggle/working/hf_cache"
# Attach your saved cache as a Kaggle Dataset to skip re-downloading.

# ── Launch ─────────────────────────────────────────────────────────────────
subprocess.Popen(["python", "app.py"])
import time; time.sleep(10)
# Read the gradio.live URL from the notebook output.
```

---

### Platform 3 — Hugging Face Spaces

Spaces runs `app.py` as a long-lived service — no notebook cells.

1. Create a new Space:
   - SDK: **Gradio**
   - Hardware: **T4 small** (free tier) or higher

2. Push this repo to the Space's git remote:
```bash
# Add the Space as a second remote
git remote add space https://huggingface.co/spaces/DEAD002/cloud-video-generator
git push space main
```

3. Go to Space **Settings → Repository secrets** and add:
   - `HF_TOKEN` — your HuggingFace read token
   - `APP_USERNAME` — login username
   - `APP_PASSWORD` — login password

4. Add this YAML block to the **top of the Space's README.md**
   (not this README — the one the Space reads for build config):
```yaml
---
title: Cloud Video Generator
emoji: 🎬
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
---
```

5. The Space URL is your public endpoint — no `share=True` needed.
   The Gradio login prompt will appear automatically because `APP_PASSWORD` is set.

---

### Running locally (development only)

```bash
git clone https://github.com/SUBHESH-002/cloud-video-engine.git
cd cloud-video-engine
pip install -r requirements.txt

# Copy the env template and fill in your values
copy .env.example .env       # Windows
# cp .env.example .env       # Mac / Linux

# Edit .env — set HF_TOKEN, APP_USERNAME, APP_PASSWORD

# On Windows PowerShell — load .env manually:
Get-Content .env | ForEach-Object {
  if ($_ -match "^([^#][^=]*)=(.*)$") {
    [System.Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim())
  }
}

python app.py
# Opens on http://127.0.0.1:7860 — share=True is active so you also get a public URL.
```

---

## VRAM guardrails

The engine is designed for a **16 GB T4**. Here is what keeps it under the limit:

| Guardrail | Applies to |
|---|---|
| All pipelines load in `torch.float16` | All models |
| `enable_model_cpu_offload()` — streams layers CPU→GPU one at a time | All diffusion pipelines |
| `enable_vae_slicing()` — decodes latents in slices | Text→Video, Video→Video |
| `enable_attention_slicing()` | Video→Video (SD1.5+ControlNet) |
| `decode_chunk_size=2` — decodes VAE in 2-frame chunks | Image→Video (SVD) — biggest OOM lever |
| `enable_forward_chunking()` — UNet processes frames in time-chunks | Image→Video (SVD) |
| **Model eviction** — previous model is fully deleted + VRAM flushed before loading the next | All pipelines |
| **"Free VRAM" button** — manual `gc.collect()` + `torch.cuda.empty_cache()` | Global |
| `max_frames` cap on video-to-video | Video→Video |

If you still hit `CUDA out of memory`:
1. Lower **Frames** or **Inference steps** in Advanced settings
2. Click **Free VRAM / unload models**
3. Retry — only one pipeline is ever in memory at a time

---

## System Status tab

Before generating, click the **🛠 System Status** tab and hit **Run Health Check**.
It runs 4 checks without downloading any weights:

```
✅ GPU            — free/total VRAM, device name, OOM headroom warning
✅ Hub            — ping huggingface.co (confirms internet works)
✅ Model repos    — HfApi().model_info() for all 6 repos:
                    checks if accessible, and whether already cached locally
✅ Packages       — importlib check for all 10 required packages
```

Enable **"Skip model-repo checks"** to run offline (skips Hub API calls).

---

## HuggingFace Bucket caching (optional but recommended)

HF Buckets are S3-compatible mutable storage — perfect for saving the `$HF_HOME`
cache between sessions so you never re-download 15+ GB of weights.

```bash
# Install the hf CLI (comes with huggingface_hub)
pip install huggingface_hub[cli]

# Save cache TO bucket (run at end of session)
hf bucket sync /content/hf_cache hf://buckets/DEAD002/Bucket-1/hf_cache

# Restore cache FROM bucket (run at start of session)
hf bucket sync hf://buckets/DEAD002/Bucket-1/hf_cache /content/hf_cache
export HF_HOME=/content/hf_cache
```

---

## Security

| What | How it's handled |
|---|---|
| **UI login** | `demo.queue().launch(auth=(user, pass))` — reads `APP_USERNAME` / `APP_PASSWORD` from env vars |
| **HF token** | Read from `HF_TOKEN` env var → `huggingface_hub.login()` — never appears in source code |
| **Credentials in git** | `.env` is in `.gitignore` — use `.env.example` as the template |
| **Output file collisions** | `tempfile.mkstemp()` — each job gets a unique path, concurrent users can't overwrite each other |
| **No rate limiting** | `demo.queue()` serializes jobs but doesn't throttle per-IP — don't share the public URL widely |

---

## Model licensing

The **code** in this repo is yours to license as you like. The **model weights** are not:

| Model | License | Commercial use? |
|---|---|---|
| `damo-vilab/text-to-video-ms-1.7b` | CC BY-NC 4.0 | ❌ Non-commercial only |
| `DEAD002/stable-video-diffusion-img2vid-xt` | Stability AI Non-Commercial | ❌ Requires paid license for commercial use |
| `DEAD002/stable-diffusion-v1-5` | CreativeML OpenRAIL-M | ⚠️ Permissive with use restrictions |
| `lllyasviel/control_v11p_sd15_*` | OpenRAIL-M | ⚠️ Permissive with use restrictions |
| `Qwen/Qwen2.5-1.5B-Instruct` | Apache 2.0 | ✅ Fully permissive |

---

## Known limitations

- **Video-to-video flicker** — each frame is restyled independently through SD1.5 + ControlNet.
  Temporal consistency is approximate even with a fixed seed. A proper video diffusion backbone
  (e.g. AnimateDiff) would eliminate this — reasonable v2 upgrade once you're not VRAM-constrained.

- **Free-tier session limits** — Colab/Kaggle free GPUs disconnect after idle periods (~12 hr/day quota).
  The "rotational shift" across 3 platforms + HF Bucket caching is designed to absorb this.

- **No job persistence across restarts** — `demo.queue()` handles concurrent users within one session
  but jobs don't survive a session recycle. Long video-to-video jobs on long clips are most exposed.

- **ControlNet detector memory** — `PidiNetDetector` (softedge) and `MidasDetector` (depth) from
  `controlnet_aux` are loaded on demand during video-to-video and add ~1–2 GB of additional RAM
  pressure not accounted for in the VRAM guardrails above. Switch to **canny** mode if you hit OOM.

---

## Rotational deployment strategy

Keep this repo in GitHub and stand it up on whichever platform has GPU quota:

```
Day schedule (example):
  00:00 – 08:00  → Hugging Face Spaces   (always-on free T4)
  08:00 – 16:00  → Google Colab          (daily quota resets at midnight UTC)
  16:00 – 24:00  → Kaggle Notebooks      (daily quota resets separately)
```

All three platforms run the **same `app.py` unmodified**. HF Bucket acts as the shared
model cache across all three so you never re-download on platform switch.

---

## Changes log (vs original)

| Change | File(s) |
|---|---|
| Added Gradio login (`APP_USERNAME` / `APP_PASSWORD` env vars) | `app.py` |
| Added `HF_TOKEN` env var + `huggingface_hub.login()` at startup | `app.py` |
| Switched SVD repo to `DEAD002/stable-video-diffusion-img2vid-xt` | `pipeline_manager.py` |
| Switched SD1.5 repo to `DEAD002/stable-diffusion-v1-5` | `pipeline_manager.py` |
| Added explicit `gr.File` download button under every video output | `app.py` |
| Replaced hardcoded `output_*.mp4` paths with `tempfile.mkstemp()` | `app.py` |
| Wrapped all generation calls in `try/except` with OOM detection | `app.py` |
| Wrapped `PidiNetDetector` / `MidasDetector` loading in `try/except` | `modules/video_to_video.py` |
| Added `utils/health_check.py` — GPU, Hub, model repo, package checks | `utils/health_check.py` *(new)* |
| Added **🛠 System Status** tab wired to health checker | `app.py` |
| Added `.env.example` credential template | `.env.example` *(new)* |
| Added `.gitignore` | `.gitignore` *(new)* |
