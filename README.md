# Cloud Video Generator

A private, open-source, multimodal video generation engine designed to run
entirely on free-tier GPUs (Google Colab, Kaggle Notebooks, Hugging Face
Spaces) via a Gradio interface. Handles text-to-video, image-to-video, long
text preprocessing, and video-to-video restyling in a single VRAM-aware
pipeline.

## How the pipeline maps to models

| Mode | What it does | Model |
|---|---|---|
| Text → Video | Generates frames directly from a text prompt | `damo-vilab/text-to-video-ms-1.7b` |
| Image → Video | Treats your image as Frame 0, animates it | `stabilityai/stable-video-diffusion-img2vid-xt` |
| Long text | Compresses a passage into an optimized prompt | `Qwen/Qwen2.5-1.5B-Instruct` (local, runs before Text→Video) |
| Video → Video | Extracts frames, restyles each with ControlNet, re-stitches | `stable-diffusion-v1-5` + `lllyasviel/control_v11p_sd15_*` |

Only **one** of these is ever resident in VRAM at a time — `pipeline_manager.py`
evicts the previous model before loading the next, which is what makes this
feasible on a 16GB T4.

## VRAM guardrails already built in

- All pipelines load in `torch.float16`.
- All pipelines call `enable_model_cpu_offload()`.
- SVD (image-to-video) uses `decode_chunk_size=2` — do not raise this above
  ~4 on a T4, it's the single biggest lever against OOM crashes during VAE
  decoding.
- `enable_vae_slicing()` / `enable_attention_slicing()` are on for the T2V
  and ControlNet pipelines.
- A "Free VRAM / unload models" button in the UI lets you manually reset
  state between unrelated jobs.
- Video-to-video caps frame count (`max_frames`) so a long reference clip
  can't silently run for hours or exhaust the free session's time budget.

If you still hit `CUDA out of memory`: lower `num_frames`, lower
`decode_chunk_size` further (image-to-video), reduce `max_frames`
(video-to-video), or hit "Free VRAM" before switching tabs.

## Project structure

```
cloud-video-engine/
├── app.py                  # Gradio UI, the entrypoint for all 3 platforms
├── pipeline_manager.py      # Lazy-loads/evicts models to respect the 16GB ceiling
├── requirements.txt
├── modules/
│   ├── text_to_video.py
│   ├── image_to_video.py
│   ├── video_to_video.py
│   └── prompt_optimizer.py  # Local LLM long-text -> prompt preprocessor
└── utils/
    └── video_io.py          # Frame extraction / re-stitching
```

## Deploying with the "Rotational Shift" strategy

The idea: keep this exact codebase in a GitHub repo, and stand it up on
whichever free platform still has GPU quota left that day. All three
platforms below run the same `app.py` unmodified.

### 1. Google Colab

```python
!git clone https://github.com/<you>/cloud-video-engine.git
%cd cloud-video-engine
!pip install -q -r requirements.txt

# Optional but recommended: point the HF cache at your Google Drive so you
# don't re-download multi-GB models every time your session recycles.
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ["HF_HOME"] = "/content/drive/MyDrive/hf_cache"

!python app.py
```
Runtime → Change runtime type → **T4 GPU**. The final cell prints a
`*.gradio.live` public URL (from `share=True` in `app.py`).

### 2. Kaggle Notebooks

Same steps as Colab, with two Kaggle-specific things:
- Settings → Accelerator → **GPU T4 x2** (only one T4 is actually used here,
  but this is Kaggle's free T4 option).
- Settings → Internet → **On** (required for `pip install` and model
  downloads).
- Use a Kaggle Dataset as your persistent cache instead of Drive:
  `os.environ["HF_HOME"] = "/kaggle/working/hf_cache"`, then save
  `/kaggle/working/hf_cache` as a Dataset at the end of the session so the
  next one can attach it and skip re-downloading.

### 3. Hugging Face Spaces

Spaces don't run a notebook cell — they run `app.py` as a service, and
Spaces has its own free T4 tier separate from Colab/Kaggle's daily quotas.

1. Create a new Space → SDK: **Gradio** → Hardware: free **T4 small** (or
   CPU basic if you're only testing the UI).
2. Push this repo's contents to the Space repo (`app.py`,
   `requirements.txt`, `pipeline_manager.py`, `modules/`, `utils/`).
3. Add this YAML frontmatter to the top of the Space's own `README.md`
   (this is separate from this project README, it's what tells the Space
   how to build):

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
4. No `share=True` needed here — the Space itself is your public URL.

## Licensing — read before redistributing generated video

This project's own code is yours to license as you like, but the *weights*
it downloads are not uniformly permissive:

- `damo-vilab/text-to-video-ms-1.7b` — CC BY-NC 4.0 (**non-commercial only**)
- `stable-video-diffusion-img2vid-xt` — Stability AI's Non-Commercial
  Community License (**non-commercial only**, or requires a paid Stability
  license for commercial use)
- `stable-diffusion-v1-5` + ControlNet models — OpenRAIL-M (permissive, has
  a short use-restriction list)
- `Qwen2.5-1.5B-Instruct` — Apache 2.0 (fully permissive)

If you plan to monetize output from this pipeline, swap the T2V and SVD
models for permissively-licensed alternatives, or budget for a commercial
Stability AI license.

## Known limitations

- **Video-to-video flicker**: each frame is restyled independently through
  SD1.5 + ControlNet, so temporal consistency is approximate even with a
  fixed seed. For production-grade consistency you'd want a proper video
  diffusion backbone (e.g. AnimateDiff-family) instead of frame-by-frame
  img2img — a reasonable v2 upgrade once you're not VRAM-constrained.
- **Free-tier session limits**: Colab/Kaggle free GPUs disconnect after
  idle periods and have daily quotas (roughly 12hr/day, varies). This is
  exactly what the rotational deployment across 3 platforms is meant to
  absorb — plan long-running jobs accordingly and use the persistent cache
  setup above so you're not re-downloading multi-GB weights each time.
- **No queueing across restarts**: `demo.queue()` handles concurrent users
  within one session, but jobs don't survive a session recycling — long
  video-to-video jobs on a long reference clip are the most exposed to this.
