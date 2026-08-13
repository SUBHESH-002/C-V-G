"""
app.py

Gradio front-end for the Cloud Video Generator.

Works unmodified inside a Google Colab cell, a Kaggle Notebook, or as the
entrypoint for a Hugging Face Space -- the "Rotational Shift" deployment
pattern: same codebase, swap platforms whenever one's free GPU quota runs
out. See README.md for platform-specific launch steps.

─── Authentication ───────────────────────────────────────────────────────────
Set credentials via environment variables BEFORE launching:

  Colab / Kaggle:
    import os
    os.environ["APP_USERNAME"]  = "admin"               # Gradio login
    os.environ["APP_PASSWORD"]  = "your-secret-password"
    os.environ["HF_TOKEN"]      = "hf_xxxxxxxxxxxx"      # HuggingFace token
    !python app.py

  Shell:
    APP_USERNAME=admin APP_PASSWORD=yourpass HF_TOKEN=hf_xxx python app.py

  HuggingFace Spaces:
    Add all three keys in Space Settings → Repository secrets.

If APP_PASSWORD is empty the app launches WITHOUT authentication.
If HF_TOKEN is empty, public models still work but gated models
(Stable Video Diffusion) will fail with a 401 error.
─────────────────────────────────────────────────────────────────────────────
"""

import os
import tempfile

import gradio as gr

from pipeline_manager import manager
from modules.text_to_video import generate_text_to_video
from modules.image_to_video import generate_image_to_video
from modules.video_to_video import generate_video_to_video
from modules.prompt_optimizer import optimize_prompt
from utils.health_check import run_all_checks, format_report

# ---------- Auth config (READ FROM ENV — never hardcode credentials) ----------
_AUTH_USER = os.environ.get("APP_USERNAME", "admin")
_AUTH_PASS = os.environ.get("APP_PASSWORD", "")          # empty = no auth
_auth      = (_AUTH_USER, _AUTH_PASS) if _AUTH_PASS else None

if not _AUTH_PASS:
    print(
        "\n⚠️  WARNING: APP_PASSWORD is not set. "
        "The app is running WITHOUT authentication.\n"
        "   Set APP_USERNAME and APP_PASSWORD environment variables to enable login.\n"
    )
else:
    print(f"🔒 Auth enabled. Login required as user: '{_AUTH_USER}'")

# ---------- HuggingFace token -----------------------------------------------
# All models now served from your own account — no public license gates.
#
# Private repos (HF_TOKEN required — these are your DEAD002 forks):
#   🔵 DEAD002/stable-video-diffusion-img2vid-xt  ← Image→Video tab
#   🔵 DEAD002/stable-diffusion-v1-5              ← Video→Video tab
#
# Public repos (no token needed):
#   🟢 damo-vilab/text-to-video-ms-1.7b           ← Text→Video
#   🟢 lllyasviel/control_v11p_sd15_*             ← Video→Video ControlNet weights
#   🟢 lllyasviel/Annotators                       ← Video→Video detectors
#   🟢 Qwen/Qwen2.5-1.5B-Instruct                 ← Prompt optimizer LLM
_HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

if _HF_TOKEN:
    try:
        from huggingface_hub import login
        login(token=_HF_TOKEN, add_to_git_credential=False)
        print("🤗 HuggingFace token loaded — private model forks (SVD + SD1.5) accessible.")
    except Exception as _e:
        print(f"⚠️  HF token login failed: {_e}")
else:
    print(
        "\n⚠️  WARNING: HF_TOKEN is not set.\n"
        "   Text→Video and the Prompt LLM will work fine (fully public models).\n"
        "   The following tabs will FAIL — they load from your PRIVATE repos:\n"
        "     🔵 Image→Video  (DEAD002/stable-video-diffusion-img2vid-xt)\n"
        "     🔵 Video→Video  (DEAD002/stable-diffusion-v1-5)\n"
        "   To fix: set HF_TOKEN=hf_yourtoken before launching.\n"
        "   Get your token at: https://huggingface.co/settings/tokens\n"
    )


# ---------- Helpers ----------

def _temp_video(prefix):
    """Unique temp-file path — prevents concurrent users from clobbering each other."""
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=".mp4")
    os.close(fd)
    return path


# ---------- Tab callbacks ----------

def run_text_to_video(prompt, long_text, use_llm, frames, steps, fps, seed):
    final_prompt = prompt
    try:
        if use_llm and long_text.strip():
            final_prompt = optimize_prompt(manager, long_text)
    except Exception as e:
        raise gr.Error(f"Prompt optimizer failed: {e}")

    if not final_prompt.strip():
        raise gr.Error("Enter a prompt, or paste a long text passage with 'Optimize with LLM' checked.")

    output_path = _temp_video("t2v_")
    try:
        path = generate_text_to_video(
            manager,
            prompt=final_prompt,
            num_frames=int(frames),
            num_inference_steps=int(steps),
            fps=int(fps),
            seed=seed or None,
            output_path=output_path,
        )
    except RuntimeError as e:
        msg = str(e)
        if "out of memory" in msg.lower():
            raise gr.Error("CUDA out of memory — lower Frames / Inference steps, then click 'Free VRAM' and retry.")
        raise gr.Error(f"Generation failed: {msg}")
    except Exception as e:
        raise gr.Error(f"Unexpected error during text-to-video: {e}")

    return path, path, final_prompt


def run_image_to_video(image, frames, steps, motion, fps, seed):
    if image is None:
        raise gr.Error("Upload a reference image first.")

    output_path = _temp_video("i2v_")
    try:
        path = generate_image_to_video(
            manager,
            image=image,
            num_frames=int(frames),
            num_inference_steps=int(steps),
            motion_bucket_id=int(motion),
            fps=int(fps),
            seed=seed or None,
            output_path=output_path,
        )
    except RuntimeError as e:
        msg = str(e)
        if "out of memory" in msg.lower():
            raise gr.Error("CUDA out of memory — lower Frames / Inference steps, then click 'Free VRAM' and retry.")
        raise gr.Error(f"Generation failed: {msg}")
    except Exception as e:
        raise gr.Error(f"Unexpected error during image-to-video: {e}")

    return path, path


def run_video_to_video(video, prompt, method, strength, steps, max_frames, progress=gr.Progress()):
    if video is None:
        raise gr.Error("Upload a reference video first.")
    if not prompt.strip():
        raise gr.Error("Describe the new style in the prompt box.")

    def cb(done, total):
        progress(done / total, desc=f"Styling frame {done}/{total}")

    output_path = _temp_video("v2v_")
    try:
        path = generate_video_to_video(
            manager,
            video_path=video,
            prompt=prompt,
            control_method=method,
            strength=float(strength),
            num_inference_steps=int(steps),
            max_frames=int(max_frames),
            progress_callback=cb,
            output_path=output_path,
        )
    except RuntimeError as e:
        msg = str(e)
        if "out of memory" in msg.lower():
            raise gr.Error("CUDA out of memory — lower Max frames / Inference steps, then click 'Free VRAM' and retry.")
        raise gr.Error(f"Generation failed: {msg}")
    except ValueError as e:
        raise gr.Error(f"Video read error: {e}")
    except Exception as e:
        raise gr.Error(f"Unexpected error during video-to-video: {e}")

    return path, path


def free_vram():
    try:
        manager.unload_all()
        return manager.vram_status()
    except Exception as e:
        return f"Error while freeing VRAM: {e}"


def run_health_check(skip_model_check):
    """Called by the System Status tab 'Run Check' button."""
    try:
        report = run_all_checks(check_models=not skip_model_check)
        text   = format_report(report)

        # Summarise pass/fail in the status line
        all_ok = (
            report["gpu"]["ok"]
            and report["hub"]["ok"]
            and all(v["ok"] for v in report["models"].values())
            and all(v["ok"] for v in report["packages"].values())
        )
        status = "✅ All systems go — ready to generate!" if all_ok else "⚠️  Some checks failed — see details below."
        return status, text
    except Exception as e:
        return "❌ Health check itself errored.", str(e)


# ---------- UI ----------

with gr.Blocks(title="Cloud Video Generator") as demo:
    gr.Markdown(
        "# Cloud Video Generator\n"
        "Private, open-source multimodal video generation running on free T4 GPUs.\n"
        "Only one model is kept in VRAM at a time — switching tabs and running a "
        "job automatically evicts whatever was previously loaded."
    )

    # ── Text → Video ─────────────────────────────────────────
    with gr.Tab("Text → Video"):
        with gr.Row():
            with gr.Column():
                t2v_prompt = gr.Textbox(label="Prompt", placeholder="A corgi surfing a wave, cinematic lighting")
                t2v_long_text = gr.Textbox(
                    label="Or paste a long passage (optional)", lines=6,
                    placeholder="Paste a paragraph or scene description here...",
                )
                t2v_use_llm = gr.Checkbox(label="Optimize long text with local LLM into a prompt")
                with gr.Accordion("Advanced", open=False):
                    t2v_frames = gr.Slider(8, 24, value=16, step=1, label="Frames")
                    t2v_steps  = gr.Slider(10, 40, value=25, step=1, label="Inference steps")
                    t2v_fps    = gr.Slider(4, 12, value=8,  step=1, label="Output FPS")
                    t2v_seed   = gr.Number(label="Seed (optional)", precision=0)
                t2v_btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                t2v_out          = gr.Video(label="Result")
                t2v_download     = gr.File(label="⬇ Download video", visible=False, interactive=False)
                t2v_used_prompt  = gr.Textbox(label="Prompt actually used", interactive=False)

        t2v_btn.click(
            run_text_to_video,
            inputs=[t2v_prompt, t2v_long_text, t2v_use_llm, t2v_frames, t2v_steps, t2v_fps, t2v_seed],
            outputs=[t2v_out, t2v_download, t2v_used_prompt],
        ).then(
            lambda p: gr.File(value=p, visible=True),
            inputs=[t2v_download], outputs=[t2v_download],
        )

    # ── Image → Video ────────────────────────────────────────
    with gr.Tab("Image → Video"):
        with gr.Row():
            with gr.Column():
                i2v_image = gr.Image(label="Reference image (becomes Frame 0)", type="pil")
                with gr.Accordion("Advanced", open=False):
                    i2v_frames = gr.Slider(14, 25, value=25, step=1, label="Frames")
                    i2v_steps  = gr.Slider(10, 40, value=25, step=1, label="Inference steps")
                    i2v_motion = gr.Slider(1, 255, value=127, step=1, label="Motion strength")
                    i2v_fps    = gr.Slider(4, 12, value=7,   step=1, label="Output FPS")
                    i2v_seed   = gr.Number(label="Seed (optional)", precision=0)
                i2v_btn = gr.Button("Animate", variant="primary")
            with gr.Column():
                i2v_out      = gr.Video(label="Result")
                i2v_download = gr.File(label="⬇ Download video", visible=False, interactive=False)

        i2v_btn.click(
            run_image_to_video,
            inputs=[i2v_image, i2v_frames, i2v_steps, i2v_motion, i2v_fps, i2v_seed],
            outputs=[i2v_out, i2v_download],
        ).then(
            lambda p: gr.File(value=p, visible=True),
            inputs=[i2v_download], outputs=[i2v_download],
        )

    # ── Video → Video ────────────────────────────────────────
    with gr.Tab("Video → Video"):
        with gr.Row():
            with gr.Column():
                v2v_video  = gr.Video(label="Reference video")
                v2v_prompt = gr.Textbox(label="New style prompt", placeholder="oil painting, van gogh style")
                v2v_method = gr.Dropdown(
                    ["softedge", "canny", "depth"], value="softedge",
                    label="Control method (structure preserved from the original)",
                )
                with gr.Accordion("Advanced", open=False):
                    v2v_strength   = gr.Slider(0.2, 0.9, value=0.65, step=0.05, label="Style strength")
                    v2v_steps      = gr.Slider(10, 30, value=20, step=1, label="Inference steps per frame")
                    v2v_max_frames = gr.Slider(8, 96, value=48, step=8, label="Max frames processed")
                v2v_btn = gr.Button("Restyle", variant="primary")
            with gr.Column():
                v2v_out      = gr.Video(label="Result")
                v2v_download = gr.File(label="⬇ Download video", visible=False, interactive=False)

        v2v_btn.click(
            run_video_to_video,
            inputs=[v2v_video, v2v_prompt, v2v_method, v2v_strength, v2v_steps, v2v_max_frames],
            outputs=[v2v_out, v2v_download],
        ).then(
            lambda p: gr.File(value=p, visible=True),
            inputs=[v2v_download], outputs=[v2v_download],
        )

    # ── System Status ────────────────────────────────────────
    with gr.Tab("🛠 System Status"):
        gr.Markdown(
            "### Pre-flight Health Check\n"
            "Verifies GPU, Hugging Face Hub connectivity, model repo accessibility "
            "(public / not removed / not gated), local cache status, and package versions.\n\n"
            "> **Model repos are checked via the HF Hub API — no weights are downloaded during this check.**"
        )
        with gr.Row():
            hc_status      = gr.Textbox(label="Overall status", interactive=False, value="Not checked yet")
            hc_skip_models = gr.Checkbox(
                label="Skip model-repo checks (faster, works offline)",
                value=False,
            )
        hc_btn    = gr.Button("Run Health Check", variant="primary")
        hc_report = gr.Textbox(
            label="Detailed report",
            interactive=False,
            lines=28,
            placeholder="Click 'Run Health Check' to inspect GPU, Hub, model repos, and packages.",
        )

        hc_btn.click(
            run_health_check,
            inputs=[hc_skip_models],
            outputs=[hc_status, hc_report],
        )

    # ── VRAM toolbar (always visible) ────────────────────────
    with gr.Row():
        vram_box = gr.Textbox(label="VRAM status", interactive=False, value="Not checked yet")
        free_btn = gr.Button("Free VRAM / unload models")
        free_btn.click(free_vram, outputs=vram_box)


# ---------- Launch ----------
if __name__ == "__main__":

    # ── Detect runtime environment ────────────────────────────────────────────
    _in_colab  = "google.colab"   in str(globals().get("__builtins__", ""))  \
                 or os.path.exists("/content")
    _in_kaggle = os.path.exists("/kaggle")
    _on_space  = os.environ.get("SPACE_ID", "")  # set automatically by HF Spaces

    # ── ngrok token (optional — needed only if Gradio share fails) ────────────
    # Set NGROK_TOKEN env var to your free ngrok auth token.
    # Get one at: https://dashboard.ngrok.com/get-started/your-authtoken
    _NGROK_TOKEN = os.environ.get("NGROK_TOKEN", "").strip()

    def _launch():
        """Try Gradio share → ngrok → plain local, in that order."""

        if _on_space:
            # HF Spaces: already has a public URL, share=True is unnecessary.
            print("🚀 Launching on Hugging Face Spaces (no share link needed).")
            demo.queue().launch(server_name="0.0.0.0", auth=_auth)
            return

        # ── Step 1: try Gradio's built-in share link ──────────────────────────
        try:
            import urllib.request
            urllib.request.urlopen("https://api.gradio.app", timeout=5)
            gradio_api_ok = True
        except Exception:
            gradio_api_ok = False

        if gradio_api_ok:
            print("🌐 Gradio share API reachable — launching with share=True ...")
            demo.queue().launch(share=True, auth=_auth)
            return

        # ── Step 2: fall back to ngrok tunnel ─────────────────────────────────
        print("⚠️  Gradio share API unreachable — trying ngrok tunnel ...")
        try:
            from pyngrok import ngrok as _ngrok, conf as _ngrok_conf
            if _NGROK_TOKEN:
                _ngrok.set_auth_token(_NGROK_TOKEN)
            elif not _ngrok_conf.get_default().auth_token:
                print(
                    "⚠️  NGROK_TOKEN not set. Tunnels created without an auth token\n"
                    "   expire after 2 hours and allow only 1 concurrent connection.\n"
                    "   Get a free token at: https://dashboard.ngrok.com/get-started/your-authtoken\n"
                    "   Then set: os.environ['NGROK_TOKEN'] = 'your_token'"
                )
            # Start Gradio on a fixed port, then punch a tunnel through
            _port = 7860
            _tunnel = _ngrok.connect(_port)
            public_url = _tunnel.public_url
            print(f"\n{'='*60}")
            print(f"  🔗 Public URL (ngrok):  {public_url}")
            if _auth:
                print(f"  👤 Username: {_AUTH_USER}")
                print(f"  🔒 Password: (the one you set in APP_PASSWORD)")
            print(f"{'='*60}\n")
            demo.queue().launch(
                server_name="0.0.0.0",
                server_port=_port,
                auth=_auth,
                share=False,   # ngrok is the tunnel
            )
        except ImportError:
            # ── Step 3: plain local server ────────────────────────────────────
            print(
                "\n❌ ngrok (pyngrok) is not installed.\n"
                "   Install it to get a public URL:\n"
                "     !pip install pyngrok\n"
                "   Or set NGROK_TOKEN and re-run.\n"
                "\n   Falling back to local server only (127.0.0.1:7860).\n"
                "   This is only accessible inside the current machine.\n"
            )
            demo.queue().launch(
                server_name="0.0.0.0",
                auth=_auth,
                share=False,
            )

    _launch()
