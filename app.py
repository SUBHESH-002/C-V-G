"""
app.py

Gradio front-end for the Cloud Video Generator.

Works unmodified inside a Google Colab cell, a Kaggle Notebook, or as the
entrypoint for a Hugging Face Space -- the "Rotational Shift" deployment
pattern: same codebase, swap platforms whenever one's free GPU quota runs
out. See README.md for platform-specific launch steps.
"""

import gradio as gr

from pipeline_manager import manager
from modules.text_to_video import generate_text_to_video
from modules.image_to_video import generate_image_to_video
from modules.video_to_video import generate_video_to_video
from modules.prompt_optimizer import optimize_prompt


# ---------- Tab callbacks ----------

def run_text_to_video(prompt, long_text, use_llm, frames, steps, fps, seed):
    final_prompt = prompt
    if use_llm and long_text.strip():
        final_prompt = optimize_prompt(manager, long_text)
    if not final_prompt.strip():
        raise gr.Error("Enter a prompt, or paste a long text passage with 'Optimize with LLM' checked.")

    path = generate_text_to_video(
        manager,
        prompt=final_prompt,
        num_frames=int(frames),
        num_inference_steps=int(steps),
        fps=int(fps),
        seed=seed or None,
    )
    return path, final_prompt


def run_image_to_video(image, frames, steps, motion, fps, seed):
    if image is None:
        raise gr.Error("Upload a reference image first.")
    path = generate_image_to_video(
        manager,
        image=image,
        num_frames=int(frames),
        num_inference_steps=int(steps),
        motion_bucket_id=int(motion),
        fps=int(fps),
        seed=seed or None,
    )
    return path


def run_video_to_video(video, prompt, method, strength, steps, max_frames, progress=gr.Progress()):
    if video is None:
        raise gr.Error("Upload a reference video first.")
    if not prompt.strip():
        raise gr.Error("Describe the new style in the prompt box.")

    def cb(done, total):
        progress(done / total, desc=f"Styling frame {done}/{total}")

    path = generate_video_to_video(
        manager,
        video_path=video,
        prompt=prompt,
        control_method=method,
        strength=float(strength),
        num_inference_steps=int(steps),
        max_frames=int(max_frames),
        progress_callback=cb,
    )
    return path


def free_vram():
    manager.unload_all()
    return manager.vram_status()


# ---------- UI ----------

with gr.Blocks(title="Cloud Video Generator") as demo:
    gr.Markdown(
        "# Cloud Video Generator\n"
        "Private, open-source multimodal video generation running on free T4 GPUs.\n"
        "Only one model is kept in VRAM at a time -- switching tabs and running a "
        "job automatically evicts whatever was previously loaded."
    )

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
                    t2v_steps = gr.Slider(10, 40, value=25, step=1, label="Inference steps")
                    t2v_fps = gr.Slider(4, 12, value=8, step=1, label="Output FPS")
                    t2v_seed = gr.Number(label="Seed (optional)", precision=0)
                t2v_btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                t2v_out = gr.Video(label="Result")
                t2v_used_prompt = gr.Textbox(label="Prompt actually used", interactive=False)

        t2v_btn.click(
            run_text_to_video,
            inputs=[t2v_prompt, t2v_long_text, t2v_use_llm, t2v_frames, t2v_steps, t2v_fps, t2v_seed],
            outputs=[t2v_out, t2v_used_prompt],
        )

    with gr.Tab("Image → Video"):
        with gr.Row():
            with gr.Column():
                i2v_image = gr.Image(label="Reference image (becomes Frame 0)", type="pil")
                with gr.Accordion("Advanced", open=False):
                    i2v_frames = gr.Slider(14, 25, value=25, step=1, label="Frames")
                    i2v_steps = gr.Slider(10, 40, value=25, step=1, label="Inference steps")
                    i2v_motion = gr.Slider(1, 255, value=127, step=1, label="Motion strength")
                    i2v_fps = gr.Slider(4, 12, value=7, step=1, label="Output FPS")
                    i2v_seed = gr.Number(label="Seed (optional)", precision=0)
                i2v_btn = gr.Button("Animate", variant="primary")
            with gr.Column():
                i2v_out = gr.Video(label="Result")

        i2v_btn.click(
            run_image_to_video,
            inputs=[i2v_image, i2v_frames, i2v_steps, i2v_motion, i2v_fps, i2v_seed],
            outputs=i2v_out,
        )

    with gr.Tab("Video → Video"):
        with gr.Row():
            with gr.Column():
                v2v_video = gr.Video(label="Reference video")
                v2v_prompt = gr.Textbox(label="New style prompt", placeholder="oil painting, van gogh style")
                v2v_method = gr.Dropdown(
                    ["softedge", "canny", "depth"], value="softedge",
                    label="Control method (structure preserved from the original)",
                )
                with gr.Accordion("Advanced", open=False):
                    v2v_strength = gr.Slider(0.2, 0.9, value=0.65, step=0.05, label="Style strength")
                    v2v_steps = gr.Slider(10, 30, value=20, step=1, label="Inference steps per frame")
                    v2v_max_frames = gr.Slider(8, 96, value=48, step=8, label="Max frames processed")
                v2v_btn = gr.Button("Restyle", variant="primary")
            with gr.Column():
                v2v_out = gr.Video(label="Result")

        v2v_btn.click(
            run_video_to_video,
            inputs=[v2v_video, v2v_prompt, v2v_method, v2v_strength, v2v_steps, v2v_max_frames],
            outputs=v2v_out,
        )

    with gr.Row():
        vram_box = gr.Textbox(label="VRAM status", interactive=False, value="Not checked yet")
        free_btn = gr.Button("Free VRAM / unload models")
        free_btn.click(free_vram, outputs=vram_box)


if __name__ == "__main__":
    # share=True gives you a public URL from inside Colab/Kaggle notebooks.
    # On a Hugging Face Space it's unnecessary -- the Space itself is the public URL.
    demo.queue().launch(share=True)
