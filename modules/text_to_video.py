"""
modules/text_to_video.py

Baseline text-to-video: the model generates frames directly from a text
prompt, no reference image involved.
"""

import torch
from diffusers.utils import export_to_video


def generate_text_to_video(
    manager,
    prompt,
    negative_prompt="low quality, blurry, distorted, watermark",
    num_frames=16,
    num_inference_steps=25,
    guidance_scale=9.0,
    fps=8,
    output_path="output_t2v.mp4",
    seed=None,
):
    pipe = manager.get_text_to_video()

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    frames = result.frames[0]
    export_to_video(frames, output_path, fps=fps)
    return output_path
