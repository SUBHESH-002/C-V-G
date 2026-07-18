"""
modules/image_to_video.py

Image-to-video: bypasses text-to-video entirely. The reference image
becomes Frame 0, and Stable Video Diffusion predicts + animates the
frames that follow.

decode_chunk_size=2 is the key VRAM guardrail here: SVD decodes latents
back to pixel space through the VAE in small chunks instead of all at
once, which is what keeps this pipeline under the T4's 16GB ceiling.
"""

import torch
from diffusers.utils import export_to_video, load_image


def generate_image_to_video(
    manager,
    image,
    num_frames=25,
    num_inference_steps=25,
    motion_bucket_id=127,
    noise_aug_strength=0.02,
    fps=7,
    decode_chunk_size=2,
    output_path="output_i2v.mp4",
    seed=None,
):
    pipe = manager.get_image_to_video()

    if isinstance(image, str):
        image = load_image(image)
    image = image.convert("RGB").resize((1024, 576))  # SVD's native training resolution

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

    frames = pipe(
        image,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        motion_bucket_id=motion_bucket_id,   # higher = more motion, less fidelity
        noise_aug_strength=noise_aug_strength,
        decode_chunk_size=decode_chunk_size,  # VRAM guardrail, do not raise past 2-4 on a T4
        generator=generator,
    ).frames[0]

    export_to_video(frames, output_path, fps=fps)
    return output_path
