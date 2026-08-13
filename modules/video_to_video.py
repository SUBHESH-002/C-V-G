"""
modules/video_to_video.py

Breaks a reference video into frames, extracts a structure map from each
frame (edges / depth), and runs a ControlNet-guided SD1.5 img2img pass
conditioned on a text prompt to restyle it, then re-stitches the result.

This is the most VRAM- and time-hungry path in the pipeline because it
runs one full diffusion pass per frame. A fixed generator seed is reused
across every frame to reduce (not eliminate) flicker between frames -- for
production-quality temporal consistency you'd want a proper video model
(e.g. an AnimateDiff/ControlNet-video combo) rather than this frame-by-frame
approach, which is the tradeoff we accept to stay inside 16GB.
"""

import torch
import numpy as np
from PIL import Image

from utils.video_io import extract_frames, frames_to_video


CONTROLNET_IDS = {
    "canny": "lllyasviel/control_v11p_sd15_canny",
    "softedge": "lllyasviel/control_v11p_sd15_softedge",
    "depth": "lllyasviel/control_v11f1p_sd15_depth",
}

_detector_cache = {}


def _make_control_image(frame: Image.Image, method: str):
    if method == "canny":
        import cv2
        arr = np.array(frame)
        edges = cv2.Canny(arr, 100, 200)
        edges = np.stack([edges] * 3, axis=-1)
        return Image.fromarray(edges)

    if method == "softedge":
        if "softedge" not in _detector_cache:
            try:
                from controlnet_aux import PidiNetDetector
                _detector_cache["softedge"] = PidiNetDetector.from_pretrained("lllyasviel/Annotators")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load SoftEdge detector (controlnet_aux): {e}. "
                    "Ensure 'controlnet_aux' is installed and internet is available."
                ) from e
        return _detector_cache["softedge"](frame)

    if method == "depth":
        if "depth" not in _detector_cache:
            try:
                from controlnet_aux import MidasDetector
                _detector_cache["depth"] = MidasDetector.from_pretrained("lllyasviel/Annotators")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load Depth (MiDaS) detector (controlnet_aux): {e}. "
                    "Ensure 'controlnet_aux' is installed and internet is available."
                ) from e
        return _detector_cache["depth"](frame)

    raise ValueError(f"Unknown control method: {method}")


def generate_video_to_video(
    manager,
    video_path,
    prompt,
    negative_prompt="low quality, blurry, flicker, watermark",
    control_method="softedge",
    strength=0.65,
    controlnet_conditioning_scale=1.0,
    num_inference_steps=20,
    guidance_scale=7.5,
    max_frames=48,
    output_path="output_v2v.mp4",
    seed=42,
    progress_callback=None,
):
    frames, fps = extract_frames(video_path, max_frames=max_frames, target_size=(512, 512))

    pipe = manager.get_controlnet_sd(CONTROLNET_IDS[control_method])

    styled_frames = []
    for i, frame in enumerate(frames):
        control_image = _make_control_image(frame, control_method)

        # Same seed every frame: cheap, partial hedge against flicker.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=frame,
            control_image=control_image,
            strength=strength,
            controlnet_conditioning_scale=controlnet_conditioning_scale,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]

        styled_frames.append(result)
        if progress_callback:
            progress_callback(i + 1, len(frames))

    frames_to_video(styled_frames, output_path, fps=fps)
    return output_path
