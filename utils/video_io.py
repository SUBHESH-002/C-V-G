"""
utils/video_io.py

Frame <-> video helpers shared by the video-to-video pipeline.
"""

import cv2
import imageio.v3 as iio
import numpy as np
from PIL import Image


def extract_frames(video_path, max_frames=None, target_size=None):
    """
    Read a video file into a list of PIL.Image frames plus its source fps.

    max_frames: hard cap so a long reference video can't blow past the
                time/VRAM budget of a free T4 session.
    target_size: (width, height) to resize frames to before returning.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 8.0

    frames = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        if target_size:
            img = img.resize(target_size, Image.LANCZOS)
        frames.append(img)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()

    if not frames:
        raise ValueError(f"No frames could be read from {video_path}")

    return frames, fps


def frames_to_video(frames, output_path, fps=8):
    """Stitch a list of PIL.Image frames back into an mp4 file."""
    arrays = [np.array(f.convert("RGB")) for f in frames]
    iio.imwrite(output_path, arrays, fps=fps, codec="libx264", quality=8)
    return output_path
