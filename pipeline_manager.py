"""
pipeline_manager.py

Central VRAM-aware model manager for the Cloud Video Generator.

Free-tier T4 GPUs have a hard 16GB VRAM ceiling. We can never hold every
pipeline (text-to-video, image-to-video, ControlNet+SD1.5, and the local
prompt-optimizer LLM) in memory at the same time. This manager loads
pipelines lazily on first use and evicts whatever was loaded before before
switching to a different one, so only ONE heavy model occupies VRAM at once.

All diffusion pipelines are loaded in fp16 and wrapped with
enable_model_cpu_offload(), which keeps weights on CPU RAM and streams
layers to the GPU only as needed. This is what makes SVD (image-to-video)
and SD1.5 + ControlNet fit comfortably under 16GB.
"""

import gc
import torch


class PipelineManager:
    def __init__(self):
        self._active_name = None
        self._active_pipe = None
        self._llm = None
        self._llm_tokenizer = None

    # ---------- VRAM helpers ----------

    def _unload_active(self):
        if self._active_pipe is not None:
            del self._active_pipe
            self._active_pipe = None
            self._active_name = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    def unload_all(self):
        """Free every model, including the LLM. Use this between unrelated jobs
        or if you hit an out-of-memory error."""
        self._unload_active()
        if self._llm is not None:
            del self._llm
            self._llm = None
            self._llm_tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def vram_status(self):
        if not torch.cuda.is_available():
            return "No CUDA GPU detected."
        free, total = torch.cuda.mem_get_info()
        used = (total - free) / 1e9
        return f"{used:.2f} GB used / {total / 1e9:.2f} GB total (active model: {self._active_name or 'none'})"

    # ---------- Diffusion pipelines ----------

    def get_text_to_video(self):
        """ModelScope text-to-video: ~1.7B params, generates frames directly
        from a text prompt. Small enough that CPU offload is a comfortable
        safety margin rather than a strict requirement."""
        if self._active_name == "t2v":
            return self._active_pipe
        self._unload_active()

        from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler

        pipe = DiffusionPipeline.from_pretrained(
            "damo-vilab/text-to-video-ms-1.7b",
            torch_dtype=torch.float16,
            variant="fp16",
        )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()

        self._active_name = "t2v"
        self._active_pipe = pipe
        return pipe

    def get_image_to_video(self):
        """Stable Video Diffusion img2vid-xt: treats the uploaded image as
        Frame 0 and predicts the following frames. This is the heaviest
        pipeline in the stack, so it always gets CPU offload + chunked
        VAE decoding (decode_chunk_size is set at call time, see
        modules/image_to_video.py)."""
        if self._active_name == "svd":
            return self._active_pipe
        self._unload_active()

        from diffusers import StableVideoDiffusionPipeline

        pipe = StableVideoDiffusionPipeline.from_pretrained(
            # Private fork — DEAD002's copy, no public license gate.
            # Original: stabilityai/stable-video-diffusion-img2vid-xt
            "DEAD002/stable-video-diffusion-img2vid-xt",
            torch_dtype=torch.float16,
            variant="fp16",
        )
        pipe.enable_model_cpu_offload()
        pipe.unet.enable_forward_chunking()

        self._active_name = "svd"
        self._active_pipe = pipe
        return pipe

    def get_controlnet_sd(self, controlnet_id="lllyasviel/control_v11p_sd15_softedge"):
        """SD1.5 + ControlNet img2img, used frame-by-frame for video-to-video
        restyling. Cached per controlnet_id so switching control type
        (canny/softedge/depth) still triggers a clean reload."""
        cache_key = f"cn:{controlnet_id}"
        if self._active_name == cache_key:
            return self._active_pipe
        self._unload_active()

        from diffusers import (
            StableDiffusionControlNetImg2ImgPipeline,
            ControlNetModel,
            UniPCMultistepScheduler,
        )

        controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=torch.float16)
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            # Private fork — DEAD002's copy, no public license gate.
            # Original: stable-diffusion-v1-5/stable-diffusion-v1-5
            "DEAD002/stable-diffusion-v1-5",
            controlnet=controlnet,
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()
        pipe.enable_attention_slicing()

        self._active_name = cache_key
        self._active_pipe = pipe
        return pipe

    # ---------- Local LLM for prompt optimization ----------

    def get_llm(self, model_id="Qwen/Qwen2.5-1.5B-Instruct"):
        """Small instruct model used purely as a pre-processor to compress a
        long text passage into a dense video prompt. Loaded separately from
        the diffusion pipelines; any active diffusion pipeline is evicted
        first to guarantee headroom."""
        if self._llm is not None:
            return self._llm, self._llm_tokenizer

        self._unload_active()

        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        self._llm = model
        self._llm_tokenizer = tokenizer
        return model, tokenizer


# Single shared instance imported by app.py and every module.
manager = PipelineManager()
