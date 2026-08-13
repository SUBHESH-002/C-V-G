"""
utils/health_check.py

Pre-flight connectivity and environment checks for the Cloud Video Generator.

Verifies:
  - CUDA / GPU availability and free VRAM
  - Internet / Hugging Face Hub reachability
  - Each model repo's accessibility (not gated, not removed, not 404)
  - Whether each model is already cached locally (skip download on next run)
  - Critical Python package installations and versions
"""

import importlib
import torch

# ---------- Model registry ----------
# Every model this project downloads. Checked against HF Hub on demand.
#
# Hosting status:
#   🔵 PRIVATE FORK — DEAD002's own copy (HF_TOKEN required, no license gate)
#   🟢 PUBLIC       — no token needed
REQUIRED_MODELS = {
    "Text→Video (public)       ": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "Image→Video (private fork)": "DEAD002/stable-video-diffusion-img2vid-xt",
    "Video→Video (private fork)": "DEAD002/stable-diffusion-v1-5",
    "ControlNet (public)       ": "lllyasviel/control_v11p_sd15_softedge",
    "Annotators (public)       ": "lllyasviel/Annotators",
    "Prompt LLM (public)       ": "Qwen/Qwen2.5-1.5B-Instruct",
}

# ---------- Package registry ----------
REQUIRED_PACKAGES = {
    "diffusers":     "diffusers",
    "transformers":  "transformers",
    "accelerate":    "accelerate",
    "gradio":        "gradio",
    "torch":         "torch",
    "cv2":           "cv2",
    "controlnet_aux":"controlnet_aux",
    "PIL":           "PIL",
    "imageio":       "imageio",
    "safetensors":   "safetensors",
    "sentencepiece": "sentencepiece",
}


# ---------- Individual checks ----------

def check_gpu():
    """Returns (ok: bool, message: str)."""
    if not torch.cuda.is_available():
        return False, "No CUDA GPU detected — generation will be extremely slow on CPU."
    try:
        free, total = torch.cuda.mem_get_info()
        name = torch.cuda.get_device_name(0)
        used_gb = (total - free) / 1e9
        total_gb = total / 1e9
        free_gb  = free / 1e9
        warn = " ⚠️ Less than 8 GB free — consider freeing VRAM before generating." if free_gb < 8 else ""
        return True, f"{name}  |  {total_gb:.1f} GB total  |  {free_gb:.1f} GB free  |  {used_gb:.1f} GB used{warn}"
    except Exception as e:
        return False, f"GPU detected but VRAM query failed: {e}"


def check_hub_connectivity():
    """Pings the HuggingFace Hub homepage to confirm internet access."""
    try:
        import urllib.request
        with urllib.request.urlopen("https://huggingface.co", timeout=6) as resp:
            if resp.status < 400:
                return True, "Hugging Face Hub is reachable."
            return False, f"Hub returned HTTP {resp.status}."
    except Exception as e:
        return False, f"Cannot reach Hugging Face Hub: {e}"


def check_model_repo(repo_id: str):
    """
    Checks that:
      1. The HF Hub repo exists and is public / accessible with your token.
      2. Whether it is already cached locally (no re-download needed).

    Returns (ok: bool, message: str).
    """
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.model_info(repo_id, timeout=10)   # raises RepositoryNotFoundError if 404/private
    except Exception as e:
        return False, f"Not accessible on HF Hub — {type(e).__name__}: {e}"

    # Check local cache
    try:
        from huggingface_hub import scan_cache_dir
        cached_ids = {r.repo_id for r in scan_cache_dir().repos}
        if repo_id in cached_ids:
            return True, "Reachable on Hub  +  already cached locally (no download needed)"
        return True, "Reachable on Hub  —  not yet cached (will download on first use)"
    except Exception:
        return True, "Reachable on Hub  —  cache status unknown"


def check_packages():
    """Returns dict[pkg_label -> (ok, version_str)]."""
    results = {}
    for label, import_name in REQUIRED_PACKAGES.items():
        try:
            mod = importlib.import_module(import_name)
            ver = getattr(mod, "__version__", "installed")
            results[label] = (True, ver)
        except ImportError:
            results[label] = (False, "NOT INSTALLED")
    return results


# ---------- Full report ----------

def run_all_checks(check_models: bool = True):
    """
    Runs every check and returns a structured dict.

    check_models=False skips the per-repo HF Hub calls (faster, offline-safe).
    """
    report = {}

    report["gpu"] = dict(zip(("ok", "message"), check_gpu()))
    report["hub"] = dict(zip(("ok", "message"), check_hub_connectivity()))

    report["models"] = {}
    if check_models and report["hub"]["ok"]:
        for name, repo_id in REQUIRED_MODELS.items():
            ok, msg = check_model_repo(repo_id)
            report["models"][name.strip()] = {"repo": repo_id, "ok": ok, "message": msg}
    elif not report["hub"]["ok"]:
        for name, repo_id in REQUIRED_MODELS.items():
            report["models"][name.strip()] = {
                "repo": repo_id, "ok": None,
                "message": "Skipped — Hub not reachable",
            }

    pkg_results = check_packages()
    report["packages"] = {
        label: {"ok": ok, "version": ver}
        for label, (ok, ver) in pkg_results.items()
    }

    return report


def format_report(report: dict) -> str:
    """Formats the structured report dict into a human-readable string for the UI."""
    lines = []

    # ── GPU ──────────────────────────────────────────────────
    g = report["gpu"]
    lines.append(f"{'✅' if g['ok'] else '⚠️ '} GPU")
    lines.append(f"    {g['message']}")
    lines.append("")

    # ── Hub ──────────────────────────────────────────────────
    h = report["hub"]
    lines.append(f"{'✅' if h['ok'] else '❌'} Hugging Face Hub connectivity")
    lines.append(f"    {h['message']}")
    lines.append("")

    # ── Model repos ──────────────────────────────────────────
    lines.append("── Model Repos ──────────────────────────────────────────────")
    if report["models"]:
        for name, info in report["models"].items():
            ok = info["ok"]
            icon = "✅" if ok is True else ("⚠️ " if ok is None else "❌")
            lines.append(f"  {icon}  {name}")
            lines.append(f"       {info['message']}")
            if not ok:
                lines.append(f"       repo: {info['repo']}")
    else:
        lines.append("  (model check skipped — run with Hub connectivity enabled)")
    lines.append("")

    # ── Packages ─────────────────────────────────────────────
    lines.append("── Python Packages ─────────────────────────────────────────")
    for label, info in report["packages"].items():
        icon = "✅" if info["ok"] else "❌"
        lines.append(f"  {icon}  {label:<16}  {info.get('version', '?')}")

    return "\n".join(lines)
