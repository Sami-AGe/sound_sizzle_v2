"""
ComfyUI Client — wraps the ComfyUI REST API for local image generation.

Provides the same interface as HuggingFace's InferenceClient so it can be
used as a drop-in replacement:
  text_to_image(prompt, model=None, negative_prompt=None, width, height,
                num_inference_steps, guidance_scale, seed, **kwargs)
  image_to_image(image, prompt, model=None, negative_prompt=None,
                 strength, width, height, num_inference_steps,
                 guidance_scale, seed, **kwargs)

Both methods return PIL.Image.Image, just like InferenceClient does.

Usage:
    from comfyui_client import ComfyUIClient
    client = ComfyUIClient()
    img = client.text_to_image(prompt="a cat", seed=42)
    img2 = client.image_to_image(image=img, prompt="a cat wearing a hat", strength=0.2)
"""

import os
import io
import time
import json
import requests
from PIL import Image

COMFYUI_HOST = os.environ.get("COMFYUI_HOST", "http://192.168.1.10:8188")
COMFYUI_MODEL = os.environ.get("COMFYUI_MODEL", "meinamix_v12Final.safetensors")
COMFYUI_TIMEOUT = int(os.environ.get("COMFYUI_TIMEOUT", "600"))  # 600s default for CPU/RX580
COMFYUI_MAX_RETRIES = int(os.environ.get("COMFYUI_MAX_RETRIES", "3"))

# IP-Adapter (optional, Quality mode). Needs the ComfyUI_IPAdapter_plus add-on
# and 2 files: the IP-Adapter model in ComfyUI/models/ipadapter and the CLIP
# vision model in ComfyUI/models/clip_vision. If ComfyUI rejects the workflow,
# the client disables IP-Adapter for the run and frames use the old method.
IPADAPTER_ENABLED = os.environ.get("IPADAPTER_ENABLED", "true").lower() in ("1", "true", "yes", "on")
IPADAPTER_MODEL = os.environ.get("IPADAPTER_MODEL", "ip-adapter-plus_sd15.safetensors")
CLIP_VISION_MODEL = os.environ.get("CLIP_VISION_MODEL", "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors")
IPADAPTER_WEIGHT = float(os.environ.get("IPADAPTER_WEIGHT", "0.8"))


class ComfyUIClient:
    """Minimal REST client for ComfyUI's built-in HTTP server.

    The ComfyUI server exposes endpoints at /prompt, /history/<id>,
    /view, and /upload. This client submits workflow JSON graphs,
    polls for completion, and downloads output images as PIL Images.
    """

    def __init__(self, host: str = None, model_name: str = None):
        self.host = host or COMFYUI_HOST
        self.model_name = model_name or COMFYUI_MODEL
        self.session = requests.Session()
        self.ipadapter_ok = True  # set False if ComfyUI rejects IP-Adapter once (HTTP 400/422)
        self.ipadapter_last_error = None
        # Verify API is reachable
        self._check_health()

    def _check_health(self):
        """Verify ComfyUI is running. Logs a warning if unreachable but does not
        raise — the server must start even when ComfyUI is temporarily down.
        Actual connection errors during generation are handled by the retry
        logic in text_to_image() and image_to_image()."""
        try:
            self.session.get(f"{self.host}/view", timeout=5)
            # /view without params returns 400 or empty, but the host is reachable
        except requests.ConnectionError:
            print(f"[ComfyUI] WARNING: ComfyUI not reachable at {self.host} — "
                  f"will retry on generation")

    def submit_prompt(self, workflow: dict) -> str:
        """POST a workflow JSON to ComfyUI. Returns prompt_id."""
        resp = self.session.post(
            f"{self.host}/prompt",
            json={"prompt": workflow, "extra_data": {}}
        )
        resp.raise_for_status()
        return resp.json()["prompt_id"]

    def wait_for_result(self, prompt_id: str, timeout: int = None) -> dict:
        """
        Poll /history until the prompt completes. Returns the history entry.

        On timeout, raises TimeoutError with the prompt_id for debugging.
        The default timeout is COMFYUI_TIMEOUT (600s) to accommodate CPU
        generation on GPUs like the RX580 that lack CUDA support.
        """
        if timeout is None:
            timeout = COMFYUI_TIMEOUT
        start = time.time()
        while time.time() - start < timeout:
            resp = self.session.get(f"{self.host}/history/{prompt_id}")
            if resp.status_code == 404:
                time.sleep(0.5)
                continue
            history = resp.json()
            if prompt_id in history:
                entry = history[prompt_id]
                if entry.get("status", {}).get("completed"):
                    return entry
            time.sleep(0.5)
        raise TimeoutError(
            f"ComfyUI prompt {prompt_id} did not complete within {timeout}s. "
            f"This may indicate VRAM/OOM issues or slow CPU generation. "
            f"Check the ComfyUI server logs for details."
        )

    def get_image(self, prompt_id: str, filename: str,
                  subfolder: str = "", img_type: str = "output") -> Image.Image:
        """Download an output image via /view endpoint. Returns PIL Image."""
        resp = self.session.get(
            f"{self.host}/view",
            params={"prompt_id": prompt_id, "filename": filename,
                    "subfolder": subfolder, "type": img_type}
        )
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")

    def upload_image(self, image: Image.Image, filename: str) -> str:
        """Upload a PIL image to ComfyUI's input/ directory. Returns the filename."""
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        resp = self.session.post(
            f"{self.host}/upload/image",
            files={"image": (filename, buf, "image/png")},
            data={"subfolder": "", "type": "input", "overwrite": "true"}
        )
        resp.raise_for_status()
        return resp.json().get("name", filename)

    def text_to_image(self, prompt, model=None, negative_prompt=None,
                      width=768, height=768, num_inference_steps=20,
                      guidance_scale=7.5, seed=None, **kwargs) -> Image.Image:
        """
        Mirrors InferenceClient.text_to_image() interface.
        Generates an image from a text prompt using ComfyUI.

        The ``model`` parameter accepts a ComfyUI checkpoint filename.
        If a HuggingFace model ID (containing '/') is passed, it is ignored
        and the checkpoint falls back to ``ckpt_name`` kwarg or ``COMFYUI_MODEL``.

        Retries on failure (timeout, OOM, etc.) up to COMFYUI_MAX_RETRIES times.
        """
        # model (HuggingFace-style) maps to checkpoint name in ComfyUI mode
        # Ignore HuggingFace model IDs (containing '/') — they're not ComfyUI checkpoints
        if model and "/" not in model:
            ckpt_name = model
        else:
            ckpt_name = kwargs.get("ckpt_name", self.model_name)
        last_error = None
        for attempt in range(1, COMFYUI_MAX_RETRIES + 1):
            try:
                workflow = build_t2i_workflow(
                    ckpt_name=ckpt_name,
                    positive_prompt=prompt,
                    negative_prompt=negative_prompt or "",
                    width=width, height=height,
                    steps=num_inference_steps,
                    cfg=guidance_scale,
                    seed=_resolve_seed(seed),
                    sampler_name=kwargs.get("sampler_name", "euler"),
                    scheduler=kwargs.get("scheduler", "normal"),
                    lora_file=kwargs.get("lora_file"),
                    lora_weight=kwargs.get("lora_weight", 0.75),
                    filename_prefix=f"audiostory_{int(time.time())}_{attempt}"
                )
                prompt_id = self.submit_prompt(workflow)
                history = self.wait_for_result(prompt_id)
                # Extract the first output image from SaveImage node (node "7")
                # ComfyUI 0.3.48 returns images as list of dicts: [{"filename":..., "subfolder":..., "type":...}]
                images = history["outputs"]["7"]["images"]
                img_info = images[0]
                filename = img_info["filename"]
                subfolder = img_info.get("subfolder", "")
                img_type = img_info.get("type", "output")
                return self.get_image(prompt_id, filename, subfolder, img_type)
            except (TimeoutError, requests.RequestException, KeyError, IndexError) as e:
                last_error = e
                if attempt < COMFYUI_MAX_RETRIES:
                    print(f"[ComfyUI] text_to_image attempt {attempt}/{COMFYUI_MAX_RETRIES} failed: {e}")
                    print(f"[ComfyUI] Retrying in 5s...")
                    time.sleep(5)
        raise RuntimeError(
            f"ComfyUI text_to_image failed after {COMFYUI_MAX_RETRIES} attempts. "
            f"Last error: {last_error}"
        )

    def image_to_image(self, image, prompt, model=None, negative_prompt=None,
                       strength=0.3, width=768, height=768,
                       num_inference_steps=20, guidance_scale=7.5,
                       seed=None, **kwargs) -> Image.Image:
        """
        Mirrors InferenceClient.image_to_image() interface.
        Generates an image by modifying a reference image using ComfyUI img2img.
        strength=0.82 -> denoise=0.82 (heavy change), strength=0.22 -> denoise=0.22 (subtle).

        The ``model`` parameter accepts a ComfyUI checkpoint filename.
        If a HuggingFace model ID (containing '/') is passed, it is ignored
        and the checkpoint falls back to ``ckpt_name`` kwarg or ``COMFYUI_MODEL``.

        Retries on failure up to COMFYUI_MAX_RETRIES times.
        """
        # model (HuggingFace-style) maps to checkpoint name in ComfyUI mode
        # Ignore HuggingFace model IDs (containing '/') — they're not ComfyUI checkpoints
        if model and "/" not in model:
            ckpt_name = model
        else:
            ckpt_name = kwargs.get("ckpt_name", self.model_name)
        # IP-Adapter (optional): copies the character look from a reference
        # picture into the frame. If ComfyUI rejects the workflow (add-on or
        # files missing), disable it for this run and retry without it.
        ipa_image = kwargs.get("ipadapter_image")
        use_ipa = bool(ipa_image is not None and self.ipadapter_ok and IPADAPTER_ENABLED)
        if ipa_image is not None and not IPADAPTER_ENABLED:
            print("[ComfyUI] IP-Adapter is OFF (IPADAPTER_ENABLED=false) — img2img only")
        elif ipa_image is not None and not self.ipadapter_ok:
            print("[ComfyUI] IP-Adapter is OFF for this run (ComfyUI rejected it earlier) — img2img only")
        last_error = None
        for attempt in range(1, COMFYUI_MAX_RETRIES + 1):
            try:
                # Upload the init image
                timestamp = int(time.time())
                fname = f"audiostory_img2img_{timestamp}_{attempt}.png"
                self.upload_image(image, fname)
                attempt_seed = _resolve_seed(seed)
                ipa_file = None
                if use_ipa:
                    ipa_file = f"audiostory_ipadapter_{timestamp}_{attempt}.png"
                    self.upload_image(ipa_image, ipa_file)

                def _make_workflow(with_ipa):
                    return build_img2img_workflow(
                        ckpt_name=ckpt_name,
                        positive_prompt=prompt,
                        negative_prompt=negative_prompt or "",
                        init_image_filename=fname,
                        denoise=strength,  # img2img strength maps directly to KSampler.denoise
                        width=width, height=height,
                        steps=num_inference_steps,
                        cfg=guidance_scale,
                        seed=attempt_seed,
                        sampler_name=kwargs.get("sampler_name", "euler"),
                        scheduler=kwargs.get("scheduler", "normal"),
                        lora_file=kwargs.get("lora_file"),
                        lora_weight=kwargs.get("lora_weight", 0.75),
                        filename_prefix=f"audiostory_img2img_{timestamp}_{attempt}",
                        ipadapter_image_filename=ipa_file if with_ipa else None,
                        ipadapter_model=kwargs.get("ipadapter_model", IPADAPTER_MODEL),
                        clip_vision_model=kwargs.get("clip_vision_model", CLIP_VISION_MODEL),
                        ipadapter_weight=kwargs.get("ipadapter_weight", IPADAPTER_WEIGHT),
                    )

                try:
                    prompt_id = self.submit_prompt(_make_workflow(use_ipa))
                except requests.RequestException as e:
                    if not use_ipa:
                        raise
                    resp = getattr(e, "response", None)
                    detail = f" — {resp.text[:500]}" if resp is not None else ""
                    status = getattr(resp, "status_code", None)
                    self.ipadapter_last_error = f"{e}{detail}"
                    print(f"[ComfyUI] IP-Adapter rejected for this image: {e}{detail}")
                    if status in (400, 422):
                        # ComfyUI checked the graph and refused the IP-Adapter
                        # nodes/files. Keep it off until the server restarts.
                        print("[ComfyUI] WARNING: IP-Adapter disabled for this run. "
                              "Frames use the old method. Check the add-on, the files and their names.")
                        self.ipadapter_ok = False
                    else:
                        # Server/connection error, not a bad graph. Use no
                        # IP-Adapter for this image only and try again next time.
                        print("[ComfyUI] IP-Adapter skipped for this image only; will retry on the next image.")
                    use_ipa = False
                    prompt_id = self.submit_prompt(_make_workflow(False))
                history = self.wait_for_result(prompt_id)
                # Extract the first output image from SaveImage node (node "8")
                # ComfyUI 0.3.48 returns images as list of dicts: [{"filename":..., "subfolder":..., "type":...}]
                images = history["outputs"]["8"]["images"]
                img_info = images[0]
                filename = img_info["filename"]
                subfolder = img_info.get("subfolder", "")
                img_type = img_info.get("type", "output")
                return self.get_image(prompt_id, filename, subfolder, img_type)
            except (TimeoutError, requests.RequestException, KeyError, IndexError) as e:
                last_error = e
                if attempt < COMFYUI_MAX_RETRIES:
                    print(f"[ComfyUI] image_to_image attempt {attempt}/{COMFYUI_MAX_RETRIES} failed: {e}")
                    print(f"[ComfyUI] Retrying in 5s...")
                    time.sleep(5)
        raise RuntimeError(
            f"ComfyUI image_to_image failed after {COMFYUI_MAX_RETRIES} attempts. "
            f"Last error: {last_error}"
        )


# ─────────────────────────────────────────────────────────────────────────
# Workflow builders — construct ComfyUI node-graph JSON
# ─────────────────────────────────────────────────────────────────────────

def _resolve_seed(seed):
    """Never let a seed silently collapse to 0.

    The old `seed or 0` idiom mapped BOTH None (caller forgot) and -1 (caller
    meant "random") to seed 0 — every quality-mode keyframe in job 1b0db6d8 ran
    with seed 0 because scene_seed was None. None/negative now means "pick a
    random seed here"; 0 stays a legitimate explicit seed.
    """
    if seed is None or (isinstance(seed, int) and seed < 0):
        import random
        return random.randint(0, 2**32 - 1)
    return int(seed)


def build_t2i_workflow(ckpt_name, positive_prompt, negative_prompt,
                       width, height, steps, cfg, seed, filename_prefix,
                       sampler_name="euler", scheduler="normal",
                       lora_file=None, lora_weight=0.75) -> dict:
    """Builds a ComfyUI text-to-image workflow dict.

    When lora_file is provided, a LoraLoader node is inserted between the
    checkpoint loader and the KSampler so the LoRA is applied at inference.
    """
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": ckpt_name}},
        "2": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["1", 1], "text": positive_prompt}},
        "3": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["1", 1], "text": negative_prompt}},
        "4": {"class_type": "EmptyLatentImage",
              "inputs": {"width": width, "height": height, "batch_size": 1}},
    }

    if lora_file:
        workflow["lora_loader"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["1", 1],
                "lora_name": lora_file,
                "strength_model": lora_weight,
                "strength_clip": lora_weight,
            }
        }
        model_source = ["lora_loader", 0]
    else:
        model_source = ["1", 0]

    workflow["5"] = {"class_type": "KSampler",
                     "inputs": {"model": model_source, "seed": seed, "steps": steps,
                                "cfg": cfg, "sampler_name": sampler_name, "scheduler": scheduler,
                                "denoise": 1.0,
                                "positive": ["2", 0], "negative": ["3", 0],
                                "latent_image": ["4", 0]}}
    workflow["6"] = {"class_type": "VAEDecode",
                     "inputs": {"samples": ["5", 0], "vae": ["1", 2]}}
    workflow["7"] = {"class_type": "SaveImage",
                     "inputs": {"images": ["6", 0], "filename_prefix": filename_prefix}}
    return workflow


def build_img2img_workflow(ckpt_name, positive_prompt, negative_prompt,
                           init_image_filename, denoise, width, height,
                           steps, cfg, seed, filename_prefix,
                           sampler_name="euler", scheduler="normal",
                           lora_file=None, lora_weight=0.75,
                           ipadapter_image_filename=None,
                           ipadapter_model=None,
                           clip_vision_model=None,
                           ipadapter_weight=0.8) -> dict:
    """Builds a ComfyUI image-to-image workflow dict.

    When lora_file is provided, a LoraLoader node is inserted between the
    checkpoint loader and the KSampler so the LoRA is applied at inference.

    When ipadapter_image_filename, ipadapter_model and clip_vision_model are
    all given, IP-Adapter nodes are added and the IP-Adapter model output goes
    into the KSampler. This needs the ComfyUI_IPAdapter_plus add-on.
    """
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": ckpt_name}},
        "2": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["1", 1], "text": positive_prompt}},
        "3": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["1", 1], "text": negative_prompt}},
        "4": {"class_type": "LoadImage",
              "inputs": {"image": init_image_filename}},
        "5": {"class_type": "VAEEncode",
              "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
    }

    if lora_file:
        workflow["lora_loader"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["1", 1],
                "lora_name": lora_file,
                "strength_model": lora_weight,
                "strength_clip": lora_weight,
            }
        }
        model_source = ["lora_loader", 0]
    else:
        model_source = ["1", 0]

    if ipadapter_image_filename and ipadapter_model and clip_vision_model:
        workflow["ipa_model"] = {
            "class_type": "IPAdapterModelLoader",
            "inputs": {"ipadapter_file": ipadapter_model},
        }
        workflow["ipa_clip"] = {
            "class_type": "CLIPVisionLoader",
            "inputs": {"clip_name": clip_vision_model},
        }
        workflow["ipa_image"] = {
            "class_type": "LoadImage",
            "inputs": {"image": ipadapter_image_filename},
        }
        workflow["ipa_apply"] = {
            "class_type": "IPAdapterAdvanced",
            "inputs": {
                "model": model_source,
                "ipadapter": ["ipa_model", 0],
                "image": ["ipa_image", 0],
                "clip_vision": ["ipa_clip", 0],
                "weight": ipadapter_weight,
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.0,
                "end_at": 1.0,
                "embeds_scaling": "V only",
            },
        }
        model_source = ["ipa_apply", 0]

    workflow["6"] = {"class_type": "KSampler",
                     "inputs": {"model": model_source, "seed": seed, "steps": steps,
                                "cfg": cfg, "sampler_name": sampler_name, "scheduler": scheduler,
                                "denoise": denoise,
                                "positive": ["2", 0], "negative": ["3", 0],
                                "latent_image": ["5", 0]}}
    workflow["7"] = {"class_type": "VAEDecode",
                     "inputs": {"samples": ["6", 0], "vae": ["1", 2]}}
    workflow["8"] = {"class_type": "SaveImage",
                     "inputs": {"images": ["7", 0], "filename_prefix": filename_prefix}}
    return workflow
