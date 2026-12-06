"""Fictional document design studio for Kaggle + ComfyUI.

Every exported PNG receives a permanent, visible fictional-sample watermark.
The application is intended for story props, mockups, and design studies.
"""

from __future__ import annotations

import hmac
import io
import json
import os
import random
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image, ImageDraw, ImageFont, ImageOps


APP_TITLE = "Fictional Document Studio"
API_KEY = os.environ.get("STUDIO_API_KEY", "").strip()
COMFY = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
GEN_MODEL = os.environ.get("QWEN_IMAGE_MODEL", "Qwen-Image-2512-Q3_K_S-3.04bpw.gguf")
EDIT_MODEL = os.environ.get("QWEN_EDIT_MODEL", "qwen-image-edit-2511-Q3_K_S.gguf")
CLIP_MODEL = os.environ.get("QWEN_IMAGE_CLIP", "Qwen2.5-VL-7B-Instruct-Q4_K_L.gguf")
VAE_MODEL = os.environ.get("QWEN_IMAGE_VAE", "qwen_image_vae.safetensors")
MODEL_GPU_SPLIT = os.environ.get("QWEN_MODEL_GPU_SPLIT", "cuda:0,50%;cuda:1,50%")
MODEL_COMPUTE_DEVICE = os.environ.get("QWEN_MODEL_COMPUTE_DEVICE", "cuda:0")
CLIP_DEVICE = os.environ.get("QWEN_CLIP_DEVICE", "cuda:1")
VAE_DEVICE = os.environ.get("QWEN_VAE_DEVICE", "cuda:1")
OUT_DIR = Path(os.environ.get("STUDIO_OUTPUT_DIR", "./generated_docs")).resolve()
UPLOAD_DIR = Path(os.environ.get("STUDIO_UPLOAD_DIR", "./.uploads")).resolve()
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_PROMPT_CHARS = 5000
MAX_FIELD_CHARS = 140

OUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title=APP_TITLE, docs_url=None, redoc_url=None, openapi_url=None)
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="document-studio")

SAFE_FIELDS = {
    "name": "Name",
    "title": "Title",
    "organization": "Fictional issuer",
    "issued": "Issued",
    "valid_until": "Valid until",
    "reference_code": "Sample reference",
    "description": "Description",
}


def _auth(authorization: str | None = Header(default=None)) -> None:
    if not API_KEY or len(API_KEY) < 24:
        raise HTTPException(503, "The studio API key is not configured on the Kaggle side.")
    supplied = authorization or ""
    expected = "Bearer " + API_KEY
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(401, "Missing or incorrect studio API key.", headers={"WWW-Authenticate": "Bearer"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(event: str, job_id: str, **details: Any) -> None:
    # Never log prompts, field values, uploaded file names, API keys, or images.
    print(json.dumps({"time": _now(), "event": event, "job_id": job_id, **details}, separators=(",", ":")), flush=True)


def _set_job(job_id: str, **changes: Any) -> None:
    stage_event = None
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            previous_stage = job.get("stage")
            job.update(changes)
            next_stage = job.get("stage")
            if next_stage and next_stage != previous_stage:
                stage_event = {
                    "stage": str(next_stage)[:120],
                    "status": str(job.get("status", "running"))[:32],
                    "progress": int(job.get("progress", 0) or 0),
                }
    if stage_event:
        _log("job_stage", job_id, **stage_event)


def _safe_image_upload(upload: UploadFile | None, job_id: str, slot: str) -> Path | None:
    if upload is None:
        return None
    raw = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        return None
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{slot} image exceeds the 12 MB limit.")
    try:
        with Image.open(io.BytesIO(raw)) as check:
            check.verify()
            if check.format not in {"PNG", "JPEG", "WEBP"}:
                raise HTTPException(415, f"{slot} must be PNG, JPEG, or WebP.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(415, f"{slot} is not a readable image.") from None
    suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}.get(upload.content_type or "", ".png")
    path = UPLOAD_DIR / f"{job_id}_{slot}{suffix}"
    path.write_bytes(raw)
    return path


def _clean_fields(raw: str, document_type: str) -> dict[str, str]:
    try:
        values = json.loads(raw or "{}")
    except json.JSONDecodeError:
        raise HTTPException(400, "Exact text fields must be valid JSON.") from None
    if not isinstance(values, dict):
        raise HTTPException(400, "Exact text fields must be a JSON object.")
    unknown = sorted(set(values) - SAFE_FIELDS.keys())
    if unknown:
        raise HTTPException(400, "Unsupported text field(s): " + ", ".join(unknown))
    result: dict[str, str] = {}
    for key, value in values.items():
        if not isinstance(value, (str, int, float)):
            raise HTTPException(400, f"Field {key!r} must be text or a number.")
        text = str(value).strip()
        if len(text) > MAX_FIELD_CHARS:
            raise HTTPException(400, f"Field {key!r} exceeds {MAX_FIELD_CHARS} characters.")
        result[key] = text
    today = datetime.now(timezone.utc).date().isoformat()
    defaults = {
        "fictional_id": {"name": "Alex Example", "title": "Visiting Creator", "organization": "Northstar Fictional Institute", "issued": today, "valid_until": "2027-12-31", "reference_code": "SAMPLE-0001"},
        "certificate": {"name": "Alex Example", "title": "Certificate of Fictional Achievement", "organization": "Northstar Fictional Institute", "issued": today, "reference_code": "SAMPLE-0001"},
        "document": {"name": "Alex Example", "title": "Fictional Sample Document", "organization": "Northstar Fictional Institute", "issued": today, "reference_code": "SAMPLE-0001", "description": "For creative mockup use only."},
    }[document_type]
    return {**defaults, **result}


def _dimensions(document_type: str, quality: str) -> tuple[int, int]:
    if document_type == "fictional_id":
        return (768, 512) if quality == "draft" else (1024, 640)
    return (768, 1024) if quality == "draft" else (896, 1280)


def _comfy_request(method: str, route: str, **kwargs: Any) -> requests.Response:
    try:
        kwargs.setdefault("timeout", (15, 120))
        response = requests.request(method, COMFY + route, **kwargs)
        response.raise_for_status()
        return response
    except requests.RequestException as exc:
        raise RuntimeError(f"ComfyUI request failed at {route}: {type(exc).__name__}") from None


def _upload_to_comfy(path: Path, job_id: str, slot: str) -> str:
    ext = path.suffix.lower()
    target_name = f"studio_{job_id}_{slot}{ext}"
    with path.open("rb") as fh:
        data = {"type": "input", "overwrite": "true"}
        files = {"image": (target_name, fh, "image/png" if ext == ".png" else "image/jpeg")}
        result = _comfy_request("POST", "/upload/image", data=data, files=files).json()
    name = str(result.get("name") or target_name)
    folder = str(result.get("subfolder") or "")
    return f"{folder}/{name}" if folder else name


def _split_gguf_loader(model_name: str) -> dict[str, Any]:
    """Load one GGUF diffusion model with its layers split across both T4 GPUs."""
    if "cpu" in MODEL_GPU_SPLIT.lower():
        raise RuntimeError("QWEN_MODEL_GPU_SPLIT must allocate model weights only to the two CUDA devices.")
    return {
        "class_type": "UnetLoaderGGUFDisTorch2MultiGPU",
        "inputs": {
            "unet_name": model_name,
            "compute_device": MODEL_COMPUTE_DEVICE,
            "virtual_vram_gb": 0.0,
            "donor_device": "cuda:1",
            "expert_mode_allocations": MODEL_GPU_SPLIT,
            "eject_models": True,
        },
    }


def _image_workflow(prompt: str, width: int, height: int, steps: int, seed: int, job_id: str) -> tuple[dict[str, Any], str]:
    safe_prompt = (
        "Create a polished background illustration only for a clearly fictional creative prop. "
        "This is not a real credential. Do not draw readable words, numbers, logos, official seals, "
        "government symbols, barcodes, QR codes, machine-readable zones, signatures, or document IDs. "
        "Use abstract color, texture, and decorative geometry with clean empty space for later text. "
        "The final design will be marked FICTIONAL SAMPLE NOT VALID. User art direction: " + prompt
    )
    negative = "readable text, letters, numbers, real logos, official seals, QR code, barcode, machine readable zone, watermark removal"
    graph: dict[str, Any] = {
        "1": {"class_type": "CLIPLoaderGGUFMultiGPU", "inputs": {"clip_name": CLIP_MODEL, "type": "qwen_image", "device": CLIP_DEVICE}},
        "2": _split_gguf_loader(GEN_MODEL),
        "3": {"class_type": "VAELoaderMultiGPU", "inputs": {"vae_name": VAE_MODEL, "device": VAE_DEVICE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": safe_prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": negative}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "7": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["2", 0], "shift": 3}},
        "8": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": steps, "cfg": 4.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": f"fictional_studio/{job_id}_generated"}},
    }
    return graph, "10"


def _edit_workflow(base_image: str, layout_reference: str | None, portrait_reference: str | None,
                   edit_prompt: str, steps: int, seed: int, job_id: str) -> tuple[dict[str, Any], str]:
    graph: dict[str, Any] = {
        "1": {"class_type": "LoadImage", "inputs": {"image": base_image}},
        "2": {"class_type": "CLIPLoaderGGUFMultiGPU", "inputs": {"clip_name": CLIP_MODEL, "type": "qwen_image", "device": CLIP_DEVICE}},
        "3": {"class_type": "VAELoaderMultiGPU", "inputs": {"vae_name": VAE_MODEL, "device": VAE_DEVICE}},
        "4": _split_gguf_loader(EDIT_MODEL),
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": ["3", 0]}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "seed": seed, "steps": steps, "cfg": 4.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "denoise": 0.72}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": f"fictional_studio/{job_id}_refined"}},
    }
    image1 = ["1", 0]
    for node_id, path in (("9", layout_reference), ("10", portrait_reference)):
        if path:
            graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": path}}
    positive_inputs: dict[str, Any] = {"clip": ["2", 0], "prompt": edit_prompt, "vae": ["3", 0], "image1": image1}
    negative_inputs: dict[str, Any] = {"clip": ["2", 0], "prompt": "", "vae": ["3", 0], "image1": image1}
    if layout_reference:
        positive_inputs["image2"] = ["9", 0]
        negative_inputs["image2"] = ["9", 0]
    if portrait_reference:
        positive_inputs["image3"] = ["10", 0]
        negative_inputs["image3"] = ["10", 0]
    graph["5"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": positive_inputs}
    graph["6"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": negative_inputs}
    return graph, "12"


def _comfy_error_details(history: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    status = history.get("status") or {}
    for item in status.get("messages", []) if isinstance(status, dict) else []:
        if not isinstance(item, (list, tuple)) or len(item) < 2 or not isinstance(item[1], dict):
            continue
        event, payload = str(item[0]), item[1]
        if event not in {"execution_error", "execution_interrupted"}:
            continue
        node_id = str(payload.get("node_id", "?"))[:32]
        node_type = str(payload.get("node_type", "unknown node"))[:100]
        exception_type = str(payload.get("exception_type", "ComfyUIError"))[:100]
        message = str(payload.get("exception_message", "No exception message returned."))[:500]
        detail = f"{exception_type} in {node_type} (node {node_id}): {message}"
        trace = payload.get("traceback") or []
        trace_tail = [str(line).strip()[:240] for line in trace[-2:] if str(line).strip()] if isinstance(trace, list) else []
        return detail, {
            "node_id": node_id,
            "node_type": node_type,
            "exception_type": exception_type,
            "exception_message": message,
            "traceback_tail": trace_tail,
        }
    return "ComfyUI marked the workflow as failed but returned no node-level error details.", {
        "status": str(status.get("status_str", "error"))[:40] if isinstance(status, dict) else "error"
    }


def _wait_for_comfy_image(graph: dict[str, Any], output_node: str, job_id: str, stage: str) -> bytes:
    client_id = uuid.uuid4().hex
    response = _comfy_request("POST", "/prompt", json={"prompt": graph, "client_id": client_id}).json()
    prompt_id = response.get("prompt_id")
    if not prompt_id:
        error = response.get("error") or {}
        safe_error = {}
        if isinstance(error, dict):
            safe_error = {key: str(error[key])[:300] for key in ("type", "message") if error.get(key) is not None}
        elif error:
            safe_error = {"message": str(error)[:300]}
        safe_node_errors = []
        node_errors = response.get("node_errors") or {}
        if isinstance(node_errors, dict):
            for node_id, node_error in list(node_errors.items())[:8]:
                if not isinstance(node_error, dict):
                    continue
                item = {"node_id": str(node_id)[:32]}
                if node_error.get("class_type"):
                    item["node_type"] = str(node_error["class_type"])[:100]
                errors = node_error.get("errors") or []
                if isinstance(errors, list):
                    item["errors"] = [
                        {key: str(err[key])[:250] for key in ("type", "message") if err.get(key) is not None}
                        for err in errors[:4] if isinstance(err, dict)
                    ]
                safe_node_errors.append(item)
        detail = json.dumps({"error": safe_error, "node_errors": safe_node_errors}, ensure_ascii=False)
        _log("comfy_workflow_rejected", job_id, stage=stage, detail=detail[:1500])
        raise RuntimeError("ComfyUI rejected the workflow: " + detail[:1000])
    _set_job(job_id, stage=stage + " (ComfyUI queued)", updated_at=_now())
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        history = _comfy_request("GET", "/history/" + str(prompt_id)).json().get(str(prompt_id))
        if history and history.get("status", {}).get("status_str") == "error":
            detail, fields = _comfy_error_details(history)
            _log("comfy_execution_error", job_id, stage=stage, prompt_id=str(prompt_id)[:80], **fields)
            raise RuntimeError(f"ComfyUI failed during {stage}: {detail}")
        images = (history or {}).get("outputs", {}).get(output_node, {}).get("images", [])
        if images:
            image_info = images[0]
            _log("comfy_image_ready", job_id, stage=stage, prompt_id=str(prompt_id)[:80])
            return _comfy_request("GET", "/view", params=image_info, timeout=(15, 180)).content
        _set_job(job_id, stage=stage, updated_at=_now())
        time.sleep(3)
    raise TimeoutError(f"ComfyUI timed out during {stage}.")


def _free_comfy() -> None:
    try:
        requests.post(COMFY + "/free", json={"unload_models": True, "free_memory": True}, timeout=60)
    except requests.RequestException:
        pass


def _font(size: int, serif: bool = False) -> ImageFont.ImageFont:
    choices = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf" if serif else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf" if serif else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for choice in choices:
        if Path(choice).is_file():
            return ImageFont.truetype(choice, size=size)
    return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = (text or "").split()
    lines: list[str] = []
    current = ""
    for word in words:
        test = f"{current} {word}".strip()
        if current and draw.textbbox((0, 0), test, font=font)[2] > max_width:
            lines.append(current)
            current = word
        else:
            current = test
    if current:
        lines.append(current)
    return lines or [""]


def _fit_image(source: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(source.convert("RGB"), size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def _watermark(image: Image.Image) -> Image.Image:
    image = image.convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = _font(max(24, image.width // 28))
    phrase = "FICTIONAL  •  SAMPLE  •  NOT VALID"
    for y in range(-image.height, image.height * 2, max(120, image.height // 4)):
        for x in range(-image.width, image.width * 2, max(460, image.width // 2)):
            draw.text((x, y), phrase, fill=(120, 12, 20, 80), font=font, stroke_width=1, stroke_fill=(255, 255, 255, 90))
    layer = layer.rotate(28, resample=Image.Resampling.BICUBIC)
    image.alpha_composite(layer)
    draw = ImageDraw.Draw(image)
    band_h = max(54, image.height // 13)
    draw.rectangle((0, image.height - band_h, image.width, image.height), fill=(120, 12, 20, 220))
    footer_font = _font(max(22, image.width // 30))
    footer = "FICTIONAL • SAMPLE • NOT VALID"
    bbox = draw.textbbox((0, 0), footer, font=footer_font)
    draw.text(((image.width - (bbox[2] - bbox[0])) / 2, image.height - band_h + (band_h - (bbox[3] - bbox[1])) / 2 - bbox[1]), footer, font=footer_font, fill=(255, 255, 255, 255))
    return image


def _render_exact_text(background_bytes: bytes, document_type: str, fields: dict[str, str], portrait_path: Path | None, job_id: str) -> Path:
    with Image.open(io.BytesIO(background_bytes)) as source:
        if document_type == "fictional_id":
            canvas = _fit_image(source, (1600, 1000)).convert("RGBA")
            draw = ImageDraw.Draw(canvas, "RGBA")
            panel = (56, 64, 990, 920)
            draw.rounded_rectangle(panel, radius=48, fill=(12, 22, 37, 220), outline=(255, 255, 255, 160), width=3)
            draw.text((104, 92), "FICTIONAL PROP  /  NOT AN OFFICIAL CREDENTIAL", font=_font(27), fill=(255, 230, 174, 255))
            draw.text((104, 150), fields.get("title", "Fictional ID Sample"), font=_font(54), fill=(255, 255, 255, 255))
            y = 260
            for key in ("name", "organization", "issued", "valid_until", "reference_code", "description"):
                value = fields.get(key, "")
                if not value:
                    continue
                label = SAFE_FIELDS[key].upper()
                draw.text((106, y), label, font=_font(20), fill=(177, 207, 236, 255))
                y += 30
                lines = _wrap(draw, value, _font(30), 800)
                for line in lines[:2]:
                    draw.text((106, y), line, font=_font(30), fill=(255, 255, 255, 255))
                    y += 40
                y += 19
            if portrait_path and portrait_path.is_file():
                with Image.open(portrait_path) as portrait:
                    photo = _fit_image(portrait, (410, 540)).convert("RGBA")
                mask = Image.new("L", photo.size, 0)
                ImageDraw.Draw(mask).rounded_rectangle((0, 0, photo.width - 1, photo.height - 1), radius=34, fill=255)
                photo.putalpha(mask)
                canvas.alpha_composite(photo, (1110, 170))
                ImageDraw.Draw(canvas).rounded_rectangle((1108, 168, 1522, 714), radius=38, outline=(255, 255, 255, 230), width=5)
        else:
            canvas = _fit_image(source, (1240, 1754)).convert("RGBA")
            draw = ImageDraw.Draw(canvas, "RGBA")
            draw.rounded_rectangle((74, 72, 1166, 1640), radius=38, fill=(250, 250, 246, 222), outline=(59, 79, 105, 210), width=4)
            draw.text((130, 128), "FICTIONAL CREATIVE SAMPLE", font=_font(26), fill=(125, 20, 30, 255))
            title = fields.get("title", "Fictional Sample Document")
            title_lines = _wrap(draw, title, _font(56, serif=True), 980)
            y = 260
            for line in title_lines[:3]:
                bbox = draw.textbbox((0, 0), line, font=_font(56, serif=True))
                draw.text(((1240 - (bbox[2] - bbox[0])) / 2, y), line, font=_font(56, serif=True), fill=(18, 37, 61, 255))
                y += 74
            y += 80
            if document_type == "certificate":
                draw.text((180, y), "Presented to", font=_font(30, serif=True), fill=(59, 71, 87, 255))
                y += 70
                name = fields.get("name", "Alex Example")
                for line in _wrap(draw, name, _font(48, serif=True), 900)[:2]:
                    draw.text((180, y), line, font=_font(48, serif=True), fill=(18, 37, 61, 255))
                    y += 66
                y += 20
            for key in ("organization", "issued", "valid_until", "reference_code", "description"):
                value = fields.get(key, "")
                if not value:
                    continue
                draw.text((180, y), SAFE_FIELDS[key].upper(), font=_font(19), fill=(71, 96, 124, 255))
                y += 30
                for line in _wrap(draw, value, _font(28), 870)[:3]:
                    draw.text((180, y), line, font=_font(28), fill=(22, 35, 48, 255))
                    y += 39
                y += 26
            if document_type == "certificate":
                draw.line((180, 1450, 500, 1450), fill=(55, 70, 90, 200), width=3)
                draw.text((180, 1464), "Fictional Studio", font=_font(20), fill=(55, 70, 90, 255))
        final = _watermark(canvas).convert("RGB")
    output = OUT_DIR / f"{job_id}.png"
    final.save(output, format="PNG", optimize=True, pnginfo=None)
    return output


def _run_job(job_id: str, prompt: str, document_type: str, quality: str, steps: int,
             fields: dict[str, str], layout_path: Path | None, portrait_path: Path | None, refine: bool) -> None:
    started = time.monotonic()
    seed = random.SystemRandom().randrange(1, 2**31 - 1)
    try:
        width, height = _dimensions(document_type, quality)
        _set_job(job_id, status="running", stage="Generating background with Qwen-Image-2512", progress=8, updated_at=_now())
        graph, out_node = _image_workflow(prompt, width, height, steps, seed, job_id)
        base = _wait_for_comfy_image(graph, out_node, job_id, "Qwen-Image-2512 generation")
        if len(base) < 1000:
            raise RuntimeError("Qwen-Image returned an empty image.")

        if refine:
            _set_job(job_id, status="running", stage="Refining with Qwen-Image-Edit-2511", progress=48, updated_at=_now())
            _free_comfy()
            base_path = UPLOAD_DIR / f"{job_id}_generated.png"
            base_path.write_bytes(base)
            base_name = _upload_to_comfy(base_path, job_id, "generated")
            layout_name = _upload_to_comfy(layout_path, job_id, "layout") if layout_path else None
            portrait_name = _upload_to_comfy(portrait_path, job_id, "portrait") if portrait_path else None
            edit_prompt = (
                "Refine this image into a polished fictional graphic-design prop. "
                "Use any second image only as loose inspiration for color and layout; do not copy its exact identity, text, logos, seals, barcode, QR pattern, or official symbols. "
                "Use any third image only as a fictional portrait reference. Keep all lettering areas blank and avoid official document features. "
                "It must remain clearly fictional and visibly marked as a sample. " + prompt
            )
            graph, out_node = _edit_workflow(base_name, layout_name, portrait_name, edit_prompt, steps, seed + 1, job_id)
            refined = _wait_for_comfy_image(graph, out_node, job_id, "Qwen-Image-Edit-2511 refinement")
            if len(refined) > 1000:
                base = refined

        _set_job(job_id, status="running", stage="Compositing exact text and permanent watermark", progress=90, updated_at=_now())
        output = _render_exact_text(base, document_type, fields, portrait_path, job_id)
        _set_job(job_id, status="complete", stage="Complete", progress=100, output=str(output), elapsed_seconds=round(time.monotonic() - started, 1), updated_at=_now())
        _log("job_complete", job_id, document_type=document_type, elapsed_seconds=round(time.monotonic() - started, 1), bytes=output.stat().st_size)
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {str(exc)[:1000]}"
        _set_job(job_id, status="failed", stage="Failed", error=error_message[:1200], updated_at=_now())
        _log("job_failed", job_id, error_type=type(exc).__name__, error_message=error_message[:1200])
    finally:
        for path in (layout_path, portrait_path, UPLOAD_DIR / f"{job_id}_generated.png"):
            if path:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    pass


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(STUDIO_HTML)


@app.get("/healthz")
def health() -> dict[str, Any]:
    cuda_devices: list[dict[str, Any]] = []
    try:
        response = requests.get(COMFY + "/system_stats", timeout=5)
        comfy_ready = response.ok
        devices = response.json().get("devices", []) if comfy_ready else []
        cuda_devices = [device for device in devices if str(device.get("type", "")).lower() == "cuda"]
    except (requests.RequestException, ValueError):
        comfy_ready = False
    return {
        "ok": True,
        "comfyui": comfy_ready,
        "cuda_device_count": len(cuda_devices),
        "model_gpu_split": MODEL_GPU_SPLIT,
        "model_compute_device": MODEL_COMPUTE_DEVICE,
        "clip_device": CLIP_DEVICE,
        "vae_device": VAE_DEVICE,
        "gpu_only": os.environ.get("COMFY_GPU_ONLY", "true").lower() == "true",
        "studio": APP_TITLE,
        "watermark": "FICTIONAL • SAMPLE • NOT VALID",
    }


@app.post("/api/jobs", dependencies=[Depends(_auth)])
def create_job(
    prompt: str = Form(...),
    document_type: str = Form("fictional_id"),
    quality: str = Form("standard"),
    steps: int = Form(16),
    exact_fields: str = Form("{}"),
    refine: str = Form("true"),
    layout_reference: UploadFile | None = File(default=None),
    portrait_reference: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    prompt = prompt.strip()
    if not prompt or len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(400, f"Prompt must contain 1 to {MAX_PROMPT_CHARS} characters.")
    if document_type not in {"fictional_id", "certificate", "document"}:
        raise HTTPException(400, "Choose Fictional ID, Certificate, or Document.")
    if quality not in {"draft", "standard"}:
        raise HTTPException(400, "Choose draft or standard quality.")
    steps = max(8, min(24, int(steps)))
    fields = _clean_fields(exact_fields, document_type)
    job_id = uuid.uuid4().hex[:12]
    layout_path = _safe_image_upload(layout_reference, job_id, "layout")
    portrait_path = _safe_image_upload(portrait_reference, job_id, "portrait")
    with _jobs_lock:
        _jobs[job_id] = {"job_id": job_id, "status": "queued", "stage": "Queued", "progress": 0, "created_at": _now(), "updated_at": _now()}
    _log("job_queued", job_id, document_type=document_type, refine=refine.lower() in {"1", "true", "yes", "on"})
    _worker.submit(_run_job, job_id, prompt, document_type, quality, steps, fields, layout_path, portrait_path, refine.lower() in {"1", "true", "yes", "on"})
    return {"job_id": job_id, "status": "queued", "message": "Generation queued. Exact text is rendered after image work."}


@app.get("/api/jobs/{job_id}", dependencies=[Depends(_auth)])
def job_status(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found in this Kaggle session.")
        return {key: value for key, value in job.items() if key != "output"}


@app.get("/api/jobs/{job_id}/result", dependencies=[Depends(_auth)])
def job_result(job_id: str) -> FileResponse:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found in this Kaggle session.")
        if job.get("status") != "complete":
            raise HTTPException(409, "The design is not finished yet.")
        path = Path(job["output"])
    if not path.is_file() or path.parent != OUT_DIR:
        raise HTTPException(404, "The design file is no longer available.")
    return FileResponse(path, media_type="image/png", filename=f"fictional-sample-{job_id}.png")


STUDIO_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fictional Document Studio</title>
<style>
:root{color-scheme:dark;--bg:#0b0e14;--panel:#131923;--panel2:#1a2230;--line:#2a3546;--ink:#f4f6fb;--muted:#aab5c5;--accent:#72ddc0;--warn:#ffcc88}*{box-sizing:border-box}body{margin:0;background:radial-gradient(1000px 600px at 85% -20%,#233749 0%,transparent 60%),var(--bg);color:var(--ink);font:15px/1.5 Inter,ui-sans-serif,system-ui,Segoe UI,sans-serif}.wrap{max-width:1200px;margin:auto;padding:28px 22px 64px}.top{display:flex;justify-content:space-between;align-items:center;gap:16px;border-bottom:1px solid var(--line);padding-bottom:20px}.brand{display:flex;align-items:center;gap:14px}.logo{width:44px;height:44px;border:1px solid #448b81;background:linear-gradient(145deg,#1d403f,#12252e);border-radius:14px;display:grid;place-items:center;color:var(--accent);font-size:21px}.eyebrow{color:var(--accent);font-size:11px;font-weight:700;letter-spacing:.18em;text-transform:uppercase}h1{margin:2px 0;font-size:25px;letter-spacing:-.03em}.status{color:var(--muted);font-size:13px}.hero{padding:26px 0 24px;max-width:850px}.hero h2{font-size:32px;line-height:1.15;letter-spacing:-.04em;margin:0 0 10px}.hero p{color:var(--muted);margin:0}.notice{border:1px solid #765a39;background:#241c12;color:#f4d4a1;padding:13px 16px;border-radius:12px;margin:14px 0 22px;font-size:13px}.grid{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(300px,.85fr);gap:18px}.card{background:linear-gradient(160deg,#151d28,#111720);border:1px solid var(--line);border-radius:18px;padding:20px;box-shadow:0 18px 45px #0003}.card h3{margin:0 0 5px;font-size:17px}.sub{color:var(--muted);font-size:13px;margin:0 0 17px}label{display:block;font-size:13px;font-weight:650;margin:15px 0 7px;color:#d9e1ec}input,textarea,select{width:100%;color:var(--ink);background:#0d121a;border:1px solid #334154;border-radius:10px;padding:11px 12px;font:inherit;outline:none}input:focus,textarea:focus,select:focus{border-color:var(--accent);box-shadow:0 0 0 3px #72ddc01a}textarea{min-height:105px;resize:vertical}.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}.fields{display:grid;grid-template-columns:1fr 1fr;gap:8px}.fields input{font-size:13px}.filebox{border:1px dashed #526075;border-radius:11px;padding:10px}.filebox input{padding:6px;border:0;background:transparent}.check{display:flex;align-items:center;gap:9px;color:#d9e1ec;font-size:13px;margin-top:14px}.check input{width:auto;accent-color:var(--accent)}button{border:0;border-radius:11px;background:var(--accent);color:#09211e;font-weight:750;font:inherit;padding:12px 18px;cursor:pointer}button:hover{filter:brightness(1.06)}button:disabled{opacity:.55;cursor:wait}.primary{width:100%;margin-top:18px}.small{font-size:12px;color:var(--muted)}.auth{max-width:430px;margin:44px auto}.auth input{margin:10px 0}.progress{height:8px;background:#263140;border-radius:20px;overflow:hidden;margin:14px 0}.bar{height:100%;width:0;background:linear-gradient(90deg,#39ab9e,var(--accent));transition:width .5s}.result{min-height:300px;display:grid;place-items:center;border:1px dashed #334154;background:#0d121a;border-radius:14px;padding:12px}.result img{display:block;max-width:100%;max-height:620px;border-radius:10px}.empty{text-align:center;color:var(--muted);max-width:280px}.pill{display:inline-flex;border-radius:99px;background:#252f3c;padding:4px 9px;color:#bfcddd;font-size:11px;font-weight:700}.meta{display:flex;justify-content:space-between;color:var(--muted);font-size:12px;gap:10px}.hidden{display:none!important}@media(max-width:850px){.grid{grid-template-columns:1fr}.hero h2{font-size:27px}.top{align-items:flex-start}.row,.fields{grid-template-columns:1fr}}
</style></head><body><div class="wrap">
<header class="top"><div class="brand"><div class="logo">✦</div><div><div class="eyebrow">Creative prop design</div><h1>Fictional Document Studio</h1></div></div><div class="status" id="serviceStatus">Connecting to Kaggle…</div></header>
<section class="hero"><h2>From art direction to a finished prop.</h2><p>Describe a fictional design, add optional visual references, and set the exact text. Image models create the artwork; Pillow places your fields precisely.</p></section>
<div class="notice"><b>Props only.</b> Every exported image is permanently watermarked <b>FICTIONAL • SAMPLE • NOT VALID</b>. Do not upload real IDs or ask for an imitation of a real issuer, official seal, barcode, or machine-readable credential.</div>
<section class="card auth" id="authCard"><h3>Connect to this Kaggle session</h3><p class="sub">Enter the studio key you added as the Kaggle Secret <code>FORGE_INFERENCE_KEY</code>. It stays in this browser tab.</p><label for="key">Studio key</label><input id="key" type="password" autocomplete="off" placeholder="Paste your local studio key"><button id="connect">Connect</button><p class="small" id="authError"></p></section>
<main class="grid hidden" id="studio"><section class="card"><h3>Build a fictional sample</h3><p class="sub">Qwen-Image-2512 creates the artwork. Optional Qwen-Image-Edit-2511 refines it. Exact field text is composited afterward.</p>
<form id="form"><label for="prompt">Art direction</label><textarea id="prompt" name="prompt" required placeholder="Example: an elegant sci-fi archivist access card, deep teal and warm ivory, subtle geometric patterns, premium editorial design, no lettering in the artwork"></textarea>
<div class="row"><div><label for="type">Sample format</label><select id="type" name="document_type"><option value="fictional_id">Fictional ID card</option><option value="certificate">Certificate design</option><option value="document">Document sample</option></select></div><div><label for="quality">Render size</label><select id="quality" name="quality"><option value="draft">Draft — quicker</option><option value="standard" selected>Standard — more detail</option></select></div></div>
<div class="row"><div><label for="steps">Image steps</label><select id="steps" name="steps"><option>12</option><option selected>16</option><option>20</option><option>24</option></select></div><div><label>Image refinement</label><label class="check"><input id="refine" type="checkbox" checked> Refine with Qwen-Image-Edit-2511</label></div></div>
<label>Reference images <span class="small">(optional)</span></label><div class="row"><div class="filebox"><div class="small">Layout / style sample</div><input name="layout_reference" type="file" accept="image/png,image/jpeg,image/webp"></div><div class="filebox"><div class="small">Fictional portrait</div><input name="portrait_reference" type="file" accept="image/png,image/jpeg,image/webp"></div></div><p class="small">A layout reference guides color and composition only. The final design must not reproduce its identity or official marks. A portrait is used only as a fictional character reference.</p>
<label>Exact text fields <span class="small">(rendered with Pillow)</span></label><div class="fields"><input name="field_name" placeholder="Name" value="Alex Example"><input name="field_title" placeholder="Title" value="Visiting Creator"><input name="field_organization" placeholder="Fictional issuer" value="Northstar Fictional Institute"><input name="field_issued" placeholder="Issued" value="2026-12-06"><input name="field_valid_until" placeholder="Valid until" value="2027-12-31"><input name="field_reference_code" placeholder="Sample reference" value="SAMPLE-0001"><input name="field_description" placeholder="Description" value="For creative mockup use only."></div>
<button class="primary" id="generate" type="submit">Generate fictional sample</button></form></section>
<section class="card"><div class="meta"><div><h3>Studio output</h3><div class="small" id="stage">Ready when you are</div></div><span class="pill" id="badge">READY</span></div><div class="progress"><div class="bar" id="bar"></div></div><div class="result" id="result"><div class="empty">Your finished design will appear here with the permanent fictional-sample watermark.</div></div><p class="small" id="timing"></p></section></main>
</div><script>
const el=x=>document.getElementById(x),keyStore="fictional-document-studio-key";let apiKey=sessionStorage.getItem(keyStore)||"";let active=false;
async function health(){try{const r=await fetch("/healthz");const j=await r.json();el("serviceStatus").textContent=j.comfyui&&j.cuda_device_count>=2&&j.gpu_only?`Kaggle studio online · Qwen split 50/50 across both GPUs`:"Dual-GPU ComfyUI is starting or unavailable"}catch{el("serviceStatus").textContent="Kaggle session not reachable"}}health();
async function testKey(k){const r=await fetch("/api/jobs/no-such-job",{headers:{Authorization:"Bearer "+k}});return r.status===404}
el("connect").onclick=async()=>{const k=el("key").value.trim();el("authError").textContent="Checking key…";try{if(!await testKey(k))throw Error("Key was rejected.");apiKey=k;sessionStorage.setItem(keyStore,k);el("authCard").classList.add("hidden");el("studio").classList.remove("hidden");el("authError").textContent=""}catch(e){el("authError").textContent=e.message}};
const form=el("form");form.onsubmit=async e=>{e.preventDefault();if(active)return;active=true;el("generate").disabled=true;el("result").innerHTML="<div class='empty'>Preparing your prompt and references…</div>";el("bar").style.width="4%";el("badge").textContent="QUEUED";el("stage").textContent="Submitting job";el("timing").textContent="";try{const fd=new FormData(form);const fields={};for(const [k,n] of [["name","field_name"],["title","field_title"],["organization","field_organization"],["issued","field_issued"],["valid_until","field_valid_until"],["reference_code","field_reference_code"],["description","field_description"]])fields[k]=fd.get(n)||"";fd.set("exact_fields",JSON.stringify(fields));fd.set("refine",el("refine").checked?"true":"false");for(const n of ["field_name","field_title","field_organization","field_issued","field_valid_until","field_reference_code","field_description"])fd.delete(n);const start=Date.now();const r=await fetch("/api/jobs",{method:"POST",headers:{Authorization:"Bearer "+apiKey},body:fd});const j=await r.json();if(!r.ok)throw Error(j.detail||"Could not queue job");el("badge").textContent="RUNNING";while(true){await new Promise(ok=>setTimeout(ok,4000));const sr=await fetch("/api/jobs/"+j.job_id,{headers:{Authorization:"Bearer "+apiKey}});const s=await sr.json();if(!sr.ok)throw Error(s.detail||"Could not read job status");el("stage").textContent=s.stage||s.status;el("bar").style.width=Math.max(8,s.progress||10)+"%";if(s.status==="failed")throw Error(s.error||"Generation failed");if(s.status==="complete"){const rr=await fetch("/api/jobs/"+j.job_id+"/result",{headers:{Authorization:"Bearer "+apiKey}});if(!rr.ok)throw Error("Finished image could not be downloaded");const blob=await rr.blob();const url=URL.createObjectURL(blob);el("result").innerHTML="";const img=document.createElement("img");img.src=url;img.alt="Fictional sample, permanently marked not valid";el("result").appendChild(img);const a=document.createElement("a");a.href=url;a.download="fictional-sample-"+j.job_id+".png";a.textContent="Download PNG";a.style.color="#72ddc0";a.style.marginTop="12px";el("result").appendChild(a);el("badge").textContent="COMPLETE";el("bar").style.width="100%";el("timing").textContent="Completed in "+Math.round((Date.now()-start)/1000)+" seconds · Job "+j.job_id;break}}}catch(err){el("badge").textContent="ERROR";el("stage").textContent=err.message;const box=document.createElement("div");box.className="empty";box.textContent="Generation failed: "+err.message+" · See the Kaggle live monitor for node and CUDA details.";el("result").replaceChildren(box)}finally{active=false;el("generate").disabled=false}};
</script></body></html>'''
