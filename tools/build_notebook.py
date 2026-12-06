from __future__ import annotations

import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Qwen_Fictional_Document_Studio_Kaggle_T4x2.ipynb"


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": textwrap.dedent(source).strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": textwrap.dedent(source).strip("\n").splitlines(keepends=True),
    }


cells = [
    markdown(r"""
    # Fictional Document Studio — Kaggle T4 x2

    A browser studio for **fictional prop IDs, certificates, and document samples**. Qwen-Image-2512 creates the artwork, Qwen-Image-Edit-2511 optionally refines it with your visual references, and Pillow places your exact text.

    **Every PNG is permanently marked `FICTIONAL • SAMPLE • NOT VALID`.** Do not use real IDs or request real issuers, seals, barcodes, QR codes, or machine-readable credentials. Use invented sample information and non-sensitive reference images.

    ## Before you run

    1. Set Kaggle **Internet = On** and **Accelerator = GPU T4 x2** (if available).
    2. Add Kaggle Secrets: `FORGE_INFERENCE_KEY` (random key at least 24 characters), `NGROK_AUTHTOKEN`, and optionally `KAGGLE_API_TOKEN` and `HF_TOKEN`.
    3. Run the cells in order. The first model download is about 22 GB. The notebook can upload a private Kaggle dataset cache so later sessions can reuse the weights.
    4. Open the ngrok studio URL from the final setup cell. Enter the `FORGE_INFERENCE_KEY` value in its login box.

    Each Qwen diffusion model is loaded once and its GGUF layers are split 50/50 across `cuda:0` and `cuda:1` with the ComfyUI-MultiGPU DisTorch2 loader. The Qwen text encoder and VAE are placed on `cuda:1`. ComfyUI runs in GPU-only mode and startup fails if it cannot see both cards or the multi-GPU loader. This is model sharding to share VRAM; it does not make the two T4s a single 32 GB card or guarantee faster generation. Kaggle may stop a session without notice.
    """),
    code(r"""
    import os
    from pathlib import Path

    # Keep Hugging Face metadata and file downloads under temporary storage.
    HF_HOME = Path("/kaggle/temp/hf")
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "HF_HOME": str(HF_HOME),
        "HF_HUB_CACHE": str(HF_HOME / "hub"),
        "HF_XET_CACHE": str(HF_HOME / "xet"),
        "PYTHONUNBUFFERED": "1",
    })

    KAGGLE_USERNAME = "ryancbaker"
    MODEL_CACHE_SLUG = "fictional-document-studio-model-cache"
    MODEL_CACHE_FAMILY = "qwen-image-document-studio"
    MODEL_CACHE_VARIANT = "qwen-image-2512-edit-2511-q3-ks"
    MODEL_CACHE_ROOT = Path("/kaggle/temp/qwen-document-studio-models")
    AUTO_UPLOAD_MODEL_CACHE = True
    MODEL_GPU_SPLIT = "cuda:0,50%;cuda:1,50%"
    MODEL_COMPUTE_DEVICE = "cuda:0"
    CLIP_DEVICE = "cuda:1"
    VAE_DEVICE = "cuda:1"

    COMFY_DIR = Path("/kaggle/working/ComfyUI")
    COMFY_PORT = 8188
    STUDIO_PORT = 8765
    STUDIO_REPO_URL = "https://github.com/abdulrasaq26/fictional-document-studio-kaggle.git"
    STUDIO_REPO_DIR = Path("/kaggle/working/fictional-document-studio-kaggle")
    OUTPUT_DIR = Path("/kaggle/working/generated_docs")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("HF_HOME:", HF_HOME)
    print("Kaggle cache:", f"{KAGGLE_USERNAME}/{MODEL_CACHE_SLUG}")
    print("Generated PNGs:", OUTPUT_DIR)
    """),
    markdown(r"""
    ## 1. Install helper code and check the GPU

    The pinned DevZoneX Kaggle helper handles optional private cache restore/upload. ComfyUI and the studio are separate; Strata and Ollama are not used.
    """),
    code(r"""
    import importlib
    import subprocess
    import sys
    import torch

    HELPER_REPO = "https://github.com/iAmAjayTeli/devzonex-strata-kaggle.git"
    HELPER_COMMIT = "ca775962d90a7bc2a4b2db6eecb052e0e399c94c"
    HELPER_DIR = Path("/kaggle/working/devzonex-strata-kaggle")
    if not (HELPER_DIR / ".git").is_dir():
        HELPER_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(HELPER_DIR), "init"], check=True)
        subprocess.run(["git", "-C", str(HELPER_DIR), "remote", "add", "origin", HELPER_REPO], check=True)
    subprocess.run(["git", "-C", str(HELPER_DIR), "fetch", "--depth=1", "origin", HELPER_COMMIT], check=True, timeout=600)
    subprocess.run(["git", "-C", str(HELPER_DIR), "checkout", "--detach", "FETCH_HEAD"], check=True)
    sys.path.insert(0, str(HELPER_DIR))
    from scripts import strata_kaggle as sk
    sk = importlib.reload(sk)
    sk.log = lambda message: print("[Document Studio] " + str(message), flush=True)

    subprocess.run([
        sys.executable, "-m", "pip", "install", "--quiet",
        "fastapi", "uvicorn", "python-multipart", "Pillow<13", "requests",
        "huggingface_hub[hf_xet]>=0.34,<2.0", "pyngrok",
    ], check=True, timeout=1800)

    if not torch.cuda.is_available():
        print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda, "| visible CUDA devices:", torch.cuda.device_count(), flush=True)
        raise RuntimeError(
            "This Kaggle session has no usable CUDA GPU. In Notebook Settings, select GPU T4 x2 "
            "(or an available GPU accelerator), restart the session, then rerun the notebook cells from the top."
        )
    GPU_NAMES = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(GPU_NAMES) < 2:
        raise RuntimeError(f"Two CUDA GPUs are required for the 50/50 Qwen model split; found {len(GPU_NAMES)}: {GPU_NAMES}")
    print("GPUs:", GPU_NAMES)
    print("The same Qwen model will be split across logical cuda:0 and cuda:1:", MODEL_GPU_SPLIT)
    print("Logical cuda:0 and cuda:1 map to:", GPU_NAMES[:2])
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout)

    if not (STUDIO_REPO_DIR / "studio.py").is_file():
        subprocess.run(["git", "clone", "--depth=1", STUDIO_REPO_URL, str(STUDIO_REPO_DIR)], check=True, timeout=900)
    else:
        subprocess.run(["git", "-C", str(STUDIO_REPO_DIR), "pull", "--ff-only", "origin", "main"], check=True, timeout=600)
    print("Studio source:", STUDIO_REPO_DIR)
    """),
    markdown(r"""
    ## 2. Restore or download the image model cache

    Model weights stay out of the GitHub repository. If you attach the printed private Kaggle dataset in a later session, this cell restores the files; otherwise it downloads them under `/kaggle/temp` and submits a private cache upload when `KAGGLE_API_TOKEN` is available.
    """),
    code(r"""
    import os
    import shutil
    from huggingface_hub import HfApi, hf_hub_download

    MODEL_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    for folder in ("unet", "text_encoders", "vae"):
        (MODEL_CACHE_ROOT / folder).mkdir(parents=True, exist_ok=True)

    try:
        MODEL_CACHE_RESTORED = sk.restore_model_cache(
            KAGGLE_USERNAME, MODEL_CACHE_SLUG, MODEL_CACHE_ROOT,
            family=MODEL_CACHE_FAMILY, variant=MODEL_CACHE_VARIANT,
            restore_mode="symlink",
        )
    except Exception as exc:
        MODEL_CACHE_RESTORED = False
        print("Cache restore skipped:", type(exc).__name__, str(exc)[:400])
    print("Private model cache restored:", MODEL_CACHE_RESTORED)

    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN").strip()
    except Exception:
        HF_TOKEN = None

    assets = [
        ("byteshape/Qwen-Image-2512-GGUF", "Qwen-Image-2512-Q3_K_S-3.04bpw.gguf", "unet", 6_000_000_000),
        ("unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q3_K_S.gguf", "unet", 7_000_000_000),
        ("bartowski/Qwen_Qwen2.5-VL-7B-Instruct-GGUF", "Qwen_Qwen2.5-VL-7B-Instruct-Q4_K_L.gguf", "text_encoders", 4_000_000_000),
        ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae", 150_000_000),
    ]

    def install_asset(repo, filename, folder, minimum_bytes):
        target_name = Path(filename).name
        if folder == "text_encoders":
            target_name = "Qwen2.5-VL-7B-Instruct-Q4_K_L.gguf"
        target = MODEL_CACHE_ROOT / folder / target_name
        if target.is_file() and target.stat().st_size >= minimum_bytes:
            print("Using cached file:", target.name, f"({target.stat().st_size / 1024**3:.2f} GiB)")
            return target
        print("Downloading", repo, filename, flush=True)
        revision = HfApi(token=HF_TOKEN or None).model_info(repo).sha
        cached = Path(hf_hub_download(
            repo_id=repo, filename=filename, revision=revision,
            cache_dir=str(HF_HOME), token=HF_TOKEN or None,
        )).resolve(strict=True)
        if cached.stat().st_size < minimum_bytes:
            raise RuntimeError(f"Downloaded file is incomplete: {filename} ({cached.stat().st_size} bytes)")
        target.unlink(missing_ok=True)
        try:
            os.link(cached, target)
            print("Linked verified Hugging Face cache file:", target.name)
        except OSError:
            print("Hard link unavailable; copying. This can take a few minutes.", flush=True)
            shutil.copy2(cached, target)
        return target

    MODEL_FILES = [install_asset(*asset) for asset in assets]
    MODEL_TOTAL_GIB = sum(path.stat().st_size for path in MODEL_FILES) / 1024**3
    print(f"All model assets ready: {MODEL_TOTAL_GIB:.2f} GiB")
    print("Each Qwen diffusion model will be sharded across both T4s; weights are not pushed to this public GitHub repository.")

    MODEL_CACHE_SAVED = False
    if AUTO_UPLOAD_MODEL_CACHE and not MODEL_CACHE_RESTORED:
        try:
            cache_env = sk.kaggle_env(KAGGLE_USERNAME, secret_name="KAGGLE_API_TOKEN")
            sk.install_kaggle_cli(cache_env)
            MODEL_CACHE_SAVED = sk.upload_model_cache(
                data_dir=MODEL_CACHE_ROOT, username=KAGGLE_USERNAME,
                slug=MODEL_CACHE_SLUG, family=MODEL_CACHE_FAMILY,
                variant=MODEL_CACHE_VARIANT, env=cache_env,
                license_confirmed=True, force=False,
            )
            print("Private cache upload submitted:", f"{KAGGLE_USERNAME}/{MODEL_CACHE_SLUG}")
            print("Wait for Kaggle processing, then attach it once with Add Input on later sessions.")
        except Exception as exc:
            print("Private cache upload skipped or failed:", type(exc).__name__, str(exc)[:700])
            print("The files are still available in this runtime.")
    elif MODEL_CACHE_RESTORED:
        print("No upload needed; using the attached cache.")
    """),
    markdown(r"""
    ## 3. Install ComfyUI and its GGUF / dual-GPU nodes

    The image generation and edit weights are both stored in the cache dataset. This cell installs pinned GGUF and MultiGPU nodes, links the models, and preserves Kaggle's preinstalled PyTorch/CUDA packages.
    """),
    code(r"""
    import subprocess
    import sys

    COMFYUI_URL = f"http://127.0.0.1:{COMFY_PORT}"
    if not (COMFY_DIR / "main.py").is_file():
        subprocess.run(["git", "clone", "--depth=1", "https://github.com/Comfy-Org/ComfyUI.git", str(COMFY_DIR)], check=True, timeout=1200)

    requirements = (COMFY_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
    no_torch = Path("/kaggle/temp/comfyui-requirements-no-torch.txt")
    no_torch.write_text("\n".join(
        line for line in requirements
        if line.strip().lower().split("=")[0].split("<")[0].split(">")[0] not in {"torch", "torchvision", "torchaudio"}
    ) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(no_torch)], check=True, timeout=2400)

    NODE_DIR = COMFY_DIR / "custom_nodes" / "ComfyUI-GGUF"
    if not (NODE_DIR / "__init__.py").is_file():
        subprocess.run(["git", "clone", "--depth=1", "https://github.com/city96/ComfyUI-GGUF.git", str(NODE_DIR)], check=True, timeout=900)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(NODE_DIR / "requirements.txt")], check=True, timeout=900)

    MULTIGPU_REPO = "https://github.com/CrashSensei/ComfyUI-MultiGPUs.git"
    MULTIGPU_COMMIT = "f0ff9ad4852180dbc00677dbfc1c4fcf37aa5d4f"
    MULTIGPU_DIR = COMFY_DIR / "custom_nodes" / "ComfyUI-MultiGPU"
    MULTIGPU_DIR.mkdir(parents=True, exist_ok=True)
    if not (MULTIGPU_DIR / ".git").is_dir():
        subprocess.run(["git", "-C", str(MULTIGPU_DIR), "init"], check=True)
        subprocess.run(["git", "-C", str(MULTIGPU_DIR), "remote", "add", "origin", MULTIGPU_REPO], check=True)
    else:
        subprocess.run(["git", "-C", str(MULTIGPU_DIR), "remote", "set-url", "origin", MULTIGPU_REPO], check=True)
    subprocess.run(["git", "-C", str(MULTIGPU_DIR), "fetch", "--depth=1", "origin", MULTIGPU_COMMIT], check=True, timeout=900)
    subprocess.run(["git", "-C", str(MULTIGPU_DIR), "checkout", "--force", "--detach", "FETCH_HEAD"], check=True)
    if (MULTIGPU_DIR / "requirements.txt").is_file():
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(MULTIGPU_DIR / "requirements.txt")], check=True, timeout=900)

    # This pinned DisTorch2 node imports lowvram_available from ComfyUI's old
    # module surface. New ComfyUI releases removed that export. GPU-only mode
    # never enters the node's low-VRAM branch, so default the missing flag to False.
    DISTORCH_FILE = MULTIGPU_DIR / "distorch_2.py"
    DISTORCH_SOURCE = DISTORCH_FILE.read_text(encoding="utf-8")
    LEGACY_LOWVRAM_IMPORT = "from comfy.model_management import VRAMState, vram_state, lowvram_available, MIN_WEIGHT_MEMORY_RATIO"
    COMPAT_LOWVRAM_IMPORT = (
        "from comfy.model_management import VRAMState, vram_state, MIN_WEIGHT_MEMORY_RATIO\n"
        "            lowvram_available = getattr(mm, 'lowvram_available', False)"
    )
    if LEGACY_LOWVRAM_IMPORT in DISTORCH_SOURCE:
        DISTORCH_SOURCE = DISTORCH_SOURCE.replace(LEGACY_LOWVRAM_IMPORT, COMPAT_LOWVRAM_IMPORT, 1)
        DISTORCH_FILE.write_text(DISTORCH_SOURCE, encoding="utf-8")
        print("Applied ComfyUI lowvram_available compatibility fallback to the DisTorch2 node.", flush=True)
    elif "lowvram_available = getattr(mm, 'lowvram_available', False)" in DISTORCH_SOURCE:
        print("DisTorch2 lowvram_available compatibility fallback is already present.", flush=True)
    else:
        raise RuntimeError("Could not recognize the pinned DisTorch2 low-VRAM import; refusing to start with an unpatched node.")

    def link_model(source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or target.exists():
            if target.is_symlink() and target.resolve() == source.resolve():
                return
            target.unlink()
        target.symlink_to(source)

    GEN_MODEL = "Qwen-Image-2512-Q3_K_S-3.04bpw.gguf"
    EDIT_MODEL = "qwen-image-edit-2511-Q3_K_S.gguf"
    CLIP_MODEL = "Qwen2.5-VL-7B-Instruct-Q4_K_L.gguf"
    VAE_MODEL = "qwen_image_vae.safetensors"
    link_model(MODEL_CACHE_ROOT / "unet" / GEN_MODEL, COMFY_DIR / "models" / "unet" / GEN_MODEL)
    link_model(MODEL_CACHE_ROOT / "unet" / EDIT_MODEL, COMFY_DIR / "models" / "unet" / EDIT_MODEL)
    link_model(MODEL_CACHE_ROOT / "text_encoders" / CLIP_MODEL, COMFY_DIR / "models" / "text_encoders" / CLIP_MODEL)
    link_model(MODEL_CACHE_ROOT / "vae" / VAE_MODEL, COMFY_DIR / "models" / "vae" / VAE_MODEL)
    print("ComfyUI model links ready:", GEN_MODEL, EDIT_MODEL, CLIP_MODEL, VAE_MODEL)
    """),
    markdown(r"""
    ## 4. Start GPU-only ComfyUI with one Qwen model split across both T4s

    One ComfyUI process sees both CUDA devices. DisTorch2 assigns half of each Qwen GGUF diffusion model's layers to each card; CLIP and VAE use `cuda:1`. This is GPU model sharding, not tensor-parallel speedup. The cell checks both visible GPUs and required nodes before continuing.
    """),
    code(r"""
    import os
    import requests
    import subprocess
    import sys
    import time

    COMFY_LOG = Path("/kaggle/temp/fictional-studio-comfy.log")
    old_comfy = globals().get("comfy_process")
    if old_comfy and old_comfy.poll() is None:
        old_comfy.terminate()
        try:
            old_comfy.wait(timeout=15)
        except Exception:
            old_comfy.kill()

    comfy_env = os.environ.copy()
    comfy_env["CUDA_VISIBLE_DEVICES"] = "0,1"
    comfy_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    comfy_handle = COMFY_LOG.open("w", encoding="utf-8")
    comfy_process = subprocess.Popen(
        [sys.executable, str(COMFY_DIR / "main.py"), "--listen", "127.0.0.1",
         "--port", str(COMFY_PORT), "--gpu-only", "--disable-metadata"],
        cwd=str(COMFY_DIR), env=comfy_env, stdout=comfy_handle,
        stderr=subprocess.STDOUT, start_new_session=True,
    )
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline and comfy_process.poll() is None:
        try:
            if requests.get(COMFYUI_URL + "/system_stats", timeout=5).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(5)
    else:
        tail = COMFY_LOG.read_text(encoding="utf-8", errors="replace")[-4000:] if COMFY_LOG.exists() else "(no log)"
        raise RuntimeError("ComfyUI did not start. Recent log:\n" + tail)

    system_stats = requests.get(COMFYUI_URL + "/system_stats", timeout=30).json()
    comfy_cuda_devices = [device for device in system_stats.get("devices", []) if str(device.get("type", "")).lower() == "cuda"]
    if len(comfy_cuda_devices) < 2:
        raise RuntimeError(f"ComfyUI sees fewer than two CUDA GPUs ({len(comfy_cuda_devices)}). Check CUDA_VISIBLE_DEVICES and the Kaggle T4 x2 accelerator.")

    object_info = requests.get(COMFYUI_URL + "/object_info", timeout=30).json()
    required_nodes = {
        "UnetLoaderGGUFDisTorch2MultiGPU", "CLIPLoaderGGUFMultiGPU", "VAELoaderMultiGPU",
        "TextEncodeQwenImageEditPlus", "ModelSamplingAuraFlow",
    }
    missing_nodes = sorted(required_nodes - object_info.keys())
    if missing_nodes:
        tail = COMFY_LOG.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError("ComfyUI is up but is missing required nodes: " + repr(missing_nodes) + "\n" + tail)
    split_loader_inputs = object_info["UnetLoaderGGUFDisTorch2MultiGPU"].get("input", {})
    split_loader_fields = set(split_loader_inputs.get("required", {})) | set(split_loader_inputs.get("optional", {}))
    needed_split_fields = {"compute_device", "expert_mode_allocations"}
    if not needed_split_fields <= split_loader_fields:
        raise RuntimeError("The installed GGUF multi-GPU loader does not expose the split controls required by this notebook: " + repr(sorted(needed_split_fields - split_loader_fields)))
    print("ComfyUI ready; CUDA devices:", [(device.get("index"), device.get("name")) for device in comfy_cuda_devices])
    print("Qwen diffusion layers:", MODEL_GPU_SPLIT, "| compute:", MODEL_COMPUTE_DEVICE)
    print("Qwen text encoder:", CLIP_DEVICE, "| VAE:", VAE_DEVICE)
    print("GPU-only enabled: no configured CPU model offload. Each image job's active Qwen model is split across both T4s.")
    """),
    markdown(r"""
    ## 5. Start the studio API and ngrok tunnel

    The browser UI is public by link, but job creation and file downloads require the bearer key. The key itself is not printed. This cell prints an OpenCode config snippet containing the current ngrok URL and local key-file path.
    """),
    code(r"""
    import json
    import os
    import requests
    import shutil
    import subprocess
    import sys
    import time
    from IPython.display import FileLink, display
    from kaggle_secrets import UserSecretsClient
    from pyngrok import conf, ngrok

    secrets = UserSecretsClient()
    STUDIO_API_KEY = secrets.get_secret("FORGE_INFERENCE_KEY").strip()
    NGROK_AUTHTOKEN = secrets.get_secret("NGROK_AUTHTOKEN").strip()
    if len(STUDIO_API_KEY) < 24:
        raise RuntimeError("Add a strong FORGE_INFERENCE_KEY Kaggle Secret (at least 24 characters).")
    if not NGROK_AUTHTOKEN:
        raise RuntimeError("Add the NGROK_AUTHTOKEN Kaggle Secret.")

    STUDIO_LOG = Path("/kaggle/temp/fictional-document-studio.log")
    old_studio = globals().get("studio_process")
    if old_studio and old_studio.poll() is None:
        old_studio.terminate()
        try:
            old_studio.wait(timeout=15)
        except Exception:
            old_studio.kill()
    studio_env = os.environ.copy()
    studio_env.update({
        "STUDIO_API_KEY": STUDIO_API_KEY,
        "COMFYUI_URL": COMFYUI_URL,
        "QWEN_IMAGE_MODEL": GEN_MODEL,
        "QWEN_EDIT_MODEL": EDIT_MODEL,
        "QWEN_IMAGE_CLIP": CLIP_MODEL,
        "QWEN_IMAGE_VAE": VAE_MODEL,
        "QWEN_MODEL_GPU_SPLIT": MODEL_GPU_SPLIT,
        "QWEN_MODEL_COMPUTE_DEVICE": MODEL_COMPUTE_DEVICE,
        "QWEN_CLIP_DEVICE": CLIP_DEVICE,
        "QWEN_VAE_DEVICE": VAE_DEVICE,
        "COMFY_GPU_ONLY": "true",
        "STUDIO_OUTPUT_DIR": str(OUTPUT_DIR),
        "STUDIO_UPLOAD_DIR": "/kaggle/temp/fictional-document-studio-uploads",
    })
    studio_handle = STUDIO_LOG.open("w", encoding="utf-8")
    studio_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "studio:app", "--app-dir", str(STUDIO_REPO_DIR),
         "--host", "127.0.0.1", "--port", str(STUDIO_PORT), "--no-access-log", "--log-level", "warning"],
        env=studio_env, stdout=studio_handle, stderr=subprocess.STDOUT, start_new_session=True,
    )
    local_url = f"http://127.0.0.1:{STUDIO_PORT}"
    deadline = time.monotonic() + 120
    for _ in range(120):
        if studio_process.poll() is not None:
            break
        try:
            if requests.get(local_url + "/healthz", timeout=3).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("Studio server did not start. Recent log:\n" + STUDIO_LOG.read_text(encoding="utf-8", errors="replace")[-3000:])
    if studio_process.poll() is not None:
        raise RuntimeError("Studio process stopped. Recent log:\n" + STUDIO_LOG.read_text(encoding="utf-8", errors="replace")[-3000:])

    ngrok_config = conf.get_default()
    ngrok_config.auth_token = NGROK_AUTHTOKEN  # in-memory override; don't write a duplicate config token
    ngrok.kill(pyngrok_config=ngrok_config)
    for tunnel in ngrok.get_tunnels(pyngrok_config=ngrok_config):
        try:
            ngrok.disconnect(tunnel.public_url, pyngrok_config=ngrok_config)
        except Exception:
            pass
    # Use ngrok v3 endpoint fields. `bind_tls=True` is a legacy option which
    # pyngrok translates to `schemes`; current agents reject that field.
    ngrok_tunnel = ngrok.connect(
        upstream={"url": f"http://127.0.0.1:{STUDIO_PORT}"},
        bindings=["public"],
        pyngrok_config=ngrok_config,
    )
    STUDIO_PUBLIC_URL = ngrok_tunnel.public_url
    if not STUDIO_PUBLIC_URL.startswith("https://"):
        raise RuntimeError("ngrok did not return an HTTPS public endpoint: " + STUDIO_PUBLIC_URL)

    print("Fictional Document Studio:", STUDIO_PUBLIC_URL)
    print("Browser sign-in: paste your FORGE_INFERENCE_KEY Secret into the page. The key is not embedded in the URL.")
    print("API health:", requests.get(STUDIO_PUBLIC_URL + "/healthz", timeout=30).json())

    OPENCODE_CONFIG = {
        "baseUrl": STUDIO_PUBLIC_URL,
        "apiKeyFile": "C:/Users/abdul/.config/opencode/FORGE_INFERENCE_KEY.TXT",
    }
    OPENCODE_CONFIG_PATH = Path("/kaggle/working/document-studio.json")
    OPENCODE_CONFIG_PATH.write_text(json.dumps(OPENCODE_CONFIG, indent=2) + "\n", encoding="utf-8")
    print("\nOpenCode config file to save on Windows: %USERPROFILE%\\.config\\opencode\\document-studio.json")
    print("The plugin also needs this repo open as the OpenCode workspace so it can load .opencode/plugins/.")
    print("Save this JSON there (it contains no API key):\n" + json.dumps(OPENCODE_CONFIG, indent=2))
    display(FileLink(str(OPENCODE_CONFIG_PATH), result_html_prefix="Download OpenCode connection settings: "))
    print("Local key file expected: %USERPROFILE%\\.config\\opencode\\FORGE_INFERENCE_KEY.TXT")
    print("Paste the same value used for the Kaggle Secret into that local file; never commit it.")
    """),
    markdown(r"""
    ## 6. Live job monitor

    Run this final cell while using the browser studio. It streams queued jobs, stage changes, ComfyUI node errors, and completions without printing prompts, exact fields, reference images, or keys. Press Stop/Interrupt when you are done. Kaggle can still end the session independently.
    """),
    code(r"""
    import json
    import time
    import requests

    print("Studio:", requests.get(f"http://127.0.0.1:{STUDIO_PORT}/healthz", timeout=10).json())
    COMFY_STATS = requests.get(COMFYUI_URL + "/system_stats", timeout=10).json()
    COMFY_GPUS = [device for device in COMFY_STATS.get("devices", []) if str(device.get("type", "")).lower() == "cuda"]
    print("ComfyUI GPUs:", [(device.get("index"), device.get("name"), round((device.get("vram_total", 0) - device.get("vram_free", 0)) / 1024**3, 2), "GiB used") for device in COMFY_GPUS])
    print("Configured Qwen layer split:", MODEL_GPU_SPLIT, "(one active diffusion model uses both cards)")

    STUDIO_LOG = Path("/kaggle/temp/fictional-document-studio.log")
    VISIBLE_EVENTS = {"job_queued", "job_stage", "comfy_workflow_rejected", "comfy_execution_error", "comfy_image_ready", "job_failed", "job_complete"}
    def show_studio_event(line):
        try:
            item = json.loads(line)
        except Exception:
            return
        if item.get("event") not in VISIBLE_EVENTS:
            return
        print(json.dumps({
            "time": item.get("time"), "event": item.get("event"), "job_id": item.get("job_id"),
            "stage": item.get("stage"), "status": item.get("status"), "progress": item.get("progress"),
            "node": item.get("node_type"), "exception": item.get("exception_type"),
            "error": item.get("error_message") or item.get("exception_message") or item.get("detail"),
        }, ensure_ascii=False), flush=True)

    if STUDIO_LOG.is_file():
        for line in STUDIO_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-300:]:
            show_studio_event(line)
        monitor_offset = STUDIO_LOG.stat().st_size
    else:
        monitor_offset = 0

    monitor_seconds = 6 * 60 * 60
    monitor_deadline = time.monotonic() + monitor_seconds
    next_heartbeat = time.monotonic() + 60
    print("Live job monitor ready. Submit from the studio browser; job stages and failures will appear here. Press Stop/Interrupt to end monitoring.", flush=True)
    try:
        while time.monotonic() < monitor_deadline:
            if STUDIO_LOG.is_file():
                current_size = STUDIO_LOG.stat().st_size
                if current_size < monitor_offset:
                    monitor_offset = 0
                with STUDIO_LOG.open("r", encoding="utf-8", errors="replace") as log_file:
                    log_file.seek(monitor_offset)
                    new_text = log_file.read()
                    monitor_offset = log_file.tell()
                for line in new_text.splitlines():
                    show_studio_event(line)
            if time.monotonic() >= next_heartbeat:
                try:
                    health = requests.get(f"http://127.0.0.1:{STUDIO_PORT}/healthz", timeout=5).json()
                    print("Monitor heartbeat:", time.strftime("%H:%M:%S"), "studio=up", "ComfyUI=" + str(health.get("comfyui")), "CUDA GPUs=" + str(health.get("cuda_device_count")), flush=True)
                except Exception as monitor_error:
                    print("Monitor heartbeat:", time.strftime("%H:%M:%S"), "health check failed:", type(monitor_error).__name__, flush=True)
                next_heartbeat = time.monotonic() + 60
            time.sleep(2)
    except KeyboardInterrupt:
        print("Live job monitor stopped by user.", flush=True)
    """),
    markdown(r"""
    ## What runs where

    - **Qwen-Image-2512** produces the blank graphic artwork.
    - **Qwen-Image-Edit-2511** can refine the artwork using the optional layout and portrait references.
    - **Pillow** lays out the exact fictional text and adds the permanent watermark after image generation.
    - Each active Qwen diffusion model is sharded across both visible CUDA devices. The text encoder and VAE are assigned to `cuda:1`.
    - The **OpenCode plugin** queues jobs and downloads completed PNGs into this repository's `generated_docs/` folder.

    The two cards still have separate VRAM pools. Layer sharding helps distribute one model's weights, but it is not true tensor parallelism, so it may not make a generation faster. GPU-only mode can fail with an out-of-memory error if the selected resolution or model build exceeds the available VRAM.

    If the tunnel URL changes after restarting the Kaggle session, replace `baseUrl` in `%USERPROFILE%\.config\opencode\document-studio.json` with the newly printed URL. Kaggle may stop the runtime; ngrok does not extend Kaggle's session lifetime.
    """),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {"accelerator": "GPU", "dataSources": [], "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {OUTPUT} with {len(cells)} cells")
