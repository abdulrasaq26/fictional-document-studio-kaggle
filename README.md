# Fictional Document Studio for Kaggle

A small, browser-based design studio for fictional props, sample certificates, and fictional document mockups. It uses **Qwen-Image-2512** to create the artwork, optionally refines that artwork with **Qwen-Image-Edit-2511**, then uses **Pillow** to place exact text fields and a permanent visible watermark.

> **Props only:** every exported PNG is permanently marked **FICTIONAL • SAMPLE • NOT VALID**. The app is not for creating or altering real credentials. Do not upload real IDs or request real issuers, seals, barcodes, QR codes, machine-readable zones, or other features meant to make a document pass as genuine.

## What is included

- `Qwen_Fictional_Document_Studio_Kaggle_T4x2.ipynb` — Kaggle setup, private model cache restore/upload, ComfyUI startup, ngrok link, and OpenCode connection settings.
- `studio.py` — authenticated job API and responsive browser UI.
- `.opencode/plugins/fictional-document-studio.ts` — two OpenCode tools: queue a design, then check/download the result into `generated_docs/`.
- `tools/build_notebook.py` — rebuilds the committed notebook if you edit the cell source.

The interface offers fictional ID-card, certificate, and document-sample layouts. A layout reference is sent only as loose inspiration for colors and composition; a portrait reference is optional. The image model is instructed to leave lettering blank. Exact field text is laid out afterward by Pillow.

## Kaggle setup

1. Open the notebook on Kaggle and enable **Internet** plus **GPU T4 x2** (if available).
2. Add Kaggle Secrets:
   - `FORGE_INFERENCE_KEY` — a long random key used to protect the job API and the studio UI login.
   - `NGROK_AUTHTOKEN` — your ngrok account token.
   - `KAGGLE_API_TOKEN` — optional; allows the notebook to upload a private model-cache dataset after downloading the files.
   - `HF_TOKEN` — optional; Hugging Face token for higher download limits. Model repositories are public.
3. Run the notebook cells in order. The first model download is about 22 GB; a successful private cache can avoid downloading those weights on later sessions.
4. Start the final live-monitor cell, then open the printed ngrok studio URL. Paste the value you used for `FORGE_INFERENCE_KEY` into the browser login. The monitor prints job stages and node-level ComfyUI errors without logging prompts, fields, or image contents. Interrupt the monitor cell when finished; Kaggle may end a session independently.

One ComfyUI process sees both T4s. The notebook installs a pinned ComfyUI-MultiGPU DisTorch2 GGUF loader and assigns each active Qwen diffusion model's layers 50/50 to `cuda:0` and `cuda:1`; the text encoder and VAE are assigned to `cuda:1`. ComfyUI starts in GPU-only mode and the notebook stops if both GPUs or the required multi-GPU nodes are missing. Generation and refinement still run sequentially, and each stage uses one model sharded across both cards.

This is layer sharding for memory placement, not true tensor-parallel execution: the cards do not become one 32 GB device, and splitting weights does not guarantee faster generation. GPU-only mode may hit out-of-memory limits at higher resolutions. The multi-GPU node fork's published workflows were tested on other GPU configurations; this notebook has not been validated in a live Kaggle T4 x2 session.

## OpenCode setup

The local tools are discovered when OpenCode opens this repository as the workspace. The notebook prints a small JSON object. Save it to:

`%USERPROFILE%\.config\opencode\document-studio.json`

The JSON contains the current ngrok URL and the path of a local key file; it does not contain the key itself. Create that local key file at:

`%USERPROFILE%\.config\opencode\FORGE_INFERENCE_KEY.TXT`

Put the same key value used for the Kaggle `FORGE_INFERENCE_KEY` Secret in that file. Do not commit either file.

Open this repository folder in OpenCode. Ask it to create a fictional prop design, for example:

> Create a fictional sci-fi archive access card. Use `references/layout.png` for loose color and layout inspiration and `references/portrait.png` as the fictional portrait. Use the exact name “Alex Example”, title “Visiting Creator”, and sample reference “SAMPLE-0042”.

OpenCode calls `create_fictional_document`, polls with `check_fictional_document`, then saves the marked PNG under `generated_docs/`. Reference paths must point inside the OpenCode workspace. The workspace plugin reads the local key file without printing it.

Each Kaggle session creates a new ngrok URL. Refresh `document-studio.json` after restarting the notebook. Kaggle may stop an idle or long-running session at any time; ngrok cannot keep Kaggle alive.

## Model assets

The notebook downloads these GGUF/ComfyUI files and can store them in a private Kaggle dataset cache:

- Qwen-Image-2512 Q3_K_S diffusion model
- Qwen-Image-Edit-2511 Q3_K_S diffusion model
- Qwen2.5-VL 7B Q4_K_L text encoder
- Qwen Image VAE

The weights are not included in this GitHub repository. Each model's own license and terms apply. The project code is MIT licensed.

Upstream references: [Qwen-Image-2512 GGUF](https://huggingface.co/byteshape/Qwen-Image-2512-GGUF), [Qwen-Image-Edit-2511 GGUF](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF), [ComfyUI](https://github.com/Comfy-Org/ComfyUI), [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), and the [OpenCode local plugin guide](https://opencode.ai/docs/plugins/).

## Local service

For an existing ComfyUI with the listed models and GGUF nodes installed:

```powershell
python -m pip install -r requirements.txt
$env:STUDIO_API_KEY = "use-a-long-random-secret-here"
$env:COMFYUI_URL = "http://127.0.0.1:8188"
python -m uvicorn studio:app --host 127.0.0.1 --port 8765
```

The web page is at `http://127.0.0.1:8765`. For local use, enter the `STUDIO_API_KEY` in the page.

## Notes

- The notebook is a prepared Kaggle workflow, not a claim that this exact image pipeline has been runtime-validated on every Kaggle T4 session. Kaggle availability, image-node compatibility, model download speed, and VRAM behavior can vary.
- Multi-GPU loader source: [CrashSensei/ComfyUI-MultiGPUs](https://github.com/CrashSensei/ComfyUI-MultiGPUs), pinned in the notebook to commit `f0ff9ad4852180dbc00677dbfc1c4fcf37aa5d4f`. Its upstream [DisTorch2 GGUF loader](https://github.com/pollockjj/ComfyUI-MultiGPU/blob/main/web/docs/UnetLoaderGGUFDisTorch2MultiGPU.md) supports explicit device/ratio layer allocations. The upstream project is archived, so compatibility can change with future ComfyUI releases.
- The cache-upload step is optional and private. If Kaggle reports a dataset permission or processing error, the current session can still use its downloaded model files; attach the cache only after Kaggle shows it as processed.
- Treat uploaded reference images as data sent to your Kaggle runtime through the ngrok tunnel. Use fictional/non-sensitive samples.
