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