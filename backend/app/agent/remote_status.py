"""Small script executed on Colab to report runtime status without user input."""
import json
import subprocess
import urllib.request

result = {"gpu_name": None, "vram_total_gb": None, "vram_free_gb": None, "server_ready": False}
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True, stderr=subprocess.DEVNULL, timeout=5,
    ).splitlines()[0]
    name, total, free = [x.strip() for x in out.split(",", 2)]
    result.update(gpu_name=name, vram_total_gb=round(float(total) / 1024, 2),
                  vram_free_gb=round(float(free) / 1024, 2))
except Exception:
    pass
try:
    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as response:
        result["server_ready"] = response.status < 400
except Exception:
    pass
print("LOCALCOLAB_STATUS=" + json.dumps(result, separators=(",", ":")))
