import json
import os
import platform
import sqlite3
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlsplit, parse_qs

DB = Path.home() / ".locallens.sqlite"
SHARE = os.getenv("LOCALLENS_COMMUNITY_DIR")
LOCK = threading.Lock()
# Name, parameter billions, approximate FP16 KV KiB per token
MODELS = [
    ("Llama 3.2", 3.2, 112), ("Qwen 2.5", 7.6, 56),
    ("Mistral", 7.2, 128), ("Gemma 2", 2.6, 104),
    ("DeepSeek R1 Distill", 8, 128), ("Llama 3.1", 8, 128),
    ("Qwen 2.5 Coder", 1.5, 28), ("Phi 3 Mini", 3.8, 384),
    ("Qwen 2.5", 14.7, 192), ("Gemma 2", 27, 368),
    ("Qwen 2.5", 32.5, 256), ("Llama 3.3", 70.6, 320)]
BITS = {"Q4_K_M": 5, "Q5_K_M": 6, "Q8_0": 8.5, "FP16": 16}


def command(*args):
    try:
        return subprocess.check_output(args, timeout=4, stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware():
    cpu = platform.processor() or platform.machine()
    ram = 0
    if platform.system() == "Linux":
        cpu = next((s.split(':')[-1].strip() for s in Path('/proc/cpuinfo')
                    .read_text().splitlines() if s.startswith('model name')), cpu)
        ram = int(Path('/proc/meminfo').read_text().split()[1]) * 1024
        limit = Path('/sys/fs/cgroup/memory.max')
        if limit.exists() and (value := limit.read_text().strip()).isdigit():
            ram = min(ram, int(value))
    elif platform.system() == "Darwin":
        ram = int(command("sysctl", "-n", "hw.memsize") or 0)
        cpu = command("sysctl", "-n", "machdep.cpu.brand_string") or cpu
    elif platform.system() == "Windows":
        ram = int(command("powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory") or 0)
        cpu = os.getenv("PROCESSOR_IDENTIFIER", cpu)
    gpu, vram = "CPU only", 0
    for row in command("nvidia-smi", "--query-gpu=name,memory.total",
                       "--format=csv,noheader,nounits").splitlines():
        name, _, size = row.rpartition(", ")
        if size.isdigit() and int(size) > vram:
            gpu, vram = name, int(size)
    return dict(cpu=cpu, gpu=gpu, ram=round(ram/2**30, 1),
                vram=round(vram/1024, 1), system=platform.system())


def estimates(h, context):
    if context not in (2048, 4096, 8192):
        raise ValueError("Unsupported context")
    rows = []
    for name, params, kv in MODELS:
        for quant, bits in BITS.items():
            weights = params * 1e9 * bits / 8 / 2**30
            size = weights + .55 + context * kv / 2**20
            mode = ("GPU" if size <= h["vram"]*.9 else
                    "CPU" if size <= h["ram"]*.75 else "Too large")
            bandwidth = {"GPU": 250, "CPU": 24, "Too large": 0}[mode]
            rows.append(dict(name=f"{name} · {params:g}B", quant=quant,
                             memory=round(size, 2), mode=mode,
                             speed=round(bandwidth/weights, 1)))
    return rows


def ollama(path, data=None):
    req = Request("http://127.0.0.1:11434/api/"+path,
                  json.dumps(data).encode() if data else None,
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=300 if data else 3) as response:
        return json.load(response)


def installed():
    return {m["name"]: m.get("details", {}).get("quantization_level") or "Unknown"
            for m in ollama("tags")["models"]
            if not m.get("remote_host") and "cloud" not in m["name"].lower()}


def benchmark(model, context):
    models = installed()
    if model not in models or context not in (2048, 4096, 8192):
        raise ValueError("Choose an installed local model and supported context")
    result = ollama("generate", dict(model=model, stream=False,
        prompt="List the first 100 prime numbers with an explanation of each.",
        options=dict(num_ctx=context, num_predict=128, temperature=0)))
    count, duration = result["eval_count"], result["eval_duration"]
    if min(count, duration) <= 0:
        raise ValueError("No generation timing available")
    return dict(**hardware(), model=model, quant=models[model], context=context,
                tokens=count, speed=round(count*1e9/duration, 2), timestamp=int(time.time()))


def database(row=None, imported=False):
    with sqlite3.connect(DB) as db:
        db.execute("CREATE TABLE IF NOT EXISTS runs(data TEXT UNIQUE, imported INTEGER)")
        if row is not None:
            fields = ("cpu", "gpu", "model", "system", "quant")
            numbers = ("ram", "vram", "speed", "context", "tokens", "timestamp")
            if not isinstance(row, dict) or any(
                not isinstance(row.get(k), str) or len(row[k]) > 256 for k in fields
            ) or any(type(row.get(k)) not in (int, float) or not 0 <= row[k] < 1e12
                     for k in numbers):
                raise ValueError("Invalid benchmark file")
            clean = {k: row[k] for k in fields + numbers}
            db.execute("INSERT OR IGNORE INTO runs VALUES (?,?)", (json.dumps(clean), imported))
        return [dict(**json.loads(data), imported=bool(flag)) for data, flag in
                db.execute("SELECT * FROM runs ORDER BY rowid DESC LIMIT 500")]


def sync():
    if not SHARE:
        raise ValueError("No shared directory configured")
    for path in Path(SHARE).glob("locallens-*.json"):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            with path.open("rb") as f:
                database(json.loads(f.read(8193)), True)
        except (ValueError, OSError):
            continue
    return database()


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, code=200, mime="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data if isinstance(data, bytes) else json.dumps(data).encode())

    def handle_request(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        if host not in (f"localhost:{port}", f"127.0.0.1:{port}") or self.headers.get(
                "Origin", "http://"+host) != "http://"+host:
            return self.reply({"error": "Local requests only"}, 403)
        url = urlsplit(self.path)
        try:
            if self.command == "GET":
                if url.path == "/":
                    return self.reply(Path(__file__).with_name("index.html").read_bytes(), mime="text/html")
                if url.path == "/api/models":
                    h = hardware()
                    ctx = int(parse_qs(url.query).get("context", [4096])[0])
                    return self.reply(dict(hardware=h, rows=estimates(h, ctx),
                        sharing=bool(SHARE), affiliate=os.getenv("LOCALLENS_AFFILIATE", "")))
                if url.path == "/api/installed":
                    return self.reply(list(installed()))
                if url.path == "/api/results":
                    return self.reply(database())
            else:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 8192 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a small JSON body")
                body = json.loads(self.rfile.read(length))
                if url.path == "/api/sync":
                    return self.reply(sync())
                if url.path == "/api/share" and SHARE:
                    if body not in database() or body["imported"]:
                        raise ValueError("Choose a local result")
                    dest = Path(SHARE) / f"locallens-{uuid.uuid4()}.json"
                    with dest.open("x", encoding="utf8") as f:
                        json.dump(body, f)
                    return self.reply({"shared": True})
                if url.path == "/api/import":
                    return self.reply(database(body, True))
                if url.path == "/api/benchmark":
                    if not LOCK.acquire(False):
                        return self.reply({"error": "Benchmark already running"}, 409)
                    try:
                        row = benchmark(body["model"], body["context"])
                        database(row)
                        return self.reply(row)
                    finally:
                        LOCK.release()
            self.reply({"error": "Unknown route"}, 404)
        except (OSError, KeyError, TypeError):
            self.reply({"error": "Check that Ollama is running and the model supports generation."}, 502)
        except ValueError as e:
            self.reply({"error": str(e)}, 400)

    do_GET = do_POST = handle_request


if __name__ == "__main__":
    print("LocalLens at http://127.0.0.1:8787")
    ThreadingHTTPServer(("127.0.0.1", 8787), Handler).serve_forever()
