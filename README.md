# LocalLens

Run on the machine you want to evaluate with Python 3.10+ and SQLite support.

```sh
python app.py
```

Open http://127.0.0.1:8787. No pip packages required. For real measurements install [Ollama](https://ollama.com), start it locally, and pull a text model such as `ollama pull llama3.2:1b`. Select Benchmarks → Refresh → Start benchmark. Avoid concurrent workloads. Repeat runs to assess variability.

## Interpreting results

- Linux, Windows and macOS report CPU and physical RAM. Linux also checks the cgroup v2 memory limit. Only the largest NVIDIA GPU visible to nvidia-smi is modeled. Apple unified memory, AMD acceleration, multiple GPUs and partial offload are not modeled. Ollama can still use those devices.
- The 12 dense model profiles use rounded parameter counts and approximate FP16 KV cache sizes. Memory includes weights (5, 6, 8.5 or 16 effective bits), cache for the selected context and 0.55 GiB overhead. Budgets are 90% of total VRAM or 75% of total RAM. Check free memory before loading. Availability of specific quantized builds varies.
- Decode estimates divide generic effective bandwidth by weight size. They do not measure your bandwidth, account for compute limits or predict prompt processing. The optimizer maximizes parameter count then precision above your speed threshold. This is a heuristic, not a quality ranking.
- Benchmarks use the installed model's actual quantization, independently of the explorer. Each run requests up to 128 generated tokens at temperature zero and reports eval_count divided by eval_duration in seconds. Context is requested capacity, not prompt length. Only use local models. Known cloud tags are filtered. Set OLLAMA_NO_CLOUD=1 on the Ollama server for offline use.
- Results are kept in ~/.locallens.sqlite. The latest 500 local and imported records combined are displayed. Export JSON and import it on another device, or point LOCALLENS_COMMUNITY_DIR at an existing trusted shared folder on each machine. Share publishes one record after confirmation. Community → Sync reads locallens-*.json and skips invalid or duplicate reports. Imports are unverified. Reports include model name, OS, CPU, GPU, memory, settings, token count, speed and timestamp. There is no hosted service or automatic upload.

## Local developer API

Use http://127.0.0.1:8787 and application/json for POST bodies. Keep the server on loopback. No authentication or public hosting support.

| Method | Path | Input |
|---|---|---|
| GET | /api/models?context=4096 | 2048, 4096 or 8192 |
| GET | /api/installed | Local Ollama tags |
| GET | /api/results | Recent reports |
| POST | /api/benchmark | `{"model":"llama3.2:1b","context":4096}` |
| POST | /api/import | One exported report |
| POST | /api/share | One exact local record from results, shared folder required |
| POST | /api/sync | `{}` with shared folder configured |

Set LOCALLENS_AFFILIATE to an HTTPS partner URL to enable the disclosed upgrade link. The optimizer and API are free in this build. Billing, premium entitlement checks and affiliate enrollment are outside this release.

Run `python -m unittest` for estimator, timing, cloud filtering and community storage checks. Timing tests mock Ollama.
