"""Hub metadata only: sizes, pinned URLs and config; never fetch model weights."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote
from urllib.request import urlopen

import yaml
from huggingface_hub import HfApi

from advisor.paths import DATA

QUANTS = {"Q2_K": 2, "Q3_K_M": 3, "Q4_K_M": 4, "Q5_K_M": 5, "Q6_K": 6, "Q8_0": 8}


def load_catalog(path=DATA / "catalog_cache.json"):
    if not path.exists():
        return {"options": [], "errors": ["No cache. Run python -m advisor.refresh_catalog."]}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != 1 or not isinstance(payload.get("options"), list):
            raise ValueError("Invalid cache")
        return payload
    except (ValueError, OSError):
        return {"options": [], "errors": ["Catalog cache invalid; refresh metadata."]}


def _fetch_config(repo, revision):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/config.json"
    with urlopen(url, timeout=20) as response:
        config = json.load(response)
    if "text_config" in config:
        config = config["text_config"]
    return {
        "num_hidden_layers": config["num_hidden_layers"],
        "num_key_value_heads": config.get("num_key_value_heads", config["num_attention_heads"]),
        "head_dim": config.get("head_dim")
        or config["hidden_size"] // config["num_attention_heads"],
        "max_position_embeddings": config["max_position_embeddings"],
        "source": url,
    }


def repo_options(api, model, repo, config):
    info = api.model_info(repo["id"], files_metadata=True)
    revision = info.sha
    groups = {}
    for file in info.siblings or []:
        name = file.rfilename
        if not file.size or file.size <= 0:
            continue
        if repo["format"] == "GGUF":
            if not name.lower().endswith(".gguf") or "mmproj" in name.lower():
                continue
            quant = next(
                (q for q in QUANTS if re.search(r"(?:^|[-_.])" + q + r"(?:[-_.]|$)", name, re.I)),
                None,
            )
            if not quant:
                continue
        else:
            if not name.endswith(".safetensors"):
                continue
            quant = str(repo["bits"]) + "bit"
        groups.setdefault(quant, []).append(file)
    options = []
    for quant, files in groups.items():
        # Sum shards; reject duplicate complete variants inside one quant group.
        if repo["format"] == "GGUF" and len(files) > 1:
            shard = [re.search(r"-(\d{5})-of-(\d{5})\.gguf$", f.rfilename) for f in files]
            if (
                not all(shard)
                or len(files) != int(shard[0][2])
                or sorted(int(s[1]) for s in shard) != list(range(1, len(files) + 1))
            ):
                continue
        file_records = [
            {
                "name": f.rfilename,
                "size_bytes": f.size,
                "url": f"https://huggingface.co/{repo['id']}/resolve/{revision}/"
                + quote(f.rfilename, safe="/")
                + "?download=true",
            }
            for f in files
        ]
        size = sum(f.size for f in files)
        options.append(
            {
                "id": f"{repo['id']}@{revision}:{quant}",
                "repo_id": repo["id"],
                "revision": revision,
                "model_id": model["id"],
                "name": model["name"],
                "params_b": model["params_b"],
                "model_family": model["model_family"],
                "use_cases": model["use_cases"],
                "format": repo["format"],
                "quant": quant,
                "quant_method": f"{repo['format']}:{quant}",
                "bits_per_weight": QUANTS[quant] if repo["format"] == "GGUF" else repo["bits"],
                "size_bytes": size,
                "file_size_gb": size / 1e9,
                "files": file_records,
                "download_url": file_records[0]["url"]
                if len(files) == 1
                else f"https://huggingface.co/{repo['id']}/tree/{revision}",
                "source": f"https://huggingface.co/{repo['id']}/tree/{revision}",
                "label": "external",
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "config": config,
                "downloads": info.downloads or 0,
                "license_note": "Check repository model card/license before downloading.",
            }
        )
    return options


def refresh_catalog(
    models_path=DATA / "models.yaml", cache_path=DATA / "catalog_cache.json", api=None
):
    api = api or HfApi(token=False)
    models = yaml.safe_load(models_path.read_text(encoding="utf-8"))["models"]
    previous = load_catalog(cache_path)
    errors, options, tasks = [], [], []
    for model in models:
        try:
            info = api.model_info(model["id"])
            config = _fetch_config(model["id"], info.sha)
        except Exception as error:
            errors.append(
                f"{model['id']}: config unavailable ({type(error).__name__}); kept cache."
            )
            options.extend(o for o in previous["options"] if o["model_id"] == model["id"])
            continue
        tasks.extend((model, repo, config) for repo in model["repos"])

    def fetch(task):
        model, repo, config = task
        try:
            return repo_options(api, model, repo, config), None
        except Exception as error:
            retained = [o for o in previous["options"] if o["repo_id"] == repo["id"]]
            return (
                retained,
                f"{repo['id']}: {type(error).__name__}; retained prior cache if present.",
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        for found, error in pool.map(fetch, tasks):
            options.extend(found)
            if error:
                errors.append(error)
    payload = {
        "version": 1,
        "refreshed_at": datetime.now(timezone.utc).isoformat(),
        "options": sorted(options, key=lambda o: o["id"]),
        "errors": errors,
        "note": "External Hub metadata only. No weights downloaded. Pinned revision URLs.",
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(cache_path)
    return payload
