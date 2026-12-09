"""Application orchestration shared by UI and tests; local CSV reread each request."""

import hashlib
import pickle
from threading import Lock

import pandas as pd

from advisor.catalog import load_catalog
from advisor.experience import format_options, recovery_message, resolve_short_reply, shortlist
from advisor.hardware_db import enrich
from advisor.paths import ARTIFACT, DATA
from advisor.recommend import recommend
from advisor.speed import MIN_GROUPS, MIN_ROWS, observations, predictor_status
from benchmarks.schema import COLUMNS
from chat.extract_specs import extract_with_info
from chat.fallback import followups
from chat.specs import HardwareSpec
from predictor.train import train

_TRAIN_LOCK = Lock()


def auto_train(rows, csv_path=DATA / "benchmarks.csv", artifact_path=ARTIFACT):
    speed_rows = [r for r in rows if r.gen_tok_s is not None]
    if len(speed_rows) < MIN_ROWS or len({r.hardware_name for r in speed_rows}) < MIN_GROUPS:
        return
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    with _TRAIN_LOCK:
        if artifact_path.exists():
            try:
                with artifact_path.open("rb") as stream:
                    if pickle.load(stream).get("data_sha256") == digest:
                        return
            except (OSError, EOFError, ValueError, pickle.UnpicklingError):
                pass
        artifact, _ = train(rows)
        artifact["data_sha256"] = digest
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        temp = artifact_path.with_suffix(".tmp")
        temp.write_bytes(pickle.dumps(artifact))
        temp.replace(artifact_path)


def merge_specs(previous, fresh):
    if not previous:
        return fresh
    old = HardwareSpec.model_validate(previous)
    # Naming a new chip starts a new hardware description; goal can carry over.
    new_hardware = (fresh.chip and old.chip and fresh.chip != old.chip) or (
        fresh.device_type and old.device_type and fresh.device_type != old.device_type
    )
    values = fresh.model_dump() if new_hardware else old.model_dump()
    for key, value in fresh.model_dump().items():
        if key in {"goal", "clarification_questions", "evidence", "hardware_tier"}:
            continue
        if value is not None:
            values[key] = value
    goal = old.goal.model_dump()
    goal.update({k: v for k, v in fresh.goal.model_dump().items() if v is not None})
    values["goal"] = goal
    values["evidence"] = ({} if new_hardware else old.evidence) | fresh.evidence
    result = HardwareSpec.model_validate(values)
    result.clarification_questions = list(
        dict.fromkeys(
            [q for q in fresh.clarification_questions if "Multiple GPUs" in q] + followups(result)
        )
    )
    return result


def advise(spec, format_preference="Automatic"):
    rows = observations()
    notices = []
    try:
        auto_train(rows)
    except (ValueError, OSError) as error:
        notices.append(
            f"Automatic training unavailable ({type(error).__name__}); baseline available."
        )
    catalog = load_catalog()
    formats = format_options(spec, format_preference)
    options = [o for o in catalog["options"] if formats is None or o["format"] in formats]
    result = recommend(spec, options, rows, limit=100)
    result["eligible_count"] = len(result["recommendations"])
    result["recommendations"] = shortlist(result["recommendations"])
    result["catalog_status"] = {
        "refreshed_at": catalog.get("refreshed_at", "not refreshed"),
        "options": len(catalog["options"]),
        "errors": catalog.get("errors", []),
    }
    result["notices"] = notices
    result["status"] = predictor_status()
    result["recovery"] = recovery_message(spec, result)
    return result


def understand(text, previous=None):
    extraction = extract_with_info(text)
    extraction.spec = resolve_short_reply(text, previous, extraction.spec)
    spec = merge_specs(previous, extraction.spec)
    return spec, extraction


def describe(text, previous=None):
    spec, extraction = understand(text, previous)
    return spec, extraction, advise(spec)


def benchmark_data(model="All", hardware="All", source="All"):
    rows = observations()
    counts = {
        label: sum(r.source == label for r in rows)
        for label in ("measured", "external", "estimated")
    }
    selected = [
        r.model_dump(mode="json")
        for r in rows
        if (model == "All" or r.model_name == model)
        and (hardware == "All" or r.hardware_name == hardware)
        and (source == "All" or r.source == source)
    ]
    columns = COLUMNS
    return pd.DataFrame(selected, columns=columns), counts, rows


def how_it_works():
    return predictor_status()


def correct_specs(state, fields):
    old = HardwareSpec.model_validate(state or {})
    data = old.model_dump()
    for key, value in fields.items():
        if key not in {"context", "use_case", "priority"}:
            data[key] = value if value != "" else None
            if key in old.evidence and value != getattr(old, key):
                data["evidence"][key] = "estimated: corrected by user; not measured."
    if fields.get("device_type") != old.device_type and fields.get("chip") == old.chip:
        data["chip"] = None
        if fields.get("hardware_name") == old.hardware_name:
            data["hardware_name"] = None
    if fields.get("vram_gb") != old.vram_gb or fields.get("chip") != old.chip:
        if fields.get("mem_bandwidth_gbs") == old.mem_bandwidth_gbs:
            data["mem_bandwidth_gbs"] = None
            data["evidence"].pop("mem_bandwidth_gbs", None)
    data["hardware_tier"] = fields.get("hardware_tier") or "user"
    data["goal"] = {
        "context_length": fields.get("context"),
        "use_case": fields.get("use_case"),
        "priority": fields.get("priority"),
    }
    spec = HardwareSpec.model_validate(data)
    if spec.chip:
        spec = enrich(spec, spec.chip)
    spec.clarification_questions = followups(spec)
    return spec
