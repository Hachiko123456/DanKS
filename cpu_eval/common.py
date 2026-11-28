"""Content identities, portable paths and a CPU-only numerical runtime."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import sys


ROUND_ROBIN_SCHEMA = "danks_cpu_round_robin_v1"
PHASE1_SCHEMA = "danks_cpu_phase1_v1"
PHASE2_EVAL_SCHEMA = "danks_cpu_phase2_eval_v1"
PRO_SCHEMAS = frozenset({PHASE1_SCHEMA, PHASE2_EVAL_SCHEMA})
SUPPORTED_SCHEMAS = frozenset({ROUND_ROBIN_SCHEMA, PHASE1_SCHEMA, PHASE2_EVAL_SCHEMA})

WEIGHT_HASHES = {
    "danks": "91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08",
    "fabledan": "86570527c988026f74e21e84bf2f50876ede1d38c962d196e444115cf3571310",
    "danzero": "a6f132e50e205709c0efdb1b550d935c5bfc313b21726b0e70e300b6cd7ea1a3",
}


def validate_danks_pro_config(raw):
    if not isinstance(raw, dict):
        raise ValueError("danks_pro configuration must be an object")
    required = {
        "retrieval_time_budget_sec", "break_profile", "safe_gate_enabled",
        "rules_enabled", "rules_time_budget_sec", "pure_exact_enabled",
        "pure_exact_max_total_remaining", "pure_exact_max_allocations",
        "pure_exact_time_budget_sec", "pure_exact_risk_mode",
    }
    if set(raw) != required:
        raise ValueError("danks_pro configuration has missing or unexpected keys")
    cfg = dict(raw)
    for key in ("retrieval_time_budget_sec", "pure_exact_time_budget_sec"):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"danks_pro.{key} must be a positive finite number")
    rules_budget = cfg["rules_time_budget_sec"]
    if rules_budget is not None and (
        type(rules_budget) not in (int, float) or not math.isfinite(rules_budget) or rules_budget <= 0
    ):
        raise ValueError("danks_pro.rules_time_budget_sec must be null or a positive finite number")
    if not isinstance(cfg["break_profile"], str) or not cfg["break_profile"]:
        raise ValueError("danks_pro.break_profile must be a nonempty string")
    for key in ("safe_gate_enabled", "rules_enabled", "pure_exact_enabled"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"danks_pro.{key} must be a boolean")
    if type(cfg["pure_exact_max_total_remaining"]) is not int or cfg["pure_exact_max_total_remaining"] < 0:
        raise ValueError("danks_pro.pure_exact_max_total_remaining must be a non-negative integer")
    if type(cfg["pure_exact_max_allocations"]) is not int or cfg["pure_exact_max_allocations"] < 1:
        raise ValueError("danks_pro.pure_exact_max_allocations must be a positive integer")
    if cfg["pure_exact_risk_mode"] not in ("strict", "expected"):
        raise ValueError("danks_pro.pure_exact_risk_mode must be 'strict' or 'expected'")
    return cfg


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def load_json(path):
    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    def no_constants(value):
        raise ValueError(f"Invalid JSON numeric constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicates,
                      parse_constant=no_constants)


def relative_path(value):
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"Unsafe relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute():
        raise ValueError("Absolute path is not portable")
    return path


def within(root, relative, *, must_exist=True):
    root = Path(root).resolve(strict=True)
    path = root.joinpath(*relative_path(relative).parts)
    actual = path.resolve(strict=must_exist)
    if not actual.is_relative_to(root):
        raise ValueError("Path escapes payload/result root")
    return actual


def resolve_config(root):
    root = Path(root).resolve(strict=True)
    raw = load_json(root/"config.json")
    schema = raw.get("schema")
    if schema not in SUPPORTED_SCHEMAS:
        raise ValueError("Unsupported CPU evaluation configuration")
    config = dict(raw)
    expected_sources = {"danks", "arena", "rlcard", "fabledan"}
    if schema in PRO_SCHEMAS:
        expected_sources |= {"v3pro", "guandan"}
    if set(config["sources"]) != expected_sources:
        raise ValueError("Missing/unexpected source root")
    config["sources"] = {name: str(within(root, value)) for name,value in raw["sources"].items()}
    if schema in PRO_SCHEMAS:
        config["danks_pro"] = validate_danks_pro_config(raw.get("danks_pro"))
    config["weights"] = {}
    expected_weights = set(WEIGHT_HASHES) | ({"danks_p2"} if schema == PHASE2_EVAL_SCHEMA else set())
    if set(raw["weights"]) != expected_weights:
        raise ValueError("Missing/unexpected model weights for evaluation schema")
    for name, expected in WEIGHT_HASHES.items():
        entry = dict(raw["weights"][name])
        path = within(root, entry["path"])
        if entry.get("sha256") != expected or sha256_file(path) != expected:
            raise ValueError(f"Weight identity mismatch: {name}")
        entry["path"] = str(path)
        config["weights"][name] = entry
    if schema == PHASE2_EVAL_SCHEMA:
        entry = dict(raw["weights"]["danks_p2"])
        expected_p2 = entry.get("sha256")
        if (not isinstance(expected_p2, str) or len(expected_p2) != 64
                or any(c not in "0123456789abcdef" for c in expected_p2)):
            raise ValueError("Invalid danks_p2 weight SHA256")
        path = within(root, entry["path"])
        if sha256_file(path) != expected_p2:
            raise ValueError("Weight identity mismatch: danks_p2")
        entry["path"] = str(path)
        config["weights"]["danks_p2"] = entry
    if not Path(config["weights"]["danzero"]["path"]).is_relative_to(config["sources"]["rlcard"]):
        raise ValueError("DanZero native checkpoint must remain in its source root")
    config["_root"] = str(root)
    return config


def configure_cpu():
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization:
        raise RuntimeError("Start Python with PYTHONHASHSEED=0 before importing models")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("GPU was initialized in a CPU evaluation process")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def configure_imports(root, config):
    root = Path(root).resolve(strict=True)
    src = config["sources"]
    paths = [root/"application", root/"application/examples", Path(src["danks"]),
             Path(src["arena"]), Path(src["arena"])/"src", Path(src["rlcard"]), Path(src["fabledan"])]
    checks = [("DanKS", src["danks"]), ("guandan_arena", src["arena"]),
              ("evalsuite", src["arena"]), ("guandan_rlcard", src["rlcard"]),
              ("fabledan", src["fabledan"])]
    if "v3pro" in src:
        paths.append(Path(src["v3pro"]))
        checks.append(("DanKSPro", src["v3pro"]))
    if "guandan" in src:
        paths.append(Path(src["guandan"]))
        checks.append(("guandan", src["guandan"]))
    for path in reversed(paths):
        text = str(path.resolve(strict=True))
        if text not in sys.path:
            sys.path.insert(0, text)
    for name, parent in checks:
        module = sys.modules.get(name)
        if module is not None and not Path(module.__file__).resolve().is_relative_to(Path(parent)):
            raise RuntimeError(f"Already imported {name} from another source tree")


def observation_hash(observation):
    public = observation.public_state
    return canonical_hash(dict(seat=observation.seat,level=observation.level,
                               hand=observation.hand,actions=[a.to_dict() for a in observation.actions],
                               trace=public["trace"],counts=public["num_cards_left"],
                               finished=public["finished_players"],greater=public["greaterAction"],
                               owner=public["greaterPos"]))


def runtime_identity(backend):
    import numpy as np
    import torch
    from DanKS.retrieval import native_actor_core, native_cover
    native_files={}
    for name,module in (("cover",native_cover.danks_cover),("actor",native_actor_core.danks_actor_core)):
        if module is not None and getattr(module,"__file__",None):
            native_files[name]=sha256_file(module.__file__)
    return dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                backend=backend,hash_seed=os.environ.get("PYTHONHASHSEED"),numeric_threads=1,
                native_binaries=native_files if backend=="native" else {},
                retrieval_environment={key:os.environ.get(key) for key in
                                       ("DANKS_BREAK_PROFILE", "DANKS_BREAK_GROUP_WEIGHT",
                                        "DANKS_RETRIEVAL_TIME_BUDGET_SEC")})


def verify_payload_files(root):
    root = Path(root).resolve(strict=True)
    manifest = load_json(root/"payload_manifest.json")
    for relative, expected in manifest["files"].items():
        path = within(root,relative)
        if sha256_file(path) != expected:
            raise ValueError(f"Payload source/content changed: {relative}")
    return sha256_file(root/"payload_manifest.json")
