import hashlib
import json
from functools import lru_cache
from pathlib import Path

MODULES = ("Planning", "Reflection")
TEMPERATURE = 0.3
ROOT = Path(__file__).parent


@lru_cache(None)
def prompt(name):
    return (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8")


def seed_for(seed, key):
    return int(hashlib.sha256(f"{seed}/{key}".encode()).hexdigest()[:7], 16)


def condition(question, notes=None):
    return question if notes is None else f"question:{question} temp_memory:{notes}"


def schema(*fields):
    return {
        "type": "object",
        "properties": {f: {"type": "string"} for f in fields},
        "required": list(fields),
        "additionalProperties": False,
    }


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def freeze(path, data):
    if not path.exists():
        write(path, data)
    elif read(path) != data:
        raise ValueError(f"Inputs changed for {path}. Select a fresh output directory.")
