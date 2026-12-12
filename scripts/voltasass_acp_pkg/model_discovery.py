"""Model discovery and server health inspection for VoltaSASS ACP."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

DEFAULT_ROOT: Path = Path(
    os.environ.get(
        "VOLTASASS_ROOT",
        str(Path(__file__).resolve().parent.parent.parent),
    )
)
DEFAULT_URL: str = os.environ.get("VOLTASASS_URL", "http://127.0.0.1:18080").rstrip("/")
DEFAULT_START_TIMEOUT: float = float(os.environ.get("VOLTASASS_START_TIMEOUT", "120"))

_PREFERRED_MODELS = (
    "Qwen4-35B-A3B-IQ4_XS",
    "Qwen3.8-27B-Uncensored-IQ4_XS",
    "Qwen3-8B",
    "Qwen3-0.6B",
)


def _env_is_one(name: str) -> bool:
    return os.environ.get(name) == "1"


def _skip_autostart() -> bool:
    return _env_is_one("VOLTASASS_SKIP_AUTOSTART")


def _allow_external() -> bool:
    return _env_is_one("VOLTASASS_ALLOW_EXTERNAL")


def _is_foreign_health(health: Any) -> bool:
    """Return True when *health* describes a non-VoltaSASS service.

    A service is foreign when its health payload carries a ``service``
    field that is present and is not ``"voltasass"``.  The real
    VoltaSASS server's ``/health`` payload has no ``service`` field
    (``{"status":"ok","backend":...,"model":...}``), so absence of the
    field is treated as VoltaSASS-compatible.  ``VOLTASASS_SKIP_AUTOSTART``
    (mock/external servers used by E2E tests) and
    ``VOLTASASS_ALLOW_EXTERNAL`` both bypass the foreign check.
    """

    if _skip_autostart() or _allow_external():
        return False
    if not isinstance(health, dict):
        return False
    service = health.get("service")
    if service is None:
        return False
    service_str = str(service).strip()
    if not service_str:
        return False
    return service_str.lower() != "voltasass"


# Backwards/forward-compatible alias.
_is_foreign_service = _is_foreign_health
is_foreign_health = _is_foreign_health


def _health_is_usable(health: Any) -> bool:
    """True when *health* means a (non-foreign) VoltaSASS server answers."""

    if health is None:
        return False
    if health is True:
        return True
    if isinstance(health, dict):
        return not _is_foreign_health(health)
    return bool(health)


_is_usable_health = _health_is_usable
_is_voltasass_health = _health_is_usable


def _inspect_health(base_url: str, timeout: float = 0.75) -> dict[str, Any] | None:
    """GET ``<base_url>/health`` and parse JSON if possible.

    Returns the parsed JSON object on a 2xx response, ``{}`` for a 2xx
    response whose body is not a JSON object, and ``None`` when the
    server is unreachable or returns a non-2xx status.
    """

    if not base_url:
        return None
    url = str(base_url).rstrip("/")
    if not url.endswith("/health"):
        url = f"{url}/health"
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status is not None and not (200 <= int(status) < 300):
                return None
            raw = resp.read()
    except Exception:
        return None
    if not raw:
        return {}
    try:
        text = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
    except Exception:
        return {}
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except Exception:
        return {}
    if isinstance(parsed, dict):
        return parsed
    return {"value": parsed}


def _http_json(url: str, timeout: float = 0.75) -> dict[str, Any] | None:
    headers = {"Accept": "application/json"}
    api_key = os.environ.get("VOLTASASS_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, method="GET", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _live_server_models(base_url: str, timeout: float = 0.75) -> list[str]:
    if not base_url:
        return []
    data = _http_json(f"{str(base_url).rstrip('/')}/v1/models", timeout=timeout)
    if not data:
        return []
    items = data.get("data")
    if not isinstance(items, list):
        return []
    models: list[str] = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
            models.append(item["id"].strip())
    return models


live_server_models = _live_server_models


def _find_dflash2(stem: str, dflash_dirs: list[Path]) -> str | None:
    """Find the ``*-DFlash2`` directory belonging to a GGUF *stem*.

    Matches an exact ``<stem>-DFlash2`` directory first, otherwise the
    longest ``<base>-DFlash2`` whose base is a dash-prefix of the stem
    (e.g. ``Qwen4-35B-A3B-IQ4_XS.gguf`` -> ``Qwen4-35B-A3B-DFlash2`` and
    ``Qwen3.8-27B-Uncensored-IQ4_XS.gguf`` -> ``Qwen3.8-27B-DFlash2``).
    """

    best: Path | None = None
    best_base_len = -1
    for cand in dflash_dirs:
        if not cand.name.endswith("-DFlash2"):
            continue
        base = cand.name[: -len("-DFlash2")]
        if stem == base or stem.startswith(base + "-"):
            if len(base) > best_base_len:
                best = cand
                best_base_len = len(base)
    return str(best) if best is not None else None


def _scan_local_models(root: Path) -> dict[str, dict[str, Any]]:
    """Scan ``<root>/models`` (or ``VOLTASASS_MODELS_DIR``) without network."""

    found: dict[str, dict[str, Any]] = {}
    models_dir = Path(os.environ.get("VOLTASASS_MODELS_DIR", str(Path(root) / "models")))
    try:
        if not models_dir.is_dir():
            return found
    except Exception:
        return found

    try:
        children = list(models_dir.iterdir())
    except Exception:
        return found
    dflash_dirs = [
        p for p in children if _is_dir_safe(p) and p.name.endswith("-DFlash2")
    ]

    # GGUF checkpoints (hybrid models), optionally with a DFlash2 dir.
    try:
        ggufs = sorted(models_dir.glob("*.gguf"), key=lambda p: p.name.lower())
    except Exception:
        ggufs = []
    for gguf in ggufs:
        model_id = gguf.stem
        if not model_id:
            continue
        dflash = _find_dflash2(model_id, dflash_dirs)
        try:
            size_gb = gguf.stat().st_size / (1024**3)
            description = f"GGUF ({size_gb:.1f} GB)"
        except Exception:
            description = "GGUF"
        found[model_id] = {
            "id": model_id,
            "name": model_id,
            "description": description,
            "kind": "gguf",
            "path": str(gguf),
            "vpack": None,
            "dflash2": dflash,
        }

    # Dense safetensors model dirs, optionally with a ``<id>-vpack`` dir.
    dense_dirs = sorted(children, key=lambda p: p.name.lower())
    for child in dense_dirs:
        if not _is_dir_safe(child):
            continue
        if child.name.endswith("-vpack") or child.name.endswith("-DFlash2"):
            continue
        if not (child / "config.json").is_file():
            continue
        model_id = child.name
        vpack_dir = models_dir / f"{model_id}-vpack"
        vpack = str(vpack_dir) if _is_dir_safe(vpack_dir) else None
        if model_id in found:
            # A GGUF and a dense dir sharing an id are not expected; keep
            # the first (GGUF) entry and only fill gaps.
            if found[model_id].get("vpack") is None and vpack is not None:
                found[model_id]["vpack"] = vpack
            continue
        found[model_id] = {
            "id": model_id,
            "name": model_id,
            "description": "Safetensors + vpack" if vpack else "Safetensors",
            "kind": "dense",
            "path": str(child),
            "vpack": vpack,
            "dflash2": None,
        }
    return found


def _is_dir_safe(path: Path) -> bool:
    try:
        return path.is_dir()
    except Exception:
        return False


def discover_models(root: Path, base_url: str) -> list[dict[str, Any]]:
    """Return local VoltaSASS models from a running server and models dir.

    Live models are only taken from ``base_url`` when its ``/health``
    response is usable and not a foreign service (see
    :func:`_is_foreign_health`), or when ``VOLTASASS_SKIP_AUTOSTART=1``
    (mock/external servers used by E2E tests).  Each returned dict has
    keys ``id``, ``name``, ``description``, ``kind``, ``path``,
    ``vpack`` and ``dflash2``.  A single fallback entry is returned when
    nothing is found.
    """

    root = Path(root)
    found: dict[str, dict[str, Any]] = {}

    allow_live = False
    if base_url:
        if _skip_autostart():
            allow_live = True
        else:
            health = _inspect_health(str(base_url).rstrip("/"))
            if _health_is_usable(health):
                allow_live = True

    if allow_live:
        for model_id in _live_server_models(str(base_url).rstrip("/")):
            found[model_id] = {
                "id": model_id,
                "name": f"{model_id} (running)",
                "description": f"Loaded on {base_url}",
                "kind": "live",
                "path": None,
                "vpack": None,
                "dflash2": None,
            }

    for model_id, entry in _scan_local_models(root).items():
        if model_id in found:
            # Keep the "(running)" live naming, but expose the on-disk
            # location/backing artefacts for auto-starting.
            for key in ("kind", "path", "vpack", "dflash2"):
                found[model_id][key] = entry.get(key)
        else:
            found[model_id] = entry

    if not found:
        fallback = os.environ.get("VOLTASASS_MODEL", "Qwen4-35B-A3B-IQ4_XS")
        found[fallback] = {
            "id": fallback,
            "name": fallback,
            "description": "Default VoltaSASS model",
            "kind": "default",
            "path": None,
            "vpack": None,
            "dflash2": None,
        }
    return list(found.values())


def preferred_default_model(models: list[dict[str, Any]]) -> str:
    """Pick the model id to default to from *models*."""

    override = os.environ.get("VOLTASASS_MODEL", "").strip()
    entries = [m for m in (models or []) if isinstance(m, dict) and m.get("id")]
    if override and any(m.get("id") == override for m in entries):
        return override
    for entry in entries:
        if entry.get("kind") == "live":
            return str(entry["id"])
    for preferred in _PREFERRED_MODELS:
        if any(m.get("id") == preferred for m in entries):
            return preferred
    if entries:
        return str(entries[0]["id"])
    return override or _PREFERRED_MODELS[0]


_preferred_default_model = preferred_default_model

