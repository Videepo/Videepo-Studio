from __future__ import annotations

import os
from pathlib import Path

VIDEEPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv_file(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from `.env` without overriding explicit process env vars."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


_load_dotenv_file(VIDEEPO_ROOT / ".env")

DATA_ROOT = Path(os.environ.get("VIDEEPO_DATA_ROOT", str(VIDEEPO_ROOT / "data"))).resolve()
DATA_DIR = DATA_ROOT
DB_PATH = DATA_ROOT / "videepo.db"
PROJECTS_DIR = DATA_ROOT / "projects"
MODELS_DIR = Path(os.environ.get("VIDEEPO_MODELS_DIR", str(DATA_ROOT / "models"))).resolve()
CACHE_ROOT = Path(os.environ.get("VIDEEPO_CACHE_ROOT", str(DATA_ROOT / "cache"))).resolve()
TOOLS_DIR = Path(os.environ.get("VIDEEPO_TOOLS_DIR", str(DATA_ROOT / "tools"))).resolve()
TRAINERS_DIR = Path(os.environ.get("VIDEEPO_TRAINERS_DIR", str(DATA_ROOT / "trainers"))).resolve()
COMFY_ROOT = Path(os.environ.get("VIDEEPO_COMFY_ROOT", str(DATA_ROOT / "comfy"))).resolve()
VIDEEPO_OFFLINE = os.environ.get("VIDEEPO_OFFLINE", "").strip().lower() in ("1", "true", "yes")

# Cloud / K3s zero-downtime settings (empty defaults preserve 100% local SQLite mode)
DATABASE_URL = os.environ.get("VIDEEPO_DATABASE_URL", "").strip()
ENABLE_GPU_WORKER = os.environ.get("VIDEEPO_ENABLE_GPU_WORKER", "1").strip().lower() not in ("0", "false", "no", "off")
GPU_AGENT_URL = os.environ.get("VIDEEPO_GPU_AGENT_URL", "").strip().rstrip("/")
GPU_AGENT_TOKEN = os.environ.get("VIDEEPO_GPU_AGENT_TOKEN", "").strip()
PATH_MAP_JSON = os.environ.get("VIDEEPO_PATH_MAP", "").strip()

BACKEND_HOST = os.environ.get("VIDEEPO_HOST", "127.0.0.1")
BACKEND_PORT = int(os.environ.get("VIDEEPO_PORT", "8788"))
FRONTEND_ORIGIN = os.environ.get("VIDEEPO_FRONTEND_ORIGIN", "http://127.0.0.1:5178")

DEFAULT_COMFY_URL = os.environ.get("VIDEEPO_COMFY_URL", "http://127.0.0.1:8189")
DEFAULT_COMFY_INPUT_DIR = Path(
    os.environ.get("VIDEEPO_COMFY_INPUT_DIR", str(COMFY_ROOT / "input"))
)
DEFAULT_COMFY_OUTPUT_DIR = Path(
    os.environ.get("VIDEEPO_COMFY_OUTPUT_DIR", str(COMFY_ROOT / "output"))
)
DEFAULT_COMFY_LORAS_DIR = Path(
    os.environ.get("VIDEEPO_COMFY_LORAS_DIR", str(COMFY_ROOT / "models" / "loras"))
)
DEFAULT_LEGACY_IMPORT_WORKDIR = os.environ.get("VIDEEPO_LEGACY_IMPORT_WORKDIR", "").strip()

# Wave 2 defaults (Multi-modal control + Stage D LoRA trainers)
DEFAULT_CONTROL_MODE = "canny"
AI_TOOLKIT_DIR = Path(os.environ.get("VIDEEPO_AI_TOOLKIT_DIR", str(TRAINERS_DIR / "ai-toolkit")))
MUSUBI_TUNER_DIR = Path(os.environ.get("VIDEEPO_MUSUBI_TUNER_DIR", str(TRAINERS_DIR / "musubi-tuner")))

# Pilot 1 / Shared Pinned Linux GPU Docker Worker (Video Depth Anything + future 3DGS pilots)
WORKER_3D_IMAGE = os.environ.get("VIDEEPO_3D_WORKER_IMAGE", "videepo-3d-worker:latest").strip()
VDA_ENCODER = os.environ.get("VIDEEPO_VDA_ENCODER", "vits").strip().lower()
VDA_INPUT_SIZE = max(224, int(os.environ.get("VIDEEPO_VDA_INPUT_SIZE", "518")))
VDA_MIN_FREE_VRAM_GB = float(os.environ.get("VIDEEPO_VDA_MIN_FREE_VRAM_GB", "12.0"))
VDA_TIMEOUT_SEC = max(30, int(os.environ.get("VIDEEPO_VDA_TIMEOUT_SEC", "240")))

# Default models per user preference: FLUX.2 [dev] + LTX-2.3 22B
DEFAULT_IMAGE_MODEL = "flux2_dev"
DEFAULT_VIDEO_MODEL = "ltx23"

# Default local Vision-Language Model for Swimlane 3.5 (Scene & Cast Analysis)
DEFAULT_VISION_URL = os.environ.get("VIDEEPO_VISION_URL", "http://127.0.0.1:11434")
DEFAULT_VISION_MODEL = os.environ.get("VIDEEPO_VISION_MODEL", "qwen3-vl-32b-nvfp4")
DEFAULT_VISION_AUTO_APPLY_THRESHOLD = 0.85
DEFAULT_VISION_QUALITY = "high"
DEFAULT_VISION_CONCURRENCY = max(1, min(6, int(os.environ.get("VIDEEPO_VISION_CONCURRENCY", "3"))))
VLLM_VISION_CONTAINER = os.environ.get("VIDEEPO_VLLM_VISION_CONTAINER", "videepo-vision-vllm").strip()

# Wave 1 defaults (pure-Python / CPU ONNX / Whisper)
DEFAULT_COLOR_MATCH_METHOD = "mkl"
DEFAULT_DETECTOR_NEW_PROJECT = "transnetv2"
DEFAULT_MAX_CHUNK_FRAMES = int(os.environ.get("VIDEEPO_MAX_CHUNK_FRAMES", "161"))
DEFAULT_WHISPER_MODEL = os.environ.get("VIDEEPO_WHISPER_MODEL", "small.en")
DEFAULT_WHISPER_DEVICE = os.environ.get("VIDEEPO_WHISPER_DEVICE", "cpu")
DEFAULT_WHISPER_COMPUTE_TYPE = os.environ.get("VIDEEPO_WHISPER_COMPUTE_TYPE", "int8")

DEFAULT_STYLE_PROMPT = (
    "Restyle this source animation/video frame into an ultra-photorealistic live-action "
    "cinema still with feature-film VFX quality. "
    "Keep every existing element, subject, pose, background, color mood, and composition "
    "strictly identical—do not add, remove, or invent new objects, creatures, or scenery. "
    "Upgrade only the rendering quality, material realism, and lighting: replace flat "
    "stylized surfaces with hyper-detailed physically realistic micro-textures, accurate "
    "surface materials, crisp edges, realistic reflections, deep natural shadows, volumetric "
    "cinema lighting, 35mm anamorphic optics, and subtle film grain."
)

DEFAULT_STYLE_NEG = (
    "low poly, flat shading, smooth plastic, toy texture, cartoon, video game graphics, "
    "character sheet, turnaround sheet, multiple views, duplicate characters, "
    "blueprint grid lines, split panel layout, added objects, hallucinated elements, blurry, "
    "distorted silhouettes, text, watermark"
)

DEFAULT_VIDEO_PROMPT = (
    "Ultra-photorealistic IMAX live-action feature-film footage with cinema-grade visual "
    "effects. Hyper-detailed physically realistic materials, fine surface micro-textures, "
    "accurate specular reflections, volumetric cinematic lighting, rich theatrical color "
    "grading, and subtle natural film grain matching the reference image. Preserve exact "
    "original subjects, background, framing, and motion with rock-solid temporal stability."
)

DEFAULT_VIDEO_NEG = (
    "blurry, out of focus, low quality, cartoon, plastic toy, flat shading, cel shaded, "
    "camera lens, spotlight, added objects, changing proportions, flicker, wobble, morphing, "
    "deformed geometry, watermark, text"
)


# Default LTX-2.3 22B Quality & Lip-Sync 3-LoRA Stack (A/B verified on Chunk #098 v6).
# Gracefully skipped if a file is missing from ComfyUI's loras directory, and overridable
# via params_override={"use_default_quality_loras": False}.
DEFAULT_LTX23_QUALITY_LORAS = [
    {"lora_name": "experiments/ltx23_3dreal_3DREAL-light.safetensors", "strength": 0.40},
    {"lora_name": "experiments/LTX-2.3-22b-AV-LoRA-talking-head-v1.safetensors", "strength": 0.55, "character_only": True},
    {"lora_name": "experiments/LTX2.3_Crisp_Enhance.safetensors", "strength": 0.40},
]


def ensure_data_dirs() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def get_path_map() -> list[tuple[str, str]]:
    """
    Parse `VIDEEPO_PATH_MAP` JSON dictionary (e.g. `{"C:/Videepo/data": "/data/videepo"}`)
    into normalized `(src_prefix, dst_prefix)` pairs sorted longest-prefix first.
    """
    raw = (os.environ.get("VIDEEPO_PATH_MAP") or PATH_MAP_JSON or "").strip()
    if not raw:
        return []
    import json

    try:
        parsed = json.loads(raw)
    except Exception:
        return []
    if not isinstance(parsed, dict):
        return []
    pairs: list[tuple[str, str]] = []
    for k, v in parsed.items():
        ks = str(k or "").replace("\\", "/").rstrip("/")
        vs = str(v or "").replace("\\", "/").rstrip("/")
        if ks and vs:
            pairs.append((ks, vs))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def resolve_storage_path(raw_path: str | Path | None) -> Path | None:
    """
    Resolve a DB-stored or request path across Windows <-> Linux K3s NFS mounts.
    If the path exists directly on the current OS, return it immediately; otherwise
    apply `VIDEEPO_PATH_MAP` prefix translation (case-insensitive for Windows drives).
    """
    if raw_path is None:
        return None
    s = str(raw_path).strip()
    if not s:
        return None
    direct = Path(s)
    if direct.exists():
        return direct
    norm = s.replace("\\", "/")
    norm_low = norm.lower()
    for src_prefix, dst_prefix in get_path_map():
        src_low = src_prefix.lower()
        if norm_low == src_low:
            return Path(dst_prefix)
        if norm_low.startswith(src_low + "/"):
            suffix = norm[len(src_prefix):]
            return Path(dst_prefix + suffix)
    return Path(norm) if os.name != "nt" else direct
