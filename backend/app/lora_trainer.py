from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml
from PIL import Image

from . import config, db, gpu_agent_client

IMAGE_LORA_MODELS = ("flux2_dev", "qwen_edit_2511")
VIDEO_LORA_MODELS = ("ltx23", "wan22_vace")

# Mapping from Videepo target_model -> HuggingFace/local base reference for ai-toolkit / musubi-tuner
AI_TOOLKIT_BASE_MODELS: Dict[str, Dict[str, Any]] = {
    "flux2_dev": {
        "name_or_path": os.environ.get("VIDEEPO_FLUX2_HF_MODEL", "black-forest-labs/FLUX.2-dev"),
        "arch": "flux2",
        "quantize": True,
    },
    "qwen_edit_2511": {
        "name_or_path": os.environ.get("VIDEEPO_QWEN_HF_MODEL", "Qwen/Qwen-Image-Edit-2511"),
        "arch": "qwen_image_edit_plus",
        "quantize": True,
    },
}


def _find_venv_python(root_dir: Path) -> Optional[Path]:
    for cand in (
        root_dir / ".venv" / "Scripts" / "python.exe",
        root_dir / "venv" / "Scripts" / "python.exe",
        root_dir / ".venv" / "bin" / "python",
        root_dir / "venv" / "bin" / "python",
    ):
        if cand.is_file():
            return cand
    return None


def get_trainer_status(*, local_only: bool = False) -> Dict[str, Any]:
    """Read-only availability probe for Stage D LoRA trainers (local or remote Windows `videepo-gpu-agent`)."""
    if not local_only and gpu_agent_client.is_configured():
        remote_st = gpu_agent_client.get_remote_trainer_status_sync()
        if remote_st is not None:
            return remote_st
    at_dir = config.AI_TOOLKIT_DIR
    at_run = at_dir / "run.py"
    at_py = _find_venv_python(at_dir)

    mt_dir = config.MUSUBI_TUNER_DIR
    mt_train = mt_dir / "wan_train_network.py"
    mt_train_alt = mt_dir / "src" / "musubi_tuner" / "wan_train_network.py"
    mt_py = _find_venv_python(mt_dir)

    return {
        "comfy_loras_dir": str(config.DEFAULT_COMFY_LORAS_DIR),
        "comfy_loras_writable": config.DEFAULT_COMFY_LORAS_DIR.is_dir(),
        "ai_toolkit": {
            "installed": bool(at_run.is_file() and at_py is not None),
            "repo_present": at_run.is_file(),
            "venv_ready": at_py is not None,
            "dir": str(at_dir),
            "python": str(at_py) if at_py else None,
            "supports": list(IMAGE_LORA_MODELS),
        },
        "musubi_tuner": {
            "installed": bool((mt_train.is_file() or mt_train_alt.is_file()) and mt_py is not None),
            "repo_present": mt_train.is_file() or mt_train_alt.is_file(),
            "venv_ready": mt_py is not None,
            "dir": str(mt_dir),
            "python": str(mt_py) if mt_py else None,
            "supports": list(VIDEO_LORA_MODELS),
        },
        "setup_script": str(config.VIDEEPO_ROOT / "scripts" / "setup-lora-trainers.ps1"),
    }


def materialize_form_dataset(
    conn,
    form_id: str,
    dataset_dir: Path,
    trigger_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Export a Character Form's approved Target Style Bank images + Astra `.txt` captions
    into a clean flat folder ready for `ai-toolkit` or `musubi-tuner`.
    """
    row = conn.execute(
        """
        SELECT cf.*, c.name AS character_name, c.series_name
        FROM character_forms cf
        JOIN characters c ON c.id = cf.character_id
        WHERE cf.id = ?
        """,
        (form_id,),
    ).fetchone()
    if not row:
        raise ValueError("Character form not found")
    fd = dict(row)

    media_rows = conn.execute(
        "SELECT * FROM character_media WHERE form_id = ? AND bank = 'target' ORDER BY is_primary DESC, created_at ASC",
        (form_id,),
    ).fetchall()
    all_tgt = []
    for r in media_rows:
        rp = config.resolve_storage_path(r["file_path"]) if r["file_path"] else None
        if rp and rp.is_file():
            d = dict(r)
            d["file_path"] = str(rp)
            all_tgt.append(d)
    if not all_tgt:
        raise ValueError("No Target Style Bank images available for LoRA training")

    singles = [m for m in all_tgt if not m.get("is_sheet") and m.get("view_angle") != "turnaround_sheet"]
    chosen = singles if singles else all_tgt

    slug = "".join(ch if ch.isalnum() else "_" for ch in f"{fd['character_name']}_{fd['name']}".lower()).strip("_")
    trigger = (trigger_override or fd.get("lora_trigger") or "").strip() or f"vdp_{slug}"
    desc = (fd.get("target_description") or f"{fd['character_name']} ({fd['name']})").strip()
    astra_captions = db.parse_json_col(fd.get("lora_captions_json"), {})
    if not isinstance(astra_captions, dict):
        astra_captions = {}

    dataset_dir.mkdir(parents=True, exist_ok=True)
    exported: List[Dict[str, str]] = []
    for idx, m in enumerate(chosen, start=1):
        src_p = Path(m["file_path"])
        angle = str(m.get("view_angle") or "three_quarter")
        angle_phrase = angle.replace("_", " ")
        stem = f"{idx:03d}_{angle}"
        dst_png = dataset_dir / f"{stem}.png"
        dst_txt = dataset_dir / f"{stem}.txt"

        custom_cap = str(astra_captions.get(angle) or "").strip()
        if custom_cap:
            caption = custom_cap if trigger.lower() in custom_cap.lower() else f"{trigger}, {custom_cap}"
        else:
            caption = (
                f"{trigger}, {angle_phrase} view of {fd['character_name']} ({fd['name']}), "
                f"{desc}, photorealistic cinema film still, crisp materials, neutral lighting"
            )
        with Image.open(src_p) as im:
            im.convert("RGB").save(dst_png, format="PNG")
        dst_txt.write_text(caption, encoding="utf-8")
        exported.append({"image": str(dst_png), "caption": caption, "angle": angle})

    return {
        "form_id": form_id,
        "character_name": fd["character_name"],
        "form_name": fd["name"],
        "slug": slug,
        "trigger": trigger,
        "image_count": len(exported),
        "dataset_dir": str(dataset_dir),
        "samples": exported,
    }


def build_ai_toolkit_config(
    run_name: str,
    dataset_dir: Path,
    output_dir: Path,
    target_model: str = "flux2_dev",
    trigger_word: str = "",
    steps: int = 1000,
    rank: int = 16,
    learning_rate: float = 1e-4,
    resolution: int = 1024,
) -> Dict[str, Any]:
    """Generate a clean `ostris/ai-toolkit` YAML job config dictionary for FLUX.2 / Qwen-Image."""
    spec = AI_TOOLKIT_BASE_MODELS.get(target_model, AI_TOOLKIT_BASE_MODELS["flux2_dev"])
    res_list = sorted({512, 768, int(resolution)}) if int(resolution) >= 768 else [int(resolution)]
    return {
        "job": "extension",
        "config": {
            "name": run_name,
            "process": [
                {
                    "type": "diffusion_trainer",
                    "training_folder": str(output_dir),
                    "device": "cuda:0",
                    "trigger_word": trigger_word,
                    "network": {
                        "type": "lora",
                        "linear": int(rank),
                        "linear_alpha": int(rank),
                    },
                    "save": {
                        "dtype": "float16",
                        "save_every": max(250, int(steps) // 2),
                        "max_step_saves_to_keep": 2,
                    },
                    "datasets": [
                        {
                            "folder_path": str(dataset_dir),
                            "caption_ext": "txt",
                            "caption_dropout_rate": 0.05,
                            "resolution": res_list,
                        }
                    ],
                    "train": {
                        "batch_size": 1,
                        "steps": int(steps),
                        "gradient_accumulation_steps": 1,
                        "train_unet": True,
                        "train_text_encoder": False,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "optimizer": "adamw8bit",
                        "lr": float(learning_rate),
                        "disable_sampling": True,
                        "dtype": "bf16",
                    },
                    "model": {
                        "name_or_path": spec["name_or_path"],
                        "arch": spec["arch"],
                        "quantize": bool(spec["quantize"]),
                    },
                }
            ],
        },
    }


def build_musubi_dataset_toml(
    dataset_dir: Path,
    resolution: int = 768,
) -> str:
    """Generate a `kohya-ss/musubi-tuner` dataset TOML pointing at the materialized image+caption dir."""
    norm_dir = str(dataset_dir).replace("\\", "/")
    return (
        "[general]\n"
        f"resolution = [{int(resolution)}, {int(resolution)}]\n"
        "caption_extension = \".txt\"\n"
        "batch_size = 1\n"
        "enable_bucket = true\n"
        "bucket_no_upscale = false\n\n"
        "[[datasets]]\n"
        f"image_directory = \"{norm_dir}\"\n"
        "num_repeats = 4\n"
    )


_STEP_RE = re.compile(r"(?:step|steps?)\s*[:=]?\s*(\d+)\s*/\s*(\d+)|(\d+)/(\d+)\s*\[", re.IGNORECASE)
_LOSS_RE = re.compile(r"loss\s*[:=]\s*([0-9]*\.?[0-9]+(?:e[-+]?\d+)?)", re.IGNORECASE)


def _stream_subprocess(
    cmd: List[str],
    cwd: Path,
    total_steps: int,
    label_prefix: str,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    log_path: Optional[Path] = None,
) -> Tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    # Disable flaky HuggingFace Xet CAS transport on Windows so large base-model downloads resume cleanly over HTTP
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    hf_cache_root = Path(env.get("HF_HOME") or str(config.DATA_ROOT / "cache" / "huggingface"))
    if hf_cache_root.is_dir() and not env.get("HF_HOME"):
        env["HF_HOME"] = str(hf_cache_root)
    if not env.get("HF_TOKEN"):
        tok_path = hf_cache_root / "token"
        if tok_path.is_file():
            tok_val = tok_path.read_text(encoding="utf-8").strip()
            if tok_val:
                env["HF_TOKEN"] = tok_val
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    tail_lines: List[str] = []
    log_f = log_path.open("w", encoding="utf-8") if log_path else None
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if log_f:
                log_f.write(line)
                log_f.flush()
            clean = line.strip()
            if clean:
                tail_lines.append(clean)
                if len(tail_lines) > 40:
                    tail_lines.pop(0)
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except Exception:
                    proc.kill()
                raise InterruptedError("LoRA training stopped by user")

            m_step = _STEP_RE.search(clean)
            if m_step and progress_cb:
                cur_s = int(m_step.group(1) or m_step.group(3) or 0)
                tot_s = int(m_step.group(2) or m_step.group(4) or total_steps)
                m_loss = _LOSS_RE.search(clean)
                loss_part = f" · loss={m_loss.group(1)}" if m_loss else ""
                progress_cb(
                    min(cur_s, max(tot_s, 1)),
                    max(tot_s, 1),
                    f"{label_prefix} {cur_s}/{tot_s}{loss_part}",
                )
        rc = proc.wait()
        return rc, "\n".join(tail_lines[-15:])
    finally:
        if log_f:
            log_f.close()


def _find_latest_safetensors(search_dir: Path) -> Optional[Path]:
    cands = sorted(
        (p for p in search_dir.rglob("*.safetensors") if p.is_file() and p.stat().st_size > 1024),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return cands[0] if cands else None


def run_lora_training(
    job_dir: Path,
    dataset_info: Dict[str, Any],
    target_model: str = "flux2_dev",
    steps: int = 1000,
    rank: int = 16,
    learning_rate: float = 1e-4,
    resolution: int = 1024,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    owner_user_id: Optional[str] = None,
    *,
    local_only: bool = False,
) -> Dict[str, Any]:
    """
    Execute an isolated LoRA training job (`ai-toolkit` for FLUX.2/Qwen or `musubi-tuner`
    for LTX-2.3/Wan 2.2) locally or via `videepo-gpu-agent`, install the `.safetensors`
    into ComfyUI's `models/loras/users/<uid>/` (or `videepo/` for shared/admin), and return metadata.
    """
    if not local_only and gpu_agent_client.is_configured():
        return gpu_agent_client.run_remote_lora_training_sync(
            dataset_info=dataset_info,
            target_model=target_model,
            steps=steps,
            rank=rank,
            learning_rate=learning_rate,
            resolution=resolution,
            owner_user_id=str(owner_user_id or "usr_admin"),
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    status = get_trainer_status(local_only=True)
    slug = dataset_info["slug"]
    trigger = dataset_info["trigger"]
    dataset_dir = Path(dataset_info["dataset_dir"])
    out_dir = job_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = job_dir / "train.log"
    run_name = f"vdp_{slug}_{target_model}"

    if target_model in IMAGE_LORA_MODELS:
        at = status["ai_toolkit"]
        if not at["installed"] or not at["python"]:
            raise RuntimeError(
                f"ostris/ai-toolkit not ready at {at['dir']}. "
                f"Run scripts\\setup-lora-trainers.ps1 to install it."
            )
        cfg = build_ai_toolkit_config(
            run_name=run_name,
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            target_model=target_model,
            trigger_word=trigger,
            steps=steps,
            rank=rank,
            learning_rate=learning_rate,
            resolution=resolution,
        )
        cfg_path = job_dir / "ai_toolkit_config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        if progress_cb:
            progress_cb(0, steps, f"Starting ai-toolkit ({target_model}, rank={rank}, {steps} steps)...")
        rc, tail = _stream_subprocess(
            [str(at["python"]), str(Path(at["dir"]) / "run.py"), str(cfg_path)],
            cwd=Path(at["dir"]),
            total_steps=steps,
            label_prefix=f"Training {target_model} LoRA",
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            log_path=log_path,
        )
        if rc != 0:
            raise RuntimeError(f"ai-toolkit exited with code {rc}:\n{tail}")
    else:
        mt = status["musubi_tuner"]
        if not mt["installed"] or not mt["python"]:
            raise RuntimeError(
                f"kohya-ss/musubi-tuner not ready at {mt['dir']}. "
                f"Run scripts\\setup-lora-trainers.ps1 -InstallMusubi to install it."
            )
        toml_path = job_dir / "dataset.toml"
        toml_path.write_text(build_musubi_dataset_toml(dataset_dir, resolution=min(resolution, 768)), encoding="utf-8")
        train_script = (
            Path(mt["dir"]) / "wan_train_network.py"
            if (Path(mt["dir"]) / "wan_train_network.py").is_file()
            else Path(mt["dir"]) / "src" / "musubi_tuner" / "wan_train_network.py"
        )
        cmd = [
            str(mt["python"]),
            "-m",
            "accelerate.commands.launch",
            "--mixed_precision=bf16",
            str(train_script),
            f"--dataset_config={toml_path}",
            "--network_module=networks.lora_wan",
            f"--network_dim={int(rank)}",
            f"--network_alpha={max(4, int(rank) // 2)}",
            "--optimizer_type=AdamW8bit",
            f"--learning_rate={float(learning_rate)}",
            f"--max_train_steps={int(steps)}",
            f"--output_dir={out_dir}",
            f"--output_name={run_name}",
            "--bf16",
        ]
        if progress_cb:
            progress_cb(0, steps, f"Starting musubi-tuner ({target_model}, rank={rank}, {steps} steps)...")
        rc, tail = _stream_subprocess(
            cmd,
            cwd=Path(mt["dir"]),
            total_steps=steps,
            label_prefix=f"Training {target_model} LoRA",
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            log_path=log_path,
        )
        if rc != 0:
            raise RuntimeError(f"musubi-tuner exited with code {rc}:\n{tail}")

    artifact = _find_latest_safetensors(out_dir)
    if artifact is None:
        raise RuntimeError(f"Training finished but no .safetensors file was found in {out_dir}")

    # Install into ComfyUI models/loras/users/<uid>/<run_name>.safetensors for tenant users,
    # or models/loras/videepo/<run_name>.safetensors for shared/admin forms.
    clean_uid = "".join(ch for ch in str(owner_user_id or "") if ch.isalnum() or ch in ("_", "-"))
    if clean_uid and clean_uid != "usr_admin":
        sub_folder = f"users/{clean_uid}"
        dst_lora = config.DEFAULT_COMFY_LORAS_DIR / "users" / clean_uid / f"{run_name}.safetensors"
    else:
        sub_folder = "videepo"
        dst_lora = config.DEFAULT_COMFY_LORAS_DIR / "videepo" / f"{run_name}.safetensors"
    comfy_rel = f"{sub_folder}/{run_name}.safetensors"
    dst_lora.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(artifact, dst_lora)

    return {
        "target_model": target_model,
        "is_image_lora": target_model in IMAGE_LORA_MODELS,
        "lora_filename": comfy_rel,
        "installed_path": str(dst_lora),
        "source_artifact": str(artifact),
        "trigger": trigger,
        "log_path": str(log_path),
    }
