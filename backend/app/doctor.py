"""
Videepo Studio GPU Setup & Environment Doctor CLI.

Usage:
  python -m app.doctor                                  # Human-readable 10-gate health report
  python -m app.doctor --json                           # Structured JSON report
  python -m app.doctor --setup                          # Generate .env + tier-tuned ComfyUI/Vision/Node scripts
  python -m app.doctor --install-blender                # Opt-in SHA-256 verified portable Blender 4.3.2 LTS
  python -m app.doctor --download-models [--required-only] [--yes]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import config, gpu_bootstrap


_STATUS_BADGE = {
    "pass": "[PASS]",
    "warn": "[WARN]",
    "fail": "[FAIL]",
}


def _print_report(report: dict) -> None:
    hw = report["hardware_tier"]
    s = report["summary"]
    print("=" * 72)
    print(f"Videepo Studio GPU Doctor  ({report['os']})")
    print(f"Detected Hardware : {hw['detected_gpu_name']} ({hw['detected_vram_gb']} GB VRAM)")
    print(f"Resolved Tier     : {hw['label']}  [{hw['strategy']}]")
    print(f"Summary           : {s['pass']} PASS · {s['warn']} WARN · {s['fail']} FAIL")
    print("=" * 72)
    for chk in report["checks"]:
        badge = _STATUS_BADGE.get(chk["status"], "[INFO]")
        print(f"{badge} {chk['title']}: {chk['detail']}")
        if chk.get("fix"):
            print(f"       -> Fix: {chk['fix']}")
    if report.get("next_commands"):
        print("-" * 72)
        print("Recommended Next Steps:")
        for i, cmd in enumerate(report["next_commands"], 1):
            print(f"  {i}. {cmd}")
    print("=" * 72)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Videepo Studio Tier-Aware GPU Setup & Doctor CLI")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON diagnostics report")
    parser.add_argument("--tier", default="auto", choices=["auto", "tier_s", "tier_a", "tier_b", "tier_c"], help="Override detected VRAM tier")
    parser.add_argument("--comfy-url", default=None, help="Override ComfyUI URL")
    parser.add_argument("--comfy-root", default=None, help="Path to ComfyUI directory")
    parser.add_argument("--vision-url", default=None, help="Override Vision VLM URL")
    parser.add_argument("--setup", action="store_true", help="Generate portable .env and tier-tuned scripts in data/generated/")
    parser.add_argument("--install-blender", action="store_true", help="Opt-in download & SHA-256 verify portable Blender 4.3.2 LTS")
    parser.add_argument("--download-models", action="store_true", help="Opt-in download missing Hugging Face weights for detected tier")
    parser.add_argument("--required-only", action="store_true", help="With --download-models, fetch only required core checkpoints")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt for --download-models")
    args = parser.parse_args(argv)

    comfy_root = Path(args.comfy_root).resolve() if args.comfy_root else config.COMFY_ROOT
    report = gpu_bootstrap.run_doctor_sync(
        comfy_url=args.comfy_url,
        vision_url=args.vision_url,
        tier_override=args.tier,
        comfy_root=comfy_root,
    )

    if args.setup:
        artifacts = gpu_bootstrap.generate_tier_artifacts(
            tier=report["tier"],
            comfy_root=comfy_root,
            comfy_url=args.comfy_url or config.DEFAULT_COMFY_URL,
            vision_url=args.vision_url or config.DEFAULT_VISION_URL,
            write_dotenv=True,
        )
        if not args.json:
            print(f"\nGenerated tier-tuned setup files for {report['blueprint']['label']}:")
            for k, p in artifacts.items():
                print(f"  - {k}: {p}")

    if args.install_blender:
        res_b = gpu_bootstrap.install_portable_blender_sync(
            tools_dir=config.TOOLS_DIR,
            log_cb=(None if args.json else print),
        )
        if not args.json:
            print(f"Portable Blender ready: {res_b.get('path')} (v{res_b.get('version')})")

    if args.download_models:
        preview = gpu_bootstrap.download_tier_models_sync(
            tier=report["tier"],
            comfy_root=comfy_root,
            required_only=bool(args.required_only),
            dry_run=True,
        )
        if preview["pending_count"] == 0:
            if not args.json:
                print(f"All selected {preview['tier']} model checkpoints are already present ({len(preview['skipped'])} found).")
        else:
            if not args.json:
                print(f"\nTier {preview['tier']} Download Plan ({preview['pending_count']} files, ~{preview['pending_gb']} GB; {preview['free_gb']} GB free):")
                for item in preview["pending"]:
                    print(f"  - {item['subfolder']}/{item['filename']} (~{item['size_gb']} GB) [{item['license_family']}]")
                print("Notice: Third-party model weights remain governed by their upstream licenses (see THIRD_PARTY_MODELS.md).")
            confirmed = bool(args.yes)
            if not confirmed:
                if not sys.stdin.isatty():
                    print("Refusing non-interactive download without --yes.", file=sys.stderr)
                    return 2
                ans = input("Proceed with download? [y/N]: ").strip().lower()
                confirmed = ans in ("y", "yes")
            if confirmed:
                dl_res = gpu_bootstrap.download_tier_models_sync(
                    tier=report["tier"],
                    comfy_root=comfy_root,
                    required_only=bool(args.required_only),
                    dry_run=False,
                    log_cb=(None if args.json else print),
                )
                if not args.json:
                    print(f"Downloaded: {len(dl_res['downloaded'])}, Skipped: {len(dl_res['skipped'])}, Errors: {len(dl_res['errors'])}")
                if dl_res["errors"]:
                    for e in dl_res["errors"]:
                        print(f"  ERROR {e['filename']}: {e['error']}", file=sys.stderr)
                    return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)

    return 0 if report["summary"]["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
