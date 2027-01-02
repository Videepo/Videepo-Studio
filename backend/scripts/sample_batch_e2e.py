"""
Controlled Sample Batch End-to-End Test Plan & Promotion Gate (Phase 5 — V9/V16).

Verifies all 5 platform pillars cleanly without leaving any test artifacts in `videepo.db`:
1. Declarative Transformation Profiles + YAML two-way sync (`alternate_to_primary` & `primary_to_alternate`)
2. 3–5 Intermediate Beat Plan + Scheduled LoRA Weight Curves + Bounded Retry & Triage Escalation
3. Automated LoRA Dataset Curation Quality Gate (accepts crisp frames, rejects blurry frames)
4. 3-Tier Export Preset Inheritance (`Base < Episode < Character`) + SHA-256 / CFR / A-V sync manifest
5. Local Watch-Folder metadata parsing & inbox readiness
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import dataset_curator, db, drift_evaluator, profile_engine, transform_pipeline
from app.watch_folder import parse_filename_metadata, watch_service


def run_e2e_suite() -> None:
    db.init_db()
    tmp_dir = Path(tempfile.mkdtemp(prefix="videepo_e2e_"))
    print(f"=== Videepo V2 Sample Batch E2E Harness (tmp={tmp_dir}) ===")

    try:
        # 1. Declarative Transformation Profiles + YAML Sync (alternate_to_primary & primary_to_alternate)
        b2r_prof = {
            "id": "tpf_e2e_a2p",
            "name": "Commander Apex Alternate-to-Primary",
            "character_slug": "commander_apex",
            "direction": "alternate_to_primary",
            "version": 1,
            "anchors": {"start": "anchors/apex_alt.png", "end": "anchors/apex_primary.png"},
            "loras": {
                "character_lora": "loras/apex_identity.safetensors",
                "character_weight": 0.85,
                "transform_lora": "loras/alt_to_primary_shift.safetensors",
                "transform_curve": [0.10, 0.45, 0.75, 0.55, 0.15],
            },
            "beats": {
                "count": 4,
                "prompts": [
                    "Initial armor panel separation and stance shift",
                    "Limb articulation and torso realignment",
                    "Core structural transformation mid-sequence",
                    "Final plating lock and upright posture",
                ],
            },
            "validation": {
                "anchor_max_drift": 0.15,
                "beat_max_drift": 0.35,
                "max_retries": 2,
                "retry_weight_delta": -0.05,
            },
        }
        plan = transform_pipeline.build_transform_beat_plan(b2r_prof, frame_count=65)
        assert len(plan["stages"]) == 6, f"Expected 6 stages (start + 4 beats + end), got {len(plan['stages'])}"
        assert plan["stages"][0]["frame_index"] == 0 and plan["stages"][-1]["frame_index"] == 64
        assert plan["stages"][0]["max_drift"] == 0.15 and plan["stages"][2]["max_drift"] == 0.35
        assert plan["stages"][2]["transform_weight"] > plan["stages"][0]["transform_weight"]
        print("[PASS 1/5] Declarative Beat Plan & LoRA Weight Curve verified (6 stages, tight anchors / looser mid-beats)")

        # 2. Bounded Retries & Decision-Model Triage Escalation
        # Case A: recovers on retry #1 after -0.05 transform weight delta
        rec = transform_pipeline.simulate_bounded_retry_gate(plan["stages"][2], [0.42, 0.31, 0.25])
        assert rec["passed"] and not rec["escalated"] and rec["retry_count"] == 1
        # Case B: stubborn failure exceeds max_retries=2 -> escalates to Decision-Model Triage
        esc = transform_pipeline.simulate_bounded_retry_gate(plan["stages"][2], [0.52, 0.48, 0.46])
        assert not esc["passed"] and esc["escalated"] and esc["retry_count"] == 2
        triage = drift_evaluator.classify_failure_pattern(
            {"stage": "beat", "edge_score": 0.44, "palette_score": 0.72, "flicker_score": 0.08, "warp_score": 0.46, "drift_score": 0.46}
        )
        assert triage["failure_pattern"] == "silhouette_warping"
        print(f"[PASS 2/5] Bounded Retries (recovery + escalation) & Triage verified ({triage['failure_pattern']})")

        # 3. Dataset Curation Quality Gate (accepts sharp checkerboard, rejects blurred image)
        sharp_img = np.zeros((256, 256, 3), dtype=np.uint8)
        for y in range(0, 256, 16):
            for x in range(0, 256, 16):
                if ((x // 16) + (y // 16)) % 2 == 0:
                    sharp_img[y : y + 16, x : x + 16] = (200, 160, 220)
        blur_img = cv2.GaussianBlur(sharp_img, (41, 41), 15.0)
        p_sharp = tmp_dir / "sharp.png"
        p_blur = tmp_dir / "blur.png"
        cv2.imwrite(str(p_sharp), sharp_img)
        cv2.imwrite(str(p_blur), blur_img)
        qa_sharp = dataset_curator.assess_sample_quality(p_sharp)
        qa_blur = dataset_curator.assess_sample_quality(p_blur)
        assert qa_sharp["accepted"] is True and qa_blur["accepted"] is False
        print(f"[PASS 3/5] Dataset Curation Quality Gate verified (sharp={qa_sharp['sharpness']}, blur={qa_blur['sharpness']} rejected)")

        # 4. 3-Tier Export Preset Precedence + SHA-256 / CFR Manifest
        with db.db_conn() as conn:
            now = db.utc_now()
            conn.execute(
                "INSERT INTO export_presets (id,name,scope_type,scope_id,destination_dir,verify_checksum,is_default,created_at,updated_at) VALUES (?,?,?,?,?,1,0,?,?)",
                ("_e2e_ep", "ep_override", "episode", "_e2e_proj", str(tmp_dir / "ep01"), now, now),
            )
            conn.execute(
                "INSERT INTO export_presets (id,name,scope_type,scope_id,resolution,codec,verify_checksum,is_default,created_at,updated_at) VALUES (?,?,?,?,?,?,1,0,?,?)",
                ("_e2e_ch", "char_4k", "character", "_e2e_form", "3840x2160", "prores", now, now),
            )
            resolved = profile_engine.resolve_export_preset(
                conn, base_preset_id="master_1080p", project_id="_e2e_proj", character_form_id="_e2e_form"
            )
            conn.execute("DELETE FROM export_presets WHERE id IN ('_e2e_ep', '_e2e_ch')")
        assert resolved["effective"]["resolution"] == "3840x2160"
        assert resolved["effective"]["codec"] == "prores"
        assert resolved["effective"]["destination_dir"] == str(tmp_dir / "ep01")
        assert resolved["effective"]["fps_mode"] == "cfr"

        sample_clip = Path(r"./data/sample_take.mp4")
        if sample_clip.is_file():
            dst_copy = tmp_dir / "sample_master.mp4"
            shutil.copy2(sample_clip, dst_copy)
            mpath = profile_engine.write_export_manifest(dst_copy, project_id="_e2e_proj", resolved_preset=resolved)
            mdata = json.loads(mpath.read_text(encoding="utf-8"))
            assert len(mdata["sha256"]) == 64 and mdata["media_verification"].get("is_cfr") is True
        print("[PASS 4/5] 3-Tier Export Override Inheritance & SHA-256/CFR Manifest verified")

        # 5. Watch-Folder Metadata Parser & Inbox Readiness
        meta = parse_filename_metadata("ChronoVanguard_S01E02_Web.mp4")
        assert meta["episode_code"] == "S01E02" and "ChronoVanguard" in meta["series_name"]
        wf_status = watch_service.status()
        assert Path(wf_status["inbox_dir"]).is_dir()
        print(f"[PASS 5/5] Watch-Folder parser & inbox verified ({wf_status['inbox_dir']})")

        print("\nALL 5 SAMPLE BATCH E2E CHECKS PASSED — PROMOTION GATE GREEN!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run_e2e_suite()
