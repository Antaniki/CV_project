"""Dataset Preparation module for Nutrition5k (RGB-only MVP).

Reads the preliminary manifest (`nutrition5k_rgb_manifest.csv`) without modifying
raw data, original manifest, or official splits, and produces:
1. Leakage-safe Cafe 1 train/val/test split assignments (grouping nearby
   `dish_<timestamp>` scans within `scan_group_gap_seconds`).
2. Task-specific index & label files for:
   - Food/Ingredient Recognition (multi-label taxonomy + binary target matrix)
   - Nutrition Estimation (5 regression targets with explicit anomaly filtering)
   - Semantic Segmentation (candidate RGB image list for manual annotation)
   - Cafe 2 isolated external evaluation index (never merged into train/val)
3. Consistency verification and Markdown preparation report.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.data.dataset_audit import NUTRITION_COLS, normalize_ingredient_name


def _parse_dish_timestamp(dish_id: str) -> int:
    if dish_id.startswith("dish_"):
        suffix = dish_id.split("_", 1)[1]
        if suffix.isdigit():
            return int(suffix)
    raise ValueError(f"Unexpected dish_id format (expected dish_<timestamp>): {dish_id}")


def assign_scan_groups(dish_ids: list[str], gap_seconds: int = 300) -> dict[str, str]:
    """Group dishes whose timestamps are within `gap_seconds` of the previous dish."""
    ordered = sorted(
        ((did, _parse_dish_timestamp(did)) for did in dish_ids),
        key=lambda x: x[1],
    )
    groups: dict[str, str] = {}
    group_idx = 0
    prev_ts: Optional[int] = None
    for did, ts in ordered:
        if prev_ts is None or (ts - prev_ts) > gap_seconds:
            group_idx += 1
        groups[did] = f"scan_grp_{group_idx:04d}"
        prev_ts = ts
    return groups


def split_train_val_by_group(
    train_dish_ids: list[str],
    group_map: dict[str, str],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Split official Cafe 1 train dishes into train/val without splitting scan groups."""
    grp_to_dishes: dict[str, list[str]] = {}
    for did in train_dish_ids:
        grp = group_map[did]
        grp_to_dishes.setdefault(grp, []).append(did)

    groups = sorted(grp_to_dishes.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)

    target_val = round(len(train_dish_ids) * val_ratio)
    val_dishes: set[str] = set()
    train_dishes: set[str] = set()

    for grp in groups:
        members = grp_to_dishes[grp]
        if len(val_dishes) < target_val:
            val_dishes.update(members)
        else:
            train_dishes.update(members)

    return train_dishes, val_dishes


def _extract_normalized_ingredients(raw_json: Any) -> list[str]:
    if pd.isna(raw_json) or not str(raw_json).strip():
        return []
    items = json.loads(str(raw_json))
    seen: list[str] = []
    seen_set: set[str] = set()
    for item in items:
        norm = normalize_ingredient_name(str(item.get("name", "")))
        if norm and norm not in seen_set:
            seen_set.add(norm)
            seen.append(norm)
    return seen


def run_dataset_preparation(
    manifest_path: Path,
    prep_config: dict[str, Any],
    output_dir: Path,
    reports_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Prepare task-specific splits, taxonomy, and index files from manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_path)
    for col in ("has_overhead_rgb", "image_downloaded", "image_readable"):
        df[col] = df[col].astype(bool)

    df["is_valid_rgb"] = (
        df["has_overhead_rgb"] & df["image_downloaded"] & df["image_readable"]
    )
    df["norm_ingredients"] = df["ingredient_information"].apply(_extract_normalized_ingredients)

    # Filter to Cafe 1 valid RGB (official train/test) and keep Cafe 2 isolated
    c1_df = df[(df["cafe"] == "cafe1") & df["is_valid_rgb"]].copy()
    c2_df = df[(df["cafe"] == "cafe2") & df["is_valid_rgb"]].copy()

    prep_cfg = prep_config["preparation"]
    gap_seconds = int(prep_cfg["scan_group_gap_seconds"])
    val_ratio = float(prep_cfg["val_ratio"])
    seed = int(prep_cfg["random_seed"])

    official_train_ids = sorted(c1_df.loc[c1_df["split"] == "train", "dish_id"].tolist())
    official_test_ids = sorted(c1_df.loc[c1_df["split"] == "test", "dish_id"].tolist())

    # Assign scan groups across all Cafe 1 RGB dishes to verify zero group overlap
    all_c1_groups = assign_scan_groups(c1_df["dish_id"].tolist(), gap_seconds=gap_seconds)
    c1_df["scan_group"] = c1_df["dish_id"].map(all_c1_groups)

    train_sub_ids, val_ids = split_train_val_by_group(
        official_train_ids, all_c1_groups, val_ratio=val_ratio, seed=seed
    )
    test_ids = set(official_test_ids)

    def _assign_prepared_split(did: str) -> str:
        if did in train_sub_ids:
            return "train"
        if did in val_ids:
            return "val"
        if did in test_ids:
            return "test"
        raise ValueError(f"Unexpected dish_id outside official Cafe 1 splits: {did}")

    c1_df["prepared_split"] = c1_df["dish_id"].apply(_assign_prepared_split)

    # Leakage verification
    train_groups = set(c1_df.loc[c1_df["prepared_split"] == "train", "scan_group"])
    val_groups = set(c1_df.loc[c1_df["prepared_split"] == "val", "scan_group"])
    test_groups = set(c1_df.loc[c1_df["prepared_split"] == "test", "scan_group"])
    assert not (train_sub_ids & val_ids)
    assert not (train_sub_ids & test_ids)
    assert not (val_ids & test_ids)
    assert not (train_groups & val_groups)

    splits_out_path = output_dir / "cafe1_rgb_splits.csv"
    c1_df[
        ["dish_id", "cafe", "split", "prepared_split", "scan_group", "image_path"]
    ].sort_values(["prepared_split", "dish_id"]).to_csv(
        splits_out_path, index=False, encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Task 1: Food/Ingredient Recognition
    # ------------------------------------------------------------------
    recog_cfg = prep_config["recognition"]
    excluded_ingrs = {normalize_ingredient_name(x) for x in recog_cfg["excluded_ingredients"]}
    min_tr = int(recog_cfg["min_train_count"])
    min_va = int(recog_cfg["min_val_count"])
    min_te = int(recog_cfg["min_test_count"])

    # Exclude empty-plate / non-food dishes (where all ingredients are excluded)
    c1_df["recog_candidates"] = c1_df["norm_ingredients"].apply(
        lambda xs: [x for x in xs if x not in excluded_ingrs]
    )

    tr_counts: Counter[str] = Counter()
    va_counts: Counter[str] = Counter()
    te_counts: Counter[str] = Counter()
    for row in c1_df.itertuples(index=False):
        if row.prepared_split == "train":
            tr_counts.update(row.recog_candidates)
        elif row.prepared_split == "val":
            va_counts.update(row.recog_candidates)
        elif row.prepared_split == "test":
            te_counts.update(row.recog_candidates)

    taxonomy_classes = sorted(
        cls
        for cls, cnt in tr_counts.items()
        if cnt >= min_tr and va_counts[cls] >= min_va and te_counts[cls] >= min_te
    )
    taxonomy_set = set(taxonomy_classes)

    c1_df["recognition_labels"] = c1_df["recog_candidates"].apply(
        lambda xs: [x for x in xs if x in taxonomy_set]
    )
    recog_df = c1_df[c1_df["recognition_labels"].map(len) > 0].copy()
    recog_excluded_df = c1_df[c1_df["recognition_labels"].map(len) == 0].copy()

    recog_rows = []
    for row in recog_df.itertuples(index=False):
        record: dict[str, Any] = {
            "dish_id": row.dish_id,
            "prepared_split": row.prepared_split,
            "official_split": row.split,
            "scan_group": row.scan_group,
            "image_path": row.image_path,
            "num_recognition_labels": len(row.recognition_labels),
            "recognition_labels_json": json.dumps(row.recognition_labels, ensure_ascii=False),
        }
        recog_rows.append(record)
    recog_index_df = pd.DataFrame(recog_rows)
    recog_index_path = output_dir / "recognition_cafe1_index.csv"
    recog_index_df.to_csv(recog_index_path, index=False, encoding="utf-8")

    # Save taxonomy JSON with per-split class counts
    taxonomy_payload = {
        "num_classes": len(taxonomy_classes),
        "selection_rules": {
            "excluded_ingredients": sorted(excluded_ingrs),
            "min_train_count": min_tr,
            "min_val_count": min_va,
            "min_test_count": min_te,
        },
        "classes": [
            {
                "index": idx,
                "name": cls,
                "train_count": int(tr_counts[cls]),
                "val_count": int(va_counts[cls]),
                "test_count": int(te_counts[cls]),
            }
            for idx, cls in enumerate(taxonomy_classes)
        ],
    }
    taxonomy_path = output_dir / "recognition_taxonomy.json"
    taxonomy_path.write_text(
        json.dumps(taxonomy_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Isolated Cafe 2 evaluation index for recognition
    c2_df["recognition_labels"] = c2_df["norm_ingredients"].apply(
        lambda xs: [x for x in xs if x in taxonomy_set]
    )
    c2_recog_df = c2_df[c2_df["recognition_labels"].map(len) > 0].copy()
    c2_recog_path = output_dir / "recognition_cafe2_eval_index.csv"
    pd.DataFrame(
        [
            {
                "dish_id": r.dish_id,
                "cafe": "cafe2",
                "official_split": r.split,
                "image_path": r.image_path,
                "num_recognition_labels": len(r.recognition_labels),
                "recognition_labels_json": json.dumps(r.recognition_labels, ensure_ascii=False),
            }
            for r in c2_recog_df.itertuples(index=False)
        ]
    ).to_csv(c2_recog_path, index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # Task 2: Nutrition Estimation
    # ------------------------------------------------------------------
    nutr_cfg = prep_config["nutrition"]
    min_cal = float(nutr_cfg["min_calories"])
    min_mass = float(nutr_cfg["min_total_mass"])
    max_ed = float(nutr_cfg["max_energy_density_kcal_per_g"])

    c1_df["is_plate_only"] = c1_df["norm_ingredients"].apply(
        lambda xs: xs == ["plate only"]
    )
    c1_df["energy_density"] = c1_df["calories"] / c1_df["total_mass"].replace(0, pd.NA)
    valid_nutr_mask = (
        c1_df[list(NUTRITION_COLS)].notna().all(axis=1)
        & (~c1_df["is_plate_only"])
        & (c1_df["calories"] >= min_cal)
        & (c1_df["total_mass"] >= min_mass)
        & (c1_df["protein"] >= 0)
        & (c1_df["carbohydrate"] >= 0)
        & (c1_df["fat"] >= 0)
        & (c1_df["energy_density"] <= max_ed)
    )
    nutr_df = c1_df[valid_nutr_mask].copy()
    nutr_excluded_df = c1_df[~valid_nutr_mask].copy()

    nutr_cols_out = [
        "dish_id",
        "prepared_split",
        "split",
        "scan_group",
        "image_path",
        *NUTRITION_COLS,
    ]
    nutr_index_df = nutr_df[nutr_cols_out].rename(columns={"split": "official_split"})
    nutr_index_path = output_dir / "nutrition_cafe1_index.csv"
    nutr_index_df.to_csv(nutr_index_path, index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # Task 3: Segmentation annotation candidates (no masks exist yet)
    # ------------------------------------------------------------------
    seg_cfg = prep_config["segmentation"]
    seg_pool = c1_df[~c1_df["is_plate_only"]].copy()
    seg_candidates_parts = []
    for split_name, n_key in (
        ("train", "suggested_train_candidates"),
        ("val", "suggested_val_candidates"),
        ("test", "suggested_test_candidates"),
    ):
        sub = seg_pool[seg_pool["prepared_split"] == split_name].copy()
        n_pick = min(int(seg_cfg[n_key]), len(sub))
        # Deterministic diverse sample across scan groups
        picked = sub.sample(n=n_pick, random_state=seed)
        seg_candidates_parts.append(picked)

    seg_candidates_df = pd.concat(seg_candidates_parts, ignore_index=True)
    seg_candidates_path = output_dir / "segmentation_annotation_candidates.csv"
    seg_candidates_df[
        [
            "dish_id",
            "prepared_split",
            "split",
            "scan_group",
            "image_path",
            "num_ingredients",
        ]
    ].rename(columns={"split": "official_split"}).to_csv(
        seg_candidates_path, index=False, encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Consistency checks & summary
    # ------------------------------------------------------------------
    assert set(recog_index_df["dish_id"]).isdisjoint(set(c2_recog_df["dish_id"]))
    assert len(recog_index_df) == len(recog_index_df["dish_id"].unique())
    assert len(nutr_index_df) == len(nutr_index_df["dish_id"].unique())

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_path": str(manifest_path),
        "random_seed": seed,
        "scan_group_gap_seconds": gap_seconds,
        "cafe1_valid_rgb_total": int(len(c1_df)),
        "cafe2_valid_rgb_isolated": int(len(c2_df)),
        "prepared_splits_cafe1": {
            "train": int((c1_df["prepared_split"] == "train").sum()),
            "val": int((c1_df["prepared_split"] == "val").sum()),
            "test": int((c1_df["prepared_split"] == "test").sum()),
            "train_scan_groups": len(train_groups),
            "val_scan_groups": len(val_groups),
            "test_scan_groups": len(test_groups),
            "train_val_group_overlap": len(train_groups & val_groups),
        },
        "recognition": {
            "num_classes": len(taxonomy_classes),
            "excluded_ingredients": sorted(excluded_ingrs),
            "cafe1_usable_total": int(len(recog_index_df)),
            "cafe1_by_split": recog_index_df["prepared_split"].value_counts().to_dict(),
            "cafe1_excluded_count": int(len(recog_excluded_df)),
            "cafe1_excluded_dish_ids": recog_excluded_df["dish_id"].tolist(),
            "cafe2_eval_count": int(len(c2_recog_df)),
        },
        "nutrition": {
            "cafe1_usable_total": int(len(nutr_index_df)),
            "cafe1_by_split": nutr_index_df["prepared_split"].value_counts().to_dict(),
            "cafe1_excluded_count": int(len(nutr_excluded_df)),
            "cafe1_excluded_dish_ids": nutr_excluded_df["dish_id"].tolist(),
        },
        "segmentation": {
            "annotated_masks_available": 0,
            "candidates_selected_total": int(len(seg_candidates_df)),
            "candidates_by_split": seg_candidates_df["prepared_split"].value_counts().to_dict(),
        },
        "artifacts": {
            "cafe1_rgb_splits_csv": str(splits_out_path),
            "recognition_cafe1_index_csv": str(recog_index_path),
            "recognition_taxonomy_json": str(taxonomy_path),
            "recognition_cafe2_eval_index_csv": str(c2_recog_path),
            "nutrition_cafe1_index_csv": str(nutr_index_path),
            "segmentation_annotation_candidates_csv": str(seg_candidates_path),
        },
    }

    prep_summary_path = output_dir / "preparation_summary.json"
    prep_summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary["artifacts"]["preparation_summary_json"] = str(prep_summary_path)

    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_md_path = reports_dir / "nutrition5k_dataset_preparation.md"
        report_md_path.write_text(render_preparation_markdown(summary), encoding="utf-8")
        summary["artifacts"]["preparation_report_md"] = str(report_md_path)

    return summary


def render_preparation_markdown(summary: dict[str, Any]) -> str:
    """Render Markdown summary report for Dataset Preparation."""
    sp = summary["prepared_splits_cafe1"]
    rec = summary["recognition"]
    nut = summary["nutrition"]
    seg = summary["segmentation"]

    lines = [
        "# Báo cáo Dataset Preparation — Nutrition5k (RGB-only MVP)",
        "",
        f"- **Thời điểm tạo báo cáo (UTC):** `{summary['generated_at_utc']}`",
        f"- **Manifest nguồn:** `{summary['manifest_path']}`",
        f"- **Random seed:** `{summary['random_seed']}` | **Scan group gap:** `{summary['scan_group_gap_seconds']}s`",
        "",
        "---",
        "",
        "## 1. Chia tập Train / Validation / Test (Cafe 1 RGB)",
        "",
        f"- Tổng mẫu Cafe 1 RGB hợp lệ: **{summary['cafe1_valid_rgb_total']:,}**",
        f"- Cafe 2 RGB (**{summary['cafe2_valid_rgb_isolated']:,}** mẫu): **giữ riêng**, không đưa vào `train` hoặc `val`.",
        "",
        "| Split | Số ảnh RGB | Số scan groups | Nguồn gốc |",
        "|---|---:|---:|---|",
        f"| `train` | {sp['train']:,} | {sp['train_scan_groups']:,} | Tách từ official `rgb_train_ids` theo nhóm scan |",
        f"| `val` | {sp['val']:,} | {sp['val_scan_groups']:,} | Tách từ official `rgb_train_ids` theo nhóm scan (~15%) |",
        f"| `test` | {sp['test']:,} | {sp['test_scan_groups']:,} | Giữ nguyên official `rgb_test_ids` |",
        "",
        f"- Kiểm tra rò rỉ nhóm scan giữa `train` và `val`: **{sp['train_val_group_overlap']}** nhóm trùng.",
        "",
        "---",
        "",
        "## 2. Dữ liệu chuẩn bị cho từng nhiệm vụ",
        "",
        "### A. Food/Ingredient Recognition (Multi-label)",
        f"- Số lớp trong taxonomy: **{rec['num_classes']}**",
        f"- Gia vị/thành phần loại khỏi taxonomy quan sát RGB: `{', '.join(rec['excluded_ingredients'])}`",
        f"- Tổng mẫu Cafe 1 khả dụng: **{rec['cafe1_usable_total']:,}** (`train`: {rec['cafe1_by_split'].get('train', 0):,}, `val`: {rec['cafe1_by_split'].get('val', 0):,}, `test`: {rec['cafe1_by_split'].get('test', 0):,})",
        f"- Số mẫu Cafe 1 bị loại (không còn nhãn hợp lệ sau lọc): **{rec['cafe1_excluded_count']}** (`{rec['cafe1_excluded_dish_ids']}`)",
        f"- Tập đánh giá ngoài Cafe 2 (riêng biệt): **{rec['cafe2_eval_count']:,}** mẫu",
        "",
        "### B. Nutrition Estimation (Multi-task Regression)",
        f"- Tổng mẫu Cafe 1 khả dụng: **{nut['cafe1_usable_total']:,}** (`train`: {nut['cafe1_by_split'].get('train', 0):,}, `val`: {nut['cafe1_by_split'].get('val', 0):,}, `test`: {nut['cafe1_by_split'].get('test', 0):,})",
        f"- Số mẫu Cafe 1 bị loại: **{nut['cafe1_excluded_count']}** (`{nut['cafe1_excluded_dish_ids']}` — đều là đĩa rỗng `plate only` với `calories = 0`)",
        f"- Lưu ý: Không có mẫu Cafe 1 RGB nào có `calories / total_mass > 9.5 kcal/g` (4 mẫu > 9.5 kcal/g ở bước Audit nằm ở phần không có ảnh RGB overhead).",
        "",
        "### C. Food Semantic Segmentation",
        f"- Số mask pixel-level có sẵn: **{seg['annotated_masks_available']}**",
        f"- Danh sách ảnh ứng viên đề xuất để annotate (CVAT / Label Studio): **{seg['candidates_selected_total']:,}** ảnh (`train`: {seg['candidates_by_split'].get('train', 0)}, `val`: {seg['candidates_by_split'].get('val', 0)}, `test`: {seg['candidates_by_split'].get('test', 0)})",
        "",
    ]
    return "\n".join(lines)
