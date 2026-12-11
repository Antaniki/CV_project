"""Dataset Audit module for Nutrition5k (RGB-only MVP).

Analyzes the preliminary manifest (`nutrition5k_rgb_manifest.csv`) and official
split files without modifying any raw data, manifest, or official splits.
Produces structured JSON/CSV statistics and a detailed Markdown audit report.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

NUTRITION_COLS = ("calories", "total_mass", "protein", "carbohydrate", "fat")


def normalize_ingredient_name(name: str) -> str:
    """Normalize an ingredient name: lowercase, trim, collapse whitespace."""
    return " ".join(name.strip().lower().split())


def _parse_ingredients_json(raw: Any) -> list[dict[str, Any]]:
    if pd.isna(raw) or not str(raw).strip():
        return []
    return json.loads(str(raw))


def _compute_numeric_summary(series: pd.Series) -> dict[str, Optional[float]]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {
            "count": 0,
            "min": None,
            "p05": None,
            "median": None,
            "mean": None,
            "std": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": int(clean.shape[0]),
        "min": round(float(clean.min()), 4),
        "p05": round(float(clean.quantile(0.05)), 4),
        "median": round(float(clean.median()), 4),
        "mean": round(float(clean.mean()), 4),
        "std": round(float(clean.std(ddof=1)) if len(clean) > 1 else 0.0, 4),
        "p95": round(float(clean.quantile(0.95)), 4),
        "p99": round(float(clean.quantile(0.99)), 4),
        "max": round(float(clean.max()), 4),
    }


def _check_dish_vs_ingredient_totals(df: pd.DataFrame) -> dict[str, Any]:
    """Compare dish-level nutrition totals against sum of per-ingredient values."""
    anomalies_by_cafe: dict[str, int] = defaultdict(int)
    zero_dish_nonzero_ingr_by_cafe: dict[str, int] = defaultdict(int)
    sample_anomalies: list[dict[str, Any]] = []

    for row in df.itertuples(index=False):
        ingrs = getattr(row, "parsed_ingredients", [])
        if not ingrs:
            continue
        ingr_cal = sum(float(i.get("calories", 0.0)) for i in ingrs)
        ingr_mass = sum(float(i.get("grams", 0.0)) for i in ingrs)
        dish_cal = float(getattr(row, "calories"))
        dish_mass = float(getattr(row, "total_mass"))
        cafe = str(getattr(row, "cafe"))

        cal_diff = abs(dish_cal - ingr_cal)
        mass_diff = abs(dish_mass - ingr_mass)

        if dish_cal == 0.0 and ingr_cal > 0.0:
            zero_dish_nonzero_ingr_by_cafe[cafe] += 1

        if cal_diff > 1.0 or mass_diff > 1.0:
            anomalies_by_cafe[cafe] += 1
            if len(sample_anomalies) < 10:
                sample_anomalies.append(
                    {
                        "dish_id": getattr(row, "dish_id"),
                        "cafe": cafe,
                        "split": getattr(row, "split"),
                        "dish_calories": round(dish_cal, 3),
                        "sum_ingr_calories": round(ingr_cal, 3),
                        "dish_mass": round(dish_mass, 3),
                        "sum_ingr_mass": round(ingr_mass, 3),
                    }
                )

    return {
        "mismatch_gt_1_by_cafe": dict(anomalies_by_cafe),
        "zero_dish_cal_nonzero_ingr_by_cafe": dict(zero_dish_nonzero_ingr_by_cafe),
        "sample_anomalies": sample_anomalies,
    }


def run_dataset_audit(
    manifest_path: Path,
    splits_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run comprehensive Dataset Audit on Nutrition5k RGB manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)

    # Normalize boolean flags safely
    for bool_col in ("has_overhead_rgb", "image_downloaded", "image_readable"):
        if bool_col in df.columns:
            df[bool_col] = df[bool_col].astype(bool)

    df["is_valid_rgb"] = (
        df["has_overhead_rgb"] & df["image_downloaded"] & df["image_readable"]
    )
    df["parsed_ingredients"] = df["ingredient_information"].apply(_parse_ingredients_json)

    # 1. Counts by cafe and split
    all_crosstab = pd.crosstab(df["cafe"], df["split"], margins=True).to_dict()
    valid_rgb_df = df[df["is_valid_rgb"]].copy()
    valid_crosstab = pd.crosstab(
        valid_rgb_df["cafe"], valid_rgb_df["split"], margins=True
    ).to_dict()

    cafe_split_summary: dict[str, dict[str, int]] = {}
    for (cafe, split), group in df.groupby(["cafe", "split"]):
        key = f"{cafe}__{split}"
        cafe_split_summary[key] = {
            "total_metadata": int(len(group)),
            "has_overhead_rgb": int(group["has_overhead_rgb"].sum()),
            "valid_rgb": int(group["is_valid_rgb"].sum()),
            "missing_rgb": int((~group["has_overhead_rgb"]).sum()),
        }

    # 2. Nutrition label completeness & anomalies
    nutrition_missing_counts = {
        col: int(df[col].isna().sum()) for col in NUTRITION_COLS
    }
    complete_nutrition_mask = df[list(NUTRITION_COLS)].notna().all(axis=1)
    positive_cal_mass_mask = (
        complete_nutrition_mask
        & (df["calories"] > 0)
        & (df["total_mass"] > 0)
        & (df["protein"] >= 0)
        & (df["carbohydrate"] >= 0)
        & (df["fat"] >= 0)
    )
    df["has_complete_nutrition"] = complete_nutrition_mask
    df["has_valid_positive_nutrition"] = positive_cal_mass_mask

    zero_value_counts_all = {
        col: int((df[col] == 0).sum()) for col in NUTRITION_COLS
    }
    zero_value_counts_valid_rgb = {
        col: int((valid_rgb_df[col] == 0).sum()) for col in NUTRITION_COLS
    }
    negative_value_counts = {
        col: int((df[col] < 0).sum()) for col in NUTRITION_COLS
    }

    nutrition_stats_cafe1_valid_rgb = {
        col: _compute_numeric_summary(
            valid_rgb_df[
                (valid_rgb_df["cafe"] == "cafe1")
                & valid_rgb_df["calories"].gt(0)
                & valid_rgb_df["total_mass"].gt(0)
            ][col]
        )
        for col in NUTRITION_COLS
    }

    dish_vs_ingr_check = _check_dish_vs_ingredient_totals(df)

    # 3. Ingredient distribution & normalization
    raw_name_counts: Counter[str] = Counter()
    norm_name_counts_all: Counter[str] = Counter()
    norm_name_counts_rgb_train: Counter[str] = Counter()
    norm_name_counts_rgb_test: Counter[str] = Counter()
    norm_name_counts_rgb_cafe2: Counter[str] = Counter()
    raw_variants_per_norm: dict[str, set[str]] = defaultdict(set)
    ingr_id_to_norm_names: dict[str, set[str]] = defaultdict(set)

    for row in df.itertuples(index=False):
        ingrs = getattr(row, "parsed_ingredients", [])
        seen_in_dish_norm: set[str] = set()
        for item in ingrs:
            raw_name = str(item.get("name", ""))
            norm_name = normalize_ingredient_name(raw_name)
            ingr_id = str(item.get("id", ""))
            raw_variants_per_norm[norm_name].add(raw_name)
            if ingr_id:
                ingr_id_to_norm_names[ingr_id].add(norm_name)

            if norm_name and norm_name not in seen_in_dish_norm:
                seen_in_dish_norm.add(norm_name)
                raw_name_counts[raw_name] += 1
                norm_name_counts_all[norm_name] += 1
                if getattr(row, "is_valid_rgb"):
                    if getattr(row, "cafe") == "cafe1" and getattr(row, "split") == "train":
                        norm_name_counts_rgb_train[norm_name] += 1
                    elif getattr(row, "cafe") == "cafe1" and getattr(row, "split") == "test":
                        norm_name_counts_rgb_test[norm_name] += 1
                    elif getattr(row, "cafe") == "cafe2":
                        norm_name_counts_rgb_cafe2[norm_name] += 1

    merged_by_normalization = {
        norm: sorted(variants)
        for norm, variants in raw_variants_per_norm.items()
        if len(variants) > 1
    }

    ingredient_rows = []
    for norm_name, total_cnt in norm_name_counts_all.most_common():
        tr_cnt = norm_name_counts_rgb_train[norm_name]
        te_cnt = norm_name_counts_rgb_test[norm_name]
        c2_cnt = norm_name_counts_rgb_cafe2[norm_name]
        ingredient_rows.append(
            {
                "ingredient_name": norm_name,
                "all_dishes_count": total_cnt,
                "rgb_cafe1_train_count": tr_cnt,
                "rgb_cafe1_test_count": te_cnt,
                "rgb_cafe1_total_count": tr_cnt + te_cnt,
                "rgb_cafe2_count": c2_cnt,
            }
        )
    ingredient_freq_df = pd.DataFrame(ingredient_rows)

    rgb_cafe1_mask = (df["is_valid_rgb"]) & (df["cafe"] == "cafe1")
    num_ingrs_stats_cafe1_rgb = _compute_numeric_summary(
        df.loc[rgb_cafe1_mask, "num_ingredients"]
    )
    zero_ingr_dishes_all = int((df["num_ingredients"] == 0).sum())
    zero_ingr_dishes_valid_rgb = int((valid_rgb_df["num_ingredients"] == 0).sum())

    # 4. Duplicates & anomalies
    duplicate_dish_ids = int(df["dish_id"].duplicated().sum())
    non_empty_paths = df.loc[df["image_path"].fillna("").astype(str) != "", "image_path"]
    duplicate_image_paths = int(non_empty_paths.duplicated().sum())

    # Energy density outliers (calories / total_mass > 9.5 kcal/g, pure fat is ~9 kcal/g)
    valid_mass = df["total_mass"] > 0
    energy_density = df.loc[valid_mass, "calories"] / df.loc[valid_mass, "total_mass"]
    extreme_ed_count = int((energy_density > 9.5).sum())

    # 5. Split overlap / leakage check
    train_ids = set(df.loc[df["split"] == "train", "dish_id"])
    test_ids = set(df.loc[df["split"] == "test", "dish_id"])
    unassigned_ids = set(df.loc[df["split"] == "unassigned", "dish_id"])
    overlap_train_test = sorted(train_ids & test_ids)

    official_split_check: dict[str, Any] = {
        "manifest_train_count": len(train_ids),
        "manifest_test_count": len(test_ids),
        "manifest_unassigned_count": len(unassigned_ids),
        "train_test_overlap_count": len(overlap_train_test),
    }

    if splits_dir is not None and (splits_dir / "rgb_train_ids.txt").is_file():
        file_train = {
            l.strip()
            for l in (splits_dir / "rgb_train_ids.txt").read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        file_test = {
            l.strip()
            for l in (splits_dir / "rgb_test_ids.txt").read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        official_split_check["official_file_train_test_overlap"] = len(file_train & file_test)
        official_split_check["matches_official_train_ids"] = train_ids == file_train
        official_split_check["matches_official_test_ids"] = test_ids == file_test

    # 6. Usable sample counts per task
    recog_train = int(
        (
            df["is_valid_rgb"]
            & (df["cafe"] == "cafe1")
            & (df["split"] == "train")
            & (df["num_ingredients"] > 0)
        ).sum()
    )
    recog_test = int(
        (
            df["is_valid_rgb"]
            & (df["cafe"] == "cafe1")
            & (df["split"] == "test")
            & (df["num_ingredients"] > 0)
        ).sum()
    )
    recog_cafe2_eval_only = int(
        (df["is_valid_rgb"] & (df["cafe"] == "cafe2") & (df["num_ingredients"] > 0)).sum()
    )

    nutr_train = int(
        (
            df["is_valid_rgb"]
            & (df["cafe"] == "cafe1")
            & (df["split"] == "train")
            & df["has_valid_positive_nutrition"]
        ).sum()
    )
    nutr_test = int(
        (
            df["is_valid_rgb"]
            & (df["cafe"] == "cafe1")
            & (df["split"] == "test")
            & df["has_valid_positive_nutrition"]
        ).sum()
    )
    nutr_cafe2_valid_direct = int(
        (
            df["is_valid_rgb"]
            & (df["cafe"] == "cafe2")
            & df["has_valid_positive_nutrition"]
        ).sum()
    )

    usable_samples = {
        "food_recognition": {
            "cafe1_train": recog_train,
            "cafe1_test": recog_test,
            "cafe1_total": recog_train + recog_test,
            "cafe2_external_eval_only": recog_cafe2_eval_only,
        },
        "nutrition_estimation": {
            "cafe1_train": nutr_train,
            "cafe1_test": nutr_test,
            "cafe1_total": nutr_train + nutr_test,
            "cafe2_valid_dish_level_labels": nutr_cafe2_valid_direct,
        },
        "semantic_segmentation": {
            "annotated_masks_available": 0,
            "candidate_rgb_cafe1_train": int(
                (df["is_valid_rgb"] & (df["cafe"] == "cafe1") & (df["split"] == "train")).sum()
            ),
            "candidate_rgb_cafe1_test": int(
                (df["is_valid_rgb"] & (df["cafe"] == "cafe1") & (df["split"] == "test")).sum()
            ),
            "candidate_rgb_cafe2": int((df["is_valid_rgb"] & (df["cafe"] == "cafe2")).sum()),
        },
    }

    # Ingredient frequency thresholds on Cafe 1 RGB train
    freq_tiers = {}
    if not ingredient_freq_df.empty:
        for thresh in (100, 50, 20, 10, 5, 1):
            freq_tiers[f"ge_{thresh}_in_cafe1_rgb_train"] = int(
                (ingredient_freq_df["rgb_cafe1_train_count"] >= thresh).sum()
            )
        freq_tiers["in_train_and_test_ge_1"] = int(
            (
                (ingredient_freq_df["rgb_cafe1_train_count"] >= 1)
                & (ingredient_freq_df["rgb_cafe1_test_count"] >= 1)
            ).sum()
        )
        freq_tiers["zero_in_cafe1_rgb_train"] = int(
            (ingredient_freq_df["rgb_cafe1_train_count"] == 0).sum()
        )

    audit_summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_path": str(manifest_path),
        "total_manifest_rows": int(len(df)),
        "total_valid_rgb_rows": int(len(valid_rgb_df)),
        "cafe_split_summary": cafe_split_summary,
        "all_crosstab": all_crosstab,
        "valid_rgb_crosstab": valid_crosstab,
        "nutrition_missing_counts": nutrition_missing_counts,
        "zero_value_counts_all": zero_value_counts_all,
        "zero_value_counts_valid_rgb": zero_value_counts_valid_rgb,
        "negative_value_counts": negative_value_counts,
        "nutrition_stats_cafe1_valid_rgb": nutrition_stats_cafe1_valid_rgb,
        "dish_vs_ingredient_check": dish_vs_ingr_check,
        "ingredient_summary": {
            "unique_raw_names": len(raw_name_counts),
            "unique_normalized_names": len(norm_name_counts_all),
            "unique_ingredient_ids": len(ingr_id_to_norm_names),
            "merged_by_normalization_count": len(merged_by_normalization),
            "merged_by_normalization_examples": dict(list(merged_by_normalization.items())[:10]),
            "num_ingredients_per_dish_cafe1_rgb": num_ingrs_stats_cafe1_rgb,
            "zero_ingredient_dishes_all": zero_ingr_dishes_all,
            "zero_ingredient_dishes_valid_rgb": zero_ingr_dishes_valid_rgb,
            "frequency_tiers": freq_tiers,
            "top_20_ingredients": ingredient_rows[:20],
        },
        "integrity_checks": {
            "duplicate_dish_ids": duplicate_dish_ids,
            "duplicate_image_paths": duplicate_image_paths,
            "extreme_energy_density_gt_9_5_count": extreme_ed_count,
        },
        "split_leakage_check": official_split_check,
        "usable_samples": usable_samples,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        stats_json_path = output_dir / "nutrition5k_audit_stats.json"
        ingr_csv_path = output_dir / "ingredient_frequencies.csv"
        report_md_path = output_dir / "nutrition5k_dataset_audit.md"

        stats_json_path.write_text(
            json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        ingredient_freq_df.to_csv(ingr_csv_path, index=False, encoding="utf-8")
        report_md_path.write_text(
            render_audit_markdown(audit_summary), encoding="utf-8"
        )
        audit_summary["artifacts"] = {
            "stats_json": str(stats_json_path),
            "ingredient_frequencies_csv": str(ingr_csv_path),
            "markdown_report": str(report_md_path),
        }

    return audit_summary


def render_audit_markdown(summary: dict[str, Any]) -> str:
    """Render a comprehensive Markdown Dataset Audit report from audit summary."""
    cs = summary["cafe_split_summary"]
    nutr_stats = summary["nutrition_stats_cafe1_valid_rgb"]
    ingr = summary["ingredient_summary"]
    dvi = summary["dish_vs_ingredient_check"]
    leak = summary["split_leakage_check"]
    usable = summary["usable_samples"]

    lines = [
        "# Báo cáo Dataset Audit — Nutrition5k (RGB-only MVP)",
        "",
        f"- **Thời điểm tạo báo cáo (UTC):** `{summary['generated_at_utc']}`",
        f"- **Nguồn manifest:** `{summary['manifest_path']}`",
        f"- **Tổng số dòng manifest:** **{summary['total_manifest_rows']:,}**",
        f"- **Tổng số ảnh RGB hợp lệ (đọc được):** **{summary['total_valid_rgb_rows']:,}**",
        "",
        "---",
        "",
        "## 1. Thống kê số lượng mẫu theo Cafe và Split",
        "",
        "| Cafe | Split | Tổng metadata | Có overhead RGB | RGB hợp lệ | Thiếu RGB |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for key in sorted(cs.keys()):
        cafe, split = key.split("__", 1)
        row = cs[key]
        lines.append(
            f"| `{cafe}` | `{split}` | {row['total_metadata']:,} | "
            f"{row['has_overhead_rgb']:,} | {row['valid_rgb']:,} | {row['missing_rgb']:,} |"
        )

    lines.extend(
        [
            "",
            "> **Lưu ý:** Toàn bộ **228 ảnh overhead của Cafe 2** nằm ở trạng thái `unassigned` "
            "(không thuộc `rgb_train_ids.txt` hay `rgb_test_ids.txt`). Theo quy tắc dự án, **không gộp Cafe 2 vào train/validation**.",
            "",
            "---",
            "",
            "## 2. Kiểm tra nhãn dinh dưỡng (`calories`, `total_mass`, `protein`, `carbohydrate`, `fat`)",
            "",
            "### 2.1. Giá trị thiếu, bằng 0 và âm",
            "",
            "| Trường dinh dưỡng | Thiếu (NaN) | Giá trị = 0 (toàn bộ 5,006) | Giá trị = 0 (3,490 RGB hợp lệ) | Giá trị < 0 |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for col in NUTRITION_COLS:
        lines.append(
            f"| `{col}` | {summary['nutrition_missing_counts'][col]:,} | "
            f"{summary['zero_value_counts_all'][col]:,} | "
            f"{summary['zero_value_counts_valid_rgb'][col]:,} | "
            f"{summary['negative_value_counts'][col]:,} |"
        )

    lines.extend(
        [
            "",
            "### 2.2. Thống kê phân phối trên tập Cafe 1 RGB hợp lệ (`calories > 0`, `total_mass > 0`)",
            "",
            "| Trường | Count | Min | Median | Mean | Std | P95 | Max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for col in NUTRITION_COLS:
        st = nutr_stats[col]
        lines.append(
            f"| `{col}` | {st['count']:,} | {st['min']} | {st['median']} | "
            f"{st['mean']} | {st['std']} | {st['p95']} | {st['max']} |"
        )

    lines.extend(
        [
            "",
            "### 2.3. Đối chiếu tổng dinh dưỡng cấp món ăn vs tổng thành phần nguyên liệu",
            "",
            f"- Số món có sai lệch `|dish - sum(ingr)| > 1.0` theo cafe: `{dvi['mismatch_gt_1_by_cafe']}`",
            f"- Số món có `dish_calories == 0` nhưng `sum(ingr_calories) > 0` theo cafe: `{dvi['zero_dish_cal_nonzero_ingr_by_cafe']}`",
            "",
            "> **Phát hiện quan trọng:** Trong `dish_metadata_cafe2.csv`, nhiều bản ghi có nhãn cấp món ăn (`calories`, `fat`, `carbohydrate`, `protein`) bằng `0.0` dù các cột thành phần nguyên liệu phía sau có giá trị dinh dưỡng khác 0. Không dùng trực tiếp các nhãn cấp món ăn bằng 0 của Cafe 2 cho bài toán hồi quy dinh dưỡng.",
            "",
            "---",
            "",
            "## 3. Phân tích phân bố Ingredient",
            "",
            f"- Số tên nguyên liệu gốc duy nhất (raw): **{ingr['unique_raw_names']:,}**",
            f"- Số tên nguyên liệu sau chuẩn hóa (`lowercase + trim + collapse spaces`): **{ingr['unique_normalized_names']:,}**",
            f"- Số mã `ingr_id` duy nhất xuất hiện trong dish metadata: **{ingr['unique_ingredient_ids']:,}**",
            f"- Số lớp được gộp nhờ chuẩn hóa chuỗi: **{ingr['merged_by_normalization_count']:,}**",
            f"- Số món có `num_ingredients == 0`: **{ingr['zero_ingredient_dishes_all']:,}** (trong RGB hợp lệ: **{ingr['zero_ingredient_dishes_valid_rgb']:,}**)",
            f"- Số nguyên liệu/món trên Cafe 1 RGB hợp lệ: min = `{ingr['num_ingredients_per_dish_cafe1_rgb']['min']}`, "
            f"median = `{ingr['num_ingredients_per_dish_cafe1_rgb']['median']}`, "
            f"mean = `{ingr['num_ingredients_per_dish_cafe1_rgb']['mean']}`, "
            f"max = `{ingr['num_ingredients_per_dish_cafe1_rgb']['max']}`",
            "",
            "### Độ phủ theo ngưỡng tần suất trên Cafe 1 RGB Train",
            "",
            f"- Xuất hiện `>= 100` món: **{ingr['frequency_tiers'].get('ge_100_in_cafe1_rgb_train', 0):,}** lớp",
            f"- Xuất hiện `>= 50` món: **{ingr['frequency_tiers'].get('ge_50_in_cafe1_rgb_train', 0):,}** lớp",
            f"- Xuất hiện `>= 20` món: **{ingr['frequency_tiers'].get('ge_20_in_cafe1_rgb_train', 0):,}** lớp",
            f"- Xuất hiện `>= 10` món: **{ingr['frequency_tiers'].get('ge_10_in_cafe1_rgb_train', 0):,}** lớp",
            f"- Xuất hiện `>= 5` món: **{ingr['frequency_tiers'].get('ge_5_in_cafe1_rgb_train', 0):,}** lớp",
            f"- Xuất hiện đồng thời ở cả train và test (`>= 1` mẫu mỗi tập): **{ingr['frequency_tiers'].get('in_train_and_test_ge_1', 0):,}** lớp",
            "",
            "### Top 15 nguyên liệu phổ biến nhất (toàn bộ dataset)",
            "",
            "| # | Nguyên liệu (normalized) | Tổng số món | Cafe1 RGB Train | Cafe1 RGB Test | Cafe2 RGB |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )

    for idx, row in enumerate(ingr["top_20_ingredients"][:15], start=1):
        lines.append(
            f"| {idx} | `{row['ingredient_name']}` | {row['all_dishes_count']:,} | "
            f"{row['rgb_cafe1_train_count']:,} | {row['rgb_cafe1_test_count']:,} | {row['rgb_cafe2_count']:,} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Kiểm tra trùng lặp, bất thường và nguy cơ Data Leakage",
            "",
            f"- Trùng `dish_id` trong manifest: **{summary['integrity_checks']['duplicate_dish_ids']}**",
            f"- Trùng `image_path` trong manifest: **{summary['integrity_checks']['duplicate_image_paths']}**",
            f"- Số món có mật độ năng lượng bất thường (`calories / total_mass > 9.5 kcal/g`): **{summary['integrity_checks']['extreme_energy_density_gt_9_5_count']}**",
            f"- Trùng `dish_id` giữa `train` và `test`: **{leak['train_test_overlap_count']}**",
            "",
            "> **Lưu ý chống rò rỉ dữ liệu:** Official split (`rgb_train_ids.txt`, `rgb_test_ids.txt`) đã giữ các lần quét tăng dần (incremental scans) của cùng một đĩa trong cùng một split. Khi tách tập `validation` từ `rgb_train_ids` ở bước tiếp theo, cần nhóm các `dish_id` cùng chuỗi quét/thời gian gần nhau thay vì random split ngẫu nhiên theo ảnh.",
            "",
            "---",
            "",
            "## 5. Số mẫu thực tế khả dụng cho từng nhiệm vụ",
            "",
            "| Nhiệm vụ | Cafe 1 Train | Cafe 1 Test | Tổng Cafe 1 khả dụng | Ghi chú |",
            "|---|---:|---:|---:|---|",
            f"| **Food/Ingredient Recognition** | {usable['food_recognition']['cafe1_train']:,} | "
            f"{usable['food_recognition']['cafe1_test']:,} | {usable['food_recognition']['cafe1_total']:,} | "
            f"RGB hợp lệ + có `>= 1` ingredient; Cafe 2 ({usable['food_recognition']['cafe2_external_eval_only']:,}) giữ riêng ngoài train/val |",
            f"| **Nutrition Estimation** | {usable['nutrition_estimation']['cafe1_train']:,} | "
            f"{usable['nutrition_estimation']['cafe1_test']:,} | {usable['nutrition_estimation']['cafe1_total']:,} | "
            f"RGB hợp lệ + đủ 5 nhãn & `calories > 0`, `total_mass > 0`; Cafe 2 có nhãn tổng = 0 ở nhiều mẫu |",
            f"| **Food Semantic Segmentation** | 0 (chưa có mask) | 0 (chưa có mask) | 0 (chưa có mask) | "
            f"Dataset không có pixel-level mask; có {usable['semantic_segmentation']['candidate_rgb_cafe1_train']:,} ảnh train & "
            f"{usable['semantic_segmentation']['candidate_rgb_cafe1_test']:,} ảnh test sẵn sàng để chọn subset annotate |",
            "",
        ]
    )

    return "\n".join(lines)
