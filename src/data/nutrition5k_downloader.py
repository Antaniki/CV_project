"""Selective, resumable downloader and manifest builder for Nutrition5k (RGB-only MVP).

Verified against the official public Google Cloud Storage bucket:
    gs://nutrition5k_dataset/nutrition5k_dataset/
    https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/

Key verified schema facts (inspected directly from GCS):
- Overhead RGB images reside at:
    nutrition5k_dataset/imagery/realsense_overhead/<dish_id>/rgb.png
- Depth images (`depth_raw.png`, `depth_color.png`) and side-angle videos
  (`imagery/side_angles/`) are excluded in this RGB-only MVP.
- `ingredients_metadata.csv` (plural) has header:
    ingr,id,cal/g,fat(g),carb(g),protein(g)
- `dish_metadata_cafe1.csv` and `dish_metadata_cafe2.csv` have NO header row and NO
  `num_ingrs` column: 6 dish-level fields
  (dish_id, total_calories, total_mass, total_fat, total_carb, total_protein)
  followed by repeating 7-field ingredient tuples
  (ingr_id, ingr_name, ingr_grams, ingr_calories, ingr_fat, ingr_carb, ingr_protein).
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from PIL import Image

DEFAULT_BUCKET = "nutrition5k_dataset"
DEFAULT_GCS_API_BASE = f"https://storage.googleapis.com/storage/v1/b/{DEFAULT_BUCKET}/o"
DEFAULT_PUBLIC_BASE_URL = f"https://storage.googleapis.com/{DEFAULT_BUCKET}"
DEFAULT_OVERHEAD_PREFIX = "nutrition5k_dataset/imagery/realsense_overhead/"

OFFICIAL_METADATA_OBJECTS = (
    "nutrition5k_dataset/metadata/dish_metadata_cafe1.csv",
    "nutrition5k_dataset/metadata/dish_metadata_cafe2.csv",
    "nutrition5k_dataset/metadata/ingredients_metadata.csv",
)

OFFICIAL_DISH_ID_OBJECTS = (
    "nutrition5k_dataset/dish_ids/README",
    "nutrition5k_dataset/dish_ids/dish_ids_all.txt",
    "nutrition5k_dataset/dish_ids/dish_ids_cafe1.txt",
    "nutrition5k_dataset/dish_ids/dish_ids_cafe2.txt",
)

OFFICIAL_SPLIT_OBJECTS = (
    "nutrition5k_dataset/dish_ids/splits/rgb_train_ids.txt",
    "nutrition5k_dataset/dish_ids/splits/rgb_test_ids.txt",
    "nutrition5k_dataset/dish_ids/splits/depth_train_ids.txt",
    "nutrition5k_dataset/dish_ids/splits/depth_test_ids.txt",
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GCSObjectInfo:
    """Metadata for a single object in the public Nutrition5k GCS bucket."""

    name: str
    size: int
    md5_base64: Optional[str]
    dish_id: Optional[str] = None
    filename: Optional[str] = None

    @property
    def public_url(self) -> str:
        return f"{DEFAULT_PUBLIC_BASE_URL}/{self.name}"


@dataclass
class DownloadPaths:
    """Configurable directory layout for Nutrition5k storage."""

    dataset_root: Path
    cache_root: Optional[Path] = None

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        *,
        dataset_root_override: Optional[Path] = None,
        cache_root_override: Optional[Path] = None,
    ) -> "DownloadPaths":
        """Build DownloadPaths from the `storage` section of dataset_download.yaml."""
        storage = config.get("storage", {})
        dataset_root = dataset_root_override or Path(
            storage.get("dataset_dir", "/content/drive/MyDrive/CV_project/dataset/nutrition5k")
        )
        if cache_root_override is not None:
            cache_root: Optional[Path] = cache_root_override
        elif "local_cache_dir" in storage:
            cache_root = Path(storage["local_cache_dir"])
        elif "cache_dir" in storage:
            cache_root = Path(storage["cache_dir"]) / "nutrition5k"
        else:
            cache_root = Path("/content/cache/nutrition5k")
        return cls(dataset_root=dataset_root, cache_root=cache_root)

    @property
    def rgb_dir(self) -> Path:
        return self.dataset_root / "rgb"

    @property
    def metadata_dir(self) -> Path:
        return self.dataset_root / "metadata"

    @property
    def splits_dir(self) -> Path:
        return self.dataset_root / "splits"

    @property
    def manifests_dir(self) -> Path:
        return self.dataset_root / "manifests"

    @property
    def logs_dir(self) -> Path:
        return self.dataset_root / "download_logs"

    def ensure_dirs(self) -> None:
        for path in (
            self.dataset_root,
            self.rgb_dir,
            self.metadata_dir,
            self.splits_dir,
            self.manifests_dir,
            self.logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        if self.cache_root is not None:
            self.cache_root.mkdir(parents=True, exist_ok=True)


@dataclass
class DownloadResult:
    """Outcome for a single file download attempt."""

    object_name: str
    local_path: str
    status: str  # "downloaded", "skipped_valid", "failed", "dry_run"
    bytes_size: int = 0
    error: Optional[str] = None


def check_internet_connection(
    test_url: str = f"{DEFAULT_GCS_API_BASE}?maxResults=1",
    timeout: int = 10,
) -> tuple[bool, str]:
    """Verify public network access to the Nutrition5k GCS bucket."""
    try:
        req = urllib.request.Request(test_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return (resp.status == 200, f"HTTP {resp.status} from GCS API")
    except Exception as exc:  # noqa: BLE001
        return (False, f"{type(exc).__name__}: {exc}")


def list_gcs_objects(
    prefix: str,
    gcs_api_base: str = DEFAULT_GCS_API_BASE,
    delimiter: Optional[str] = None,
    timeout: int = 30,
) -> tuple[list[GCSObjectInfo], list[str]]:
    """List objects (and optional prefixes) from the public GCS JSON API."""
    objects: list[GCSObjectInfo] = []
    prefixes: list[str] = []
    page_token: Optional[str] = None

    while True:
        params: dict[str, str] = {"prefix": prefix, "maxResults": "1000"}
        if delimiter is not None:
            params["delimiter"] = delimiter
        if page_token is not None:
            params["pageToken"] = page_token

        url = f"{gcs_api_base}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        prefixes.extend(payload.get("prefixes", []))
        for item in payload.get("items", []):
            name = item["name"]
            objects.append(
                GCSObjectInfo(
                    name=name,
                    size=int(item.get("size", 0)),
                    md5_base64=item.get("md5Hash"),
                    filename=name.rsplit("/", 1)[-1],
                )
            )

        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    return objects, prefixes


def discover_overhead_rgb_objects(
    overhead_prefix: str = DEFAULT_OVERHEAD_PREFIX,
    rgb_filename: str = "rgb.png",
    gcs_api_base: str = DEFAULT_GCS_API_BASE,
) -> list[GCSObjectInfo]:
    """List only overhead RGB image objects (`*/rgb.png`), excluding depth and videos."""
    all_items, _ = list_gcs_objects(prefix=overhead_prefix, gcs_api_base=gcs_api_base)
    rgb_objects: list[GCSObjectInfo] = []
    suffix = f"/{rgb_filename}"

    for item in all_items:
        if not item.name.endswith(suffix):
            continue
        parts = item.name.split("/")
        if len(parts) < 2:
            continue
        dish_id = parts[-2]
        rgb_objects.append(
            GCSObjectInfo(
                name=item.name,
                size=item.size,
                md5_base64=item.md5_base64,
                dish_id=dish_id,
                filename=rgb_filename,
            )
        )

    rgb_objects.sort(key=lambda obj: obj.dish_id or obj.name)
    return rgb_objects


def _compute_file_md5_base64(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return base64.b64encode(hasher.digest()).decode("ascii")


def verify_image_readable(path: Path) -> tuple[bool, Optional[str]]:
    """Verify that an image file can be opened and decoded by Pillow."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def is_local_file_valid(
    path: Path,
    expected_size: Optional[int] = None,
    expected_md5_base64: Optional[str] = None,
    verify_image: bool = False,
) -> bool:
    """Check whether an existing local file passes size, MD5, and optional image checks."""
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    if expected_md5_base64 is not None:
        if _compute_file_md5_base64(path) != expected_md5_base64:
            return False
    if verify_image:
        ok, _ = verify_image_readable(path)
        if not ok:
            return False
    return True


def download_single_object(
    obj: GCSObjectInfo,
    dest_path: Path,
    *,
    max_retries: int = 4,
    retry_backoff_seconds: float = 1.5,
    timeout_seconds: int = 30,
    verify_md5: bool = True,
    verify_image: bool = False,
    skip_existing_valid: bool = True,
    dry_run: bool = False,
) -> DownloadResult:
    """Download one GCS object atomically with resume, retry, and integrity checks."""
    expected_md5 = obj.md5_base64 if verify_md5 else None
    expected_size = obj.size if obj.size > 0 else None

    if skip_existing_valid and is_local_file_valid(
        dest_path,
        expected_size=expected_size,
        expected_md5_base64=expected_md5,
        verify_image=verify_image,
    ):
        return DownloadResult(
            object_name=obj.name,
            local_path=str(dest_path),
            status="skipped_valid",
            bytes_size=dest_path.stat().st_size,
        )

    if dry_run:
        return DownloadResult(
            object_name=obj.name,
            local_path=str(dest_path),
            status="dry_run",
            bytes_size=obj.size,
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_name(f".{dest_path.name}.part")
    last_error: Optional[str] = None

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(obj.public_url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                with temp_path.open("wb") as out_file:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out_file.write(chunk)

            if expected_size is not None and temp_path.stat().st_size != expected_size:
                raise ValueError(
                    f"Size mismatch: got {temp_path.stat().st_size}, expected {expected_size}"
                )
            if expected_md5 is not None:
                actual_md5 = _compute_file_md5_base64(temp_path)
                if actual_md5 != expected_md5:
                    raise ValueError(
                        f"MD5 mismatch: got {actual_md5}, expected {expected_md5}"
                    )
            if verify_image:
                ok, img_err = verify_image_readable(temp_path)
                if not ok:
                    raise ValueError(f"Corrupt image: {img_err}")

            temp_path.replace(dest_path)
            return DownloadResult(
                object_name=obj.name,
                local_path=str(dest_path),
                status="downloaded",
                bytes_size=dest_path.stat().st_size,
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(retry_backoff_seconds * (2 ** (attempt - 1)))

    return DownloadResult(
        object_name=obj.name,
        local_path=str(dest_path),
        status="failed",
        bytes_size=0,
        error=last_error,
    )


def download_objects_batch(
    items: Iterable[tuple[GCSObjectInfo, Path]],
    *,
    max_workers: int = 8,
    max_retries: int = 4,
    retry_backoff_seconds: float = 1.5,
    timeout_seconds: int = 30,
    verify_md5: bool = True,
    verify_image: bool = False,
    skip_existing_valid: bool = True,
    dry_run: bool = False,
    progress_callback: Optional[Callable[[DownloadResult, int, int], None]] = None,
) -> list[DownloadResult]:
    """Download multiple GCS objects concurrently with progress reporting."""
    work_items = list(items)
    total = len(work_items)
    results: list[DownloadResult] = []
    if total == 0:
        return results

    if dry_run or max_workers <= 1:
        for idx, (obj, dest_path) in enumerate(work_items, start=1):
            res = download_single_object(
                obj,
                dest_path,
                max_retries=max_retries,
                retry_backoff_seconds=retry_backoff_seconds,
                timeout_seconds=timeout_seconds,
                verify_md5=verify_md5,
                verify_image=verify_image,
                skip_existing_valid=skip_existing_valid,
                dry_run=dry_run,
            )
            results.append(res)
            if progress_callback is not None:
                progress_callback(res, idx, total)
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(
                download_single_object,
                obj,
                dest_path,
                max_retries=max_retries,
                retry_backoff_seconds=retry_backoff_seconds,
                timeout_seconds=timeout_seconds,
                verify_md5=verify_md5,
                verify_image=verify_image,
                skip_existing_valid=skip_existing_valid,
                dry_run=False,
            ): obj.name
            for obj, dest_path in work_items
        }
        for idx, future in enumerate(as_completed(future_map), start=1):
            res = future.result()
            results.append(res)
            if progress_callback is not None:
                progress_callback(res, idx, total)

    return results


def download_metadata_and_splits(
    paths: DownloadPaths,
    gcs_api_base: str = DEFAULT_GCS_API_BASE,
    *,
    dry_run: bool = False,
) -> list[DownloadResult]:
    """Download official Nutrition5k metadata, dish_id lists, and split files."""
    paths.ensure_dirs()
    work_items: list[tuple[GCSObjectInfo, Path]] = []

    metadata_objs, _ = list_gcs_objects(
        "nutrition5k_dataset/metadata/", gcs_api_base=gcs_api_base
    )
    for obj in metadata_objs:
        if obj.name in OFFICIAL_METADATA_OBJECTS:
            work_items.append((obj, paths.metadata_dir / Path(obj.name).name))

    dish_id_objs, _ = list_gcs_objects(
        "nutrition5k_dataset/dish_ids/", gcs_api_base=gcs_api_base
    )
    for obj in dish_id_objs:
        if obj.name in OFFICIAL_DISH_ID_OBJECTS:
            dest_name = "dish_ids_README.txt" if obj.name.endswith("/README") else Path(obj.name).name
            work_items.append((obj, paths.splits_dir / dest_name))
        elif obj.name in OFFICIAL_SPLIT_OBJECTS:
            work_items.append((obj, paths.splits_dir / Path(obj.name).name))

    return download_objects_batch(
        work_items,
        max_workers=4,
        verify_md5=True,
        verify_image=False,
        dry_run=dry_run,
    )


def save_download_log(results: list[DownloadResult], logs_dir: Path, run_name: str) -> Path:
    """Persist download summary and any failed object records as JSON."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = logs_dir / f"{run_name}_{timestamp}.json"

    counts: dict[str, int] = {}
    failures: list[dict[str, Any]] = []
    for res in results:
        counts[res.status] = counts.get(res.status, 0) + 1
        if res.status == "failed":
            failures.append(asdict(res))

    payload = {
        "run_name": run_name,
        "timestamp_utc": timestamp,
        "total_items": len(results),
        "status_counts": counts,
        "total_bytes_accounted": sum(r.bytes_size for r in results),
        "failures": failures,
    }
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return log_path


def parse_dish_metadata_csv(csv_path: Path, cafe_label: str) -> list[dict[str, Any]]:
    """Parse Nutrition5k dish_metadata_cafe*.csv using its verified actual schema.

    Actual schema (no header row):
      col 0: dish_id
      col 1: total_calories
      col 2: total_mass
      col 3: total_fat
      col 4: total_carb
      col 5: total_protein
      col 6+: repeating groups of 7 columns per ingredient:
        (ingr_id, ingr_name, ingr_grams, ingr_calories, ingr_fat, ingr_carb, ingr_protein)
    """
    records: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            dish_id = row[0].strip()
            ingr_fields = row[6:]
            ingredients: list[dict[str, Any]] = []
            for idx in range(0, len(ingr_fields) - 6, 7):
                ingredients.append(
                    {
                        "id": ingr_fields[idx].strip(),
                        "name": ingr_fields[idx + 1].strip(),
                        "grams": float(ingr_fields[idx + 2]),
                        "calories": float(ingr_fields[idx + 3]),
                        "fat": float(ingr_fields[idx + 4]),
                        "carb": float(ingr_fields[idx + 5]),
                        "protein": float(ingr_fields[idx + 6]),
                    }
                )

            records.append(
                {
                    "dish_id": dish_id,
                    "cafe": cafe_label,
                    "calories": float(row[1]),
                    "total_mass": float(row[2]),
                    "fat": float(row[3]),
                    "carbohydrate": float(row[4]),
                    "protein": float(row[5]),
                    "num_ingredients": len(ingredients),
                    "ingredients": ingredients,
                }
            )
    return records


def load_id_set(path: Path) -> set[str]:
    """Read a newline-delimited Nutrition5k dish ID file."""
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def build_preliminary_manifest(
    paths: DownloadPaths,
    rgb_objects: list[GCSObjectInfo],
    output_filename: str = "nutrition5k_rgb_manifest.csv",
) -> tuple[Path, dict[str, int]]:
    """Build a preliminary CSV manifest linking downloaded RGB images, splits, and metadata."""
    paths.ensure_dirs()

    cafe1_records = parse_dish_metadata_csv(
        paths.metadata_dir / "dish_metadata_cafe1.csv", "cafe1"
    )
    cafe2_records = parse_dish_metadata_csv(
        paths.metadata_dir / "dish_metadata_cafe2.csv", "cafe2"
    )
    metadata_by_id: dict[str, dict[str, Any]] = {}
    duplicate_metadata_ids = 0
    for rec in cafe1_records + cafe2_records:
        did = rec["dish_id"]
        if did in metadata_by_id:
            duplicate_metadata_ids += 1
        metadata_by_id[did] = rec

    rgb_train_ids = load_id_set(paths.splits_dir / "rgb_train_ids.txt")
    rgb_test_ids = load_id_set(paths.splits_dir / "rgb_test_ids.txt")
    cafe1_ids = load_id_set(paths.splits_dir / "dish_ids_cafe1.txt")
    cafe2_ids = load_id_set(paths.splits_dir / "dish_ids_cafe2.txt")

    rgb_by_dish: dict[str, GCSObjectInfo] = {}
    for obj in rgb_objects:
        if obj.dish_id:
            rgb_by_dish[obj.dish_id] = obj

    all_dish_ids = sorted(set(metadata_by_id.keys()) | set(rgb_by_dish.keys()))
    manifest_path = paths.manifests_dir / output_filename

    stats = {
        "total_manifest_rows": 0,
        "matched_rgb_and_metadata": 0,
        "rgb_present_and_readable": 0,
        "rgb_missing": 0,
        "rgb_unreadable": 0,
        "metadata_without_rgb": 0,
        "rgb_without_metadata": 0,
        "duplicate_metadata_ids": duplicate_metadata_ids,
    }

    fieldnames = [
        "dish_id",
        "cafe",
        "split",
        "has_overhead_rgb",
        "image_downloaded",
        "image_readable",
        "image_path",
        "image_filename",
        "gcs_object",
        "expected_bytes",
        "calories",
        "total_mass",
        "protein",
        "carbohydrate",
        "fat",
        "num_ingredients",
        "ingredient_information",
    ]

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for dish_id in all_dish_ids:
            meta = metadata_by_id.get(dish_id)
            obj = rgb_by_dish.get(dish_id)

            if dish_id in rgb_train_ids:
                split = "train"
            elif dish_id in rgb_test_ids:
                split = "test"
            else:
                split = "unassigned"

            if meta is not None:
                cafe = meta["cafe"]
            elif dish_id in cafe1_ids:
                cafe = "cafe1"
            elif dish_id in cafe2_ids:
                cafe = "cafe2"
            else:
                cafe = "unknown"

            if obj is not None:
                local_img = paths.rgb_dir / dish_id / (obj.filename or "rgb.png")
                downloaded = local_img.is_file()
                readable = False
                if downloaded:
                    readable, _ = verify_image_readable(local_img)
                    if readable:
                        stats["rgb_present_and_readable"] += 1
                    else:
                        stats["rgb_unreadable"] += 1
                else:
                    stats["rgb_missing"] += 1
            else:
                local_img = None
                downloaded = False
                readable = False

            if meta is not None and obj is not None:
                stats["matched_rgb_and_metadata"] += 1
            elif meta is not None and obj is None:
                stats["metadata_without_rgb"] += 1
            elif meta is None and obj is not None:
                stats["rgb_without_metadata"] += 1

            writer.writerow(
                {
                    "dish_id": dish_id,
                    "cafe": cafe,
                    "split": split,
                    "has_overhead_rgb": obj is not None,
                    "image_downloaded": downloaded,
                    "image_readable": readable,
                    "image_path": str(local_img) if local_img is not None else "",
                    "image_filename": obj.filename if obj is not None else "",
                    "gcs_object": obj.name if obj is not None else "",
                    "expected_bytes": obj.size if obj is not None else "",
                    "calories": meta["calories"] if meta is not None else "",
                    "total_mass": meta["total_mass"] if meta is not None else "",
                    "protein": meta["protein"] if meta is not None else "",
                    "carbohydrate": meta["carbohydrate"] if meta is not None else "",
                    "fat": meta["fat"] if meta is not None else "",
                    "num_ingredients": meta["num_ingredients"] if meta is not None else "",
                    "ingredient_information": (
                        json.dumps(meta["ingredients"], ensure_ascii=False)
                        if meta is not None
                        else ""
                    ),
                }
            )
            stats["total_manifest_rows"] += 1

    return manifest_path, stats
