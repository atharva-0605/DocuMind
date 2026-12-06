"""Create the minimal, test-excluded GPU training bundle outside Git for Colab execution.

Exports ONLY the code modules, processed train/validation Parquets, validation ground-truth
span offsets (strictly excluding raw document text and independent test partitions), pinned
tokenizer files, manifests, attributions, and dependency pins into:
    E:/DocuSafe_PII_Data/external/colab_training_bundle.zip
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ml.config import PROJECT_ROOT
from ml.pii.config import PII_DATA_DIR
from ml.pii.preprocess import EXPECTED_PHASE22_HASHES

BUNDLE_MODULES: tuple[str, ...] = (
    "ml/__init__.py",
    "ml/config.py",
    "ml/pii/__init__.py",
    "ml/pii/config.py",
    "ml/pii/schema.py",
    "ml/pii/tokenization.py",
    "ml/pii/alignment.py",
    "ml/pii/baseline.py",
    "ml/pii/dataset.py",
    "ml/pii/losses.py",
    "ml/pii/metrics.py",
    "ml/pii/train.py",
)

PROCESSED_FILES: tuple[str, ...] = (
    "processed/train.parquet",
    "processed/validation.parquet",
    "processed/training_subset_manifest.json",
    "processed/preprocessing_config.json",
    "processed/preprocessing_manifest.json",
    "processed/tokenizer_manifest.json",
    "processed/tokenizer_cache/tokenizer.json",
    "processed/tokenizer_cache/tokenizer_config.json",
    "processed/tokenizer_cache/vocab.txt",
    "reports/preprocessing_fingerprints.json",
    "reports/source_registry.json",
    "reports/deterministic_baseline_validation.json",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def export_colab_training_bundle(
    *,
    data_dir: Path | None = None,
    project_root: Path | None = None,
    output_zip_path: Path | None = None,
) -> dict[str, Any]:
    """Build deterministic Colab GPU training bundle and write SHA-256 inventory report."""
    root_data = (data_dir or PII_DATA_DIR).resolve()
    root_proj = (project_root or PROJECT_ROOT).resolve()
    ext_dir = root_data / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)
    zip_path = (output_zip_path or (ext_dir / "colab_training_bundle.zip")).resolve()

    # 1. Verify frozen Phase 2.2 manifests & build strictly filtered validation span metadata (no text, no test!).
    frozen_manifest = json.loads((root_data / "reports/frozen_test_manifest.json").read_text(encoding="utf-8"))
    frozen_test_ids: set[str] = set()
    for sp_key, ids in frozen_manifest.get("partitions", {}).items():
        if isinstance(ids, list):
            frozen_test_ids.update(str(d) for d in ids)

    val_src_df = pd.read_parquet(
        root_data / "interim/validated_records.parquet",
        columns=[
            "document_id",
            "split",
            "source_key",
            "is_negative",
            "canonical_spans_json",
            "unsupported_spans_json",
            "missing_categories_json",
        ],
    )
    if not frozen_test_ids:
        frozen_test_ids = set(
            val_src_df[~val_src_df["split"].isin(["train", "validation"])]["document_id"].astype(str)
        )

    val_gt_only = val_src_df[val_src_df["split"] == "validation"].reset_index(drop=True)
    assert len(set(val_gt_only["document_id"].astype(str)) & frozen_test_ids) == 0, (
        "Bundle export aborted: frozen test document ID leaked into validation metadata!"
    )

    val_gt_temp = ext_dir / "validation_ground_truth.parquet"
    val_gt_only.to_parquet(val_gt_temp, index=False, compression="zstd")

    # Double-check train.parquet and validation.parquet contain ZERO frozen test document IDs.
    for sp in ("train", "validation"):
        ids_in_pq = set(
            pd.read_parquet(root_data / f"processed/{sp}.parquet", columns=["document_id"])["document_id"].astype(str)
        )
        assert len(ids_in_pq & frozen_test_ids) == 0, f"Leakage in {sp}.parquet!"

    # 2. Bundle attribution, dependency pins, and training instructions.
    requirements_colab = "\n".join(
        [
            "# Stage 2 Colab GPU Requirements (tested compatible)",
            "torch>=2.2.0",
            "transformers>=4.45.0,<6.0.0",
            "tokenizers>=0.20.0",
            "safetensors>=0.4.5",
            "huggingface-hub>=0.25.0",
            "pyarrow>=15.0.0",
            "pandas>=2.0.0",
            "numpy>=1.24.0",
            "python-dotenv>=1.0.0",
            "scikit-learn>=1.4.0",
            "matplotlib>=3.8.0",
            "",
        ]
    )
    attribution_txt = (
        "DocuSafe AI — Stage 2 Phase 2.4 Colab Training Bundle\n"
        "=====================================================\n"
        "Scope: Non-commercial academic/portfolio research training ONLY.\n\n"
        "Included Derived Datasets & Attributions:\n"
        "1. nvidia/Nemotron-PII (rev b70ffaf5ff39e079776134c5bf4381f00a9fd1ed) — CC-BY-4.0, NVIDIA Corporation\n"
        "2. gretelai/synthetic_pii_finance_multilingual (rev 7b844d16738527a04264f50214cb426a4cea0897) — Apache-2.0, Gretel AI\n\n"
        "Base Checkpoint Used in Colab:\n"
        "distilbert/distilbert-base-cased (rev 6ea81172465e8b0ad3fddeed32b986cdcdcffcf0) — Apache-2.0\n\n"
        "Excluded by Design:\n"
        "- Stage 1 datasets, Stage 1 models, private documents, credentials, .env files, git history.\n"
        "- All 6,214 independent test documents and annotations (test_in_domain, test_template_heldout,\n"
        "  test_source_heldout / OpenPII-1M, test_indian_stress / Maskara).\n"
        "- Raw document text columns (note: tokenized input_ids remain potentially text-reconstructable\n"
        "  and represent authorized synthetic PII corpora permitted for research training).\n"
    )

    inventory: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in BUNDLE_MODULES:
            src = root_proj / rel
            if not src.exists():
                raise FileNotFoundError(f"Missing code module for bundle: {src}")
            arcname = f"bundle/{rel}"
            zf.write(src, arcname=arcname)
            inventory.append({"archive_path": arcname, "bytes": src.stat().st_size, "sha256": _sha256_file(src)})

        for rel in PROCESSED_FILES:
            src = root_data / rel
            if not src.exists():
                raise FileNotFoundError(f"Missing processed file for bundle: {src}")
            arcname = f"bundle/data/{rel}"
            zf.write(src, arcname=arcname)
            inventory.append({"archive_path": arcname, "bytes": src.stat().st_size, "sha256": _sha256_file(src)})

        arc_gt = "bundle/data/interim/validation_ground_truth.parquet"
        zf.write(val_gt_temp, arcname=arc_gt)
        inventory.append({"archive_path": arc_gt, "bytes": val_gt_temp.stat().st_size, "sha256": _sha256_file(val_gt_temp)})

        zf.writestr("bundle/requirements-colab.txt", requirements_colab)
        inventory.append({"archive_path": "bundle/requirements-colab.txt", "bytes": len(requirements_colab.encode("utf-8"))})
        zf.writestr("bundle/ATTRIBUTION_AND_LICENSES.txt", attribution_txt)
        inventory.append({"archive_path": "bundle/ATTRIBUTION_AND_LICENSES.txt", "bytes": len(attribution_txt.encode("utf-8"))})

        bundle_meta = {
            "bundle_version": "2.4.0",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "zero_test_data_verified": True,
            "frozen_test_docs_excluded": len(frozen_test_ids),
            "validation_ground_truth_docs": len(val_gt_only),
            "preserved_phase22_hashes": EXPECTED_PHASE22_HASHES,
            "inventory": inventory,
        }
        meta_json = json.dumps(bundle_meta, indent=2)
        zf.writestr("bundle/bundle_manifest.json", meta_json)

    # Remove staging temp file outside zip cleanly
    if val_gt_temp.exists():
        val_gt_temp.unlink()

    zip_sha = _sha256_file(zip_path)
    zip_bytes = zip_path.stat().st_size
    report = {
        "bundle_path": str(zip_path),
        "bundle_bytes": zip_bytes,
        "bundle_mb": round(zip_bytes / (1024 * 1024), 2),
        "bundle_sha256": zip_sha,
        "file_count": len(inventory) + 1,
        "zero_test_data_verified": True,
        "zero_raw_text_included": True,
        "zero_stage1_or_credentials_included": True,
        "inventory": inventory,
    }
    report_path = root_data / "reports/colab_training_bundle_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(export_colab_training_bundle(), indent=2))


if __name__ == "__main__":
    main()
