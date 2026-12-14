"""Cloud runtime model archive builder and SHA-256-verified startup provisioner.

Prepares a minimal archive containing only the active Stage 1 (v2) and Stage 2
(DistilBERT) runtime weights, required manifests, checksums, and license attributions
(excluding datasets, credentials, experimental V3/V1 artifacts, and embeddings), and
provisions Stage 1/2 + pinned Stage 4 MiniLM (without duplicate pytorch_model.bin)
on cold cloud startup when enabled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from ml.config import resolve_models_dir
from ml.pii.config import resolve_pii_models_dir
from ml.pii.import_model import EXPECTED_FULL_WEIGHTS_SHA256, sha256_file_stream
from ml.rag.config import RAGSettings, resolve_rag_settings
from ml.rejection import load_verified_predictor

RUNTIME_STAGE1_FILES: tuple[str, ...] = (
    "active_model.json",
    "v2/logistic_regression_ts_pipeline.joblib",
    "v2/similarity_index.joblib",
    "v2/rejection_config.json",
    "v2/reliability_results.json",
)

RUNTIME_STAGE2_FILES: tuple[str, ...] = (
    "pii/ATTRIBUTION_AND_LICENSES.txt",
    "pii/export_checksums.json",
    "pii/export_metadata.json",
    "pii/selection_manifest.json",
    "pii/full/best_model/checksums.json",
    "pii/full/best_model/config.json",
    "pii/full/best_model/label_mappings.json",
    "pii/full/best_model/model.safetensors",
    "pii/full/best_model/model_metadata.json",
    "pii/full/best_model/tokenizer.json",
    "pii/full/best_model/tokenizer_config.json",
    "pii/full/best_model/training_config.json",
    "pii/full/best_model/training_history.json",
    "pii/full/best_model/validation_metrics.json",
    "pii/full/best_model/vocab.txt",
)

_ALLOWED_ARCHIVE_FILES: frozenset[str] = frozenset(
    (*RUNTIME_STAGE1_FILES, *RUNTIME_STAGE2_FILES, "RUNTIME_ARCHIVE_MANIFEST.json")
)
_MINILM_IGNORE_PATTERNS: tuple[str, ...] = (
    "pytorch_model.bin",
    "*.bin",
    "*.h5",
    "*.ot",
    "*.msgpack",
    "*.onnx",
    "onnx/*",
    "openvino/*",
    "train_script.py",
)
_SHA256_HEX_LEN = 64
_MAX_UNCOMPRESSED_BYTES = 600 * 1024 * 1024
_MAX_ARCHIVE_ENTRIES = 64


def has_active_stage1_and_stage2_artifacts(
    *,
    models_dir: Path | None = None,
    pii_models_dir: Path | None = None,
) -> bool:
    """Return True if core Stage 1 v2 and Stage 2 DistilBERT runtime files exist locally."""
    m_dir = (models_dir or resolve_models_dir()).resolve()
    p_dir = (pii_models_dir or resolve_pii_models_dir(m_dir)).resolve()
    stage1_ok = all((m_dir / rel).is_file() for rel in RUNTIME_STAGE1_FILES)
    stage2_ok = all(
        (p_dir / Path(*Path(rel).parts[1:])).is_file() for rel in RUNTIME_STAGE2_FILES
    )
    return stage1_ok and stage2_ok


def build_runtime_model_archive(
    *,
    models_dir: Path | None = None,
    output_zip_path: Path,
) -> dict[str, Any]:
    """Package active Stage 1 v2 + Stage 2 DistilBERT artifacts into a clean ZIP + SHA-256."""
    src_models = (models_dir or resolve_models_dir()).resolve()
    out_zip = output_zip_path.resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    # Verify Stage 1 active manifest and V2 hashes before archiving
    active_manifest = json.loads((src_models / "active_model.json").read_text(encoding="utf-8"))
    if active_manifest.get("active_model_version") != "v2":
        raise ValueError(
            f"Expected active_model_version='v2', got {active_manifest.get('active_model_version')!r}."
        )
    load_verified_predictor(src_models / "v2")

    # Verify Stage 2 full DistilBERT weights SHA-256 before archiving
    weights_path = src_models / "pii/full/best_model/model.safetensors"
    actual_weights_sha = sha256_file_stream(weights_path)
    if actual_weights_sha != EXPECTED_FULL_WEIGHTS_SHA256:
        raise ValueError(
            f"Stage 2 weights SHA-256 mismatch: {actual_weights_sha} != {EXPECTED_FULL_WEIGHTS_SHA256}"
        )

    files_meta: list[dict[str, Any]] = []
    missing: list[str] = []
    for rel in (*RUNTIME_STAGE1_FILES, *RUNTIME_STAGE2_FILES):
        fp = src_models / rel
        if not fp.is_file():
            missing.append(rel)
    if missing:
        raise FileNotFoundError(f"Missing required runtime artifact(s) for archive: {missing}")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in (*RUNTIME_STAGE1_FILES, *RUNTIME_STAGE2_FILES):
            fp = src_models / rel
            zf.write(fp, arcname=rel)
            files_meta.append(
                {
                    "path": rel,
                    "bytes": fp.stat().st_size,
                    "sha256": sha256_file_stream(fp),
                }
            )

        manifest = {
            "archive_schema": "documind-runtime-models-v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "included_stages": ["stage1_v2", "stage2_distilbert_pii"],
            "excluded_by_design": [
                "models/v3 (experimental candidate)",
                "models/*.joblib (legacy V1 models)",
                "models/embeddings (provisioned from Hugging Face Hub)",
                "evaluation plots and fresh prediction dumps",
                "datasets, .env files, and credentials",
            ],
            "licenses_and_attributions": {
                "stage1_v2": "Trained on MIT, Apache-2.0, CC-BY-4.0, CDLA-Permissive-1.0, and 17 U.S.C. § 105 sources (see DATASETS.md; non-commercial portfolio scope with attribution).",
                "stage2_distilbert": "distilbert/distilbert-base-cased (Apache-2.0) fine-tuned on nvidia/Nemotron-PII (CC-BY-4.0) and gretelai/synthetic_pii_finance_multilingual (Apache-2.0); production_approved=false.",
            },
            "file_count": len(files_meta),
            "total_uncompressed_bytes": sum(item["bytes"] for item in files_meta),
            "files": files_meta,
        }
        zf.writestr("RUNTIME_ARCHIVE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")

    archive_sha256 = sha256_file_stream(out_zip)
    archive_bytes = out_zip.stat().st_size
    sidecar = out_zip.with_name(f"{out_zip.name}.sha256")
    sidecar.write_text(f"{archive_sha256}  {out_zip.name}\n", encoding="utf-8")

    return {
        "archive_path": str(out_zip),
        "sha256_path": str(sidecar),
        "archive_sha256": archive_sha256,
        "archive_bytes": archive_bytes,
        "total_uncompressed_bytes": manifest["total_uncompressed_bytes"],
        "file_count": len(files_meta) + 1,
        "stage2_weights_sha256": actual_weights_sha,
    }


def _validate_archive_url(url: str) -> str:
    cleaned = str(url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError("Model archive URL must be a valid https:// URL.")
    return cleaned


def _validate_sha256_hex(digest: str | None) -> str:
    cleaned = str(digest or "").strip().lower()
    if len(cleaned) != _SHA256_HEX_LEN or any(c not in "0123456789abcdef" for c in cleaned):
        raise ValueError("Expected archive SHA-256 must be a valid 64-character hex digest.")
    return cleaned


def _validate_safe_runtime_zip(zip_path: Path, expected_sha256: str) -> dict[str, Any]:
    actual_sha = sha256_file_stream(zip_path)
    if actual_sha != expected_sha256:
        raise ValueError(f"Downloaded archive SHA-256 mismatch: {actual_sha} != {expected_sha256}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt ZIP CRC detected on archive member {bad_member!r}.")

        infos = zf.infolist()
        if len(infos) > _MAX_ARCHIVE_ENTRIES:
            raise ValueError(f"Archive contains too many entries ({len(infos)} > {_MAX_ARCHIVE_ENTRIES}).")

        total_uncompressed = 0
        names: list[str] = []
        for info in infos:
            name = info.filename
            if name.endswith("/"):
                raise ValueError(f"Unexpected directory entry in runtime archive: {name!r}")
            if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts or ":" in name:
                raise ValueError(f"Unsafe path detected in runtime archive: {name!r}")
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symlink entries are forbidden in runtime archive: {name!r}")
            if name not in _ALLOWED_ARCHIVE_FILES:
                raise ValueError(f"Unexpected non-allowlisted archive member: {name!r}")
            total_uncompressed += int(info.file_size)
            if total_uncompressed > _MAX_UNCOMPRESSED_BYTES:
                raise ValueError(
                    f"Archive uncompressed size exceeds limit ({total_uncompressed} > {_MAX_UNCOMPRESSED_BYTES})."
                )
            names.append(name)

        required_missing = [
            req for req in (*RUNTIME_STAGE1_FILES, *RUNTIME_STAGE2_FILES) if req not in names
        ]
        if required_missing:
            raise ValueError(f"Runtime archive is missing required file(s): {required_missing}")

    return {"archive_sha256": actual_sha, "entry_count": len(names), "uncompressed_bytes": total_uncompressed}


def extract_verified_runtime_archive(
    *,
    zip_path: Path,
    expected_sha256: str,
    models_dir: Path | None = None,
    pii_models_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 + ZIP safety and atomically install active Stage 1 and Stage 2 files."""
    exp_sha = _validate_sha256_hex(expected_sha256)
    target_models = (models_dir or resolve_models_dir()).resolve()
    target_pii = (pii_models_dir or resolve_pii_models_dir(target_models)).resolve()

    zip_meta = _validate_safe_runtime_zip(zip_path, exp_sha)
    target_models.mkdir(parents=True, exist_ok=True)
    target_pii.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="documind_models_stage_") as stage_raw:
        stage_dir = Path(stage_raw) / "extracted"
        stage_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                dest = (stage_dir / member.filename).resolve()
                if stage_dir.resolve() not in dest.parents:
                    raise ValueError(f"Path traversal blocked for {member.filename!r}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src_f, dest.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f, length=65536)

        # Verify Stage 1 V2 and Stage 2 weights integrity before placing into target dirs
        load_verified_predictor(stage_dir / "v2")
        weights_sha = sha256_file_stream(stage_dir / "pii/full/best_model/model.safetensors")
        if weights_sha != EXPECTED_FULL_WEIGHTS_SHA256:
            raise ValueError(
                f"Extracted Stage 2 weights SHA-256 mismatch: {weights_sha} != {EXPECTED_FULL_WEIGHTS_SHA256}"
            )

        for rel in RUNTIME_STAGE1_FILES:
            dest = target_models / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stage_dir / rel, dest)

        for rel in RUNTIME_STAGE2_FILES:
            rel_sub = Path(*Path(rel).parts[1:])  # strip leading 'pii/'
            dest = target_pii / rel_sub
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stage_dir / rel, dest)

    return {
        "status": "extracted",
        "models_dir": str(target_models),
        "pii_models_dir": str(target_pii),
        **zip_meta,
    }


def provision_runtime_models_if_needed(
    *,
    auto_provision: bool,
    archive_url: str | None,
    archive_sha256: str | None,
    models_dir: Path | None = None,
    pii_models_dir: Path | None = None,
    max_bytes: int = 400 * 1024 * 1024,
    timeout_seconds: float = 120.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Download, verify, and extract Stage 1/2 runtime archive only when enabled and missing."""
    target_models = (models_dir or resolve_models_dir()).resolve()
    target_pii = (pii_models_dir or resolve_pii_models_dir(target_models)).resolve()

    if has_active_stage1_and_stage2_artifacts(models_dir=target_models, pii_models_dir=target_pii):
        return {"action": "skipped_already_present"}
    if not auto_provision:
        return {"action": "skipped_auto_provision_disabled"}

    eff_url = _validate_archive_url(archive_url or "")
    eff_sha = _validate_sha256_hex(archive_sha256)

    t0 = time.perf_counter()
    tmp_fd, tmp_zip_raw = tempfile.mkstemp(prefix="documind_runtime_models_", suffix=".zip")
    tmp_zip = Path(tmp_zip_raw)
    try:
        downloaded = 0
        hasher = hashlib.sha256()
        with open(tmp_fd, "wb") as out_f:
            client_kwargs: dict[str, Any] = {
                "follow_redirects": True,
                "timeout": float(timeout_seconds),
            }
            if transport is not None:
                client_kwargs["transport"] = transport
            with httpx.Client(**client_kwargs) as client:
                with client.stream("GET", eff_url) as resp:
                    resp.raise_for_status()
                    cl_header = resp.headers.get("content-length")
                    if cl_header is not None:
                        try:
                            if int(cl_header) > int(max_bytes):
                                raise ValueError(
                                    f"Remote archive Content-Length ({cl_header}) exceeds max_bytes ({max_bytes})."
                                )
                        except ValueError as exc:
                            if "exceeds max_bytes" in str(exc):
                                raise
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        downloaded += len(chunk)
                        if downloaded > int(max_bytes):
                            raise ValueError(
                                f"Downloaded archive exceeded max_bytes limit ({downloaded} > {max_bytes})."
                            )
                        hasher.update(chunk)
                        out_f.write(chunk)

        if hasher.hexdigest() != eff_sha:
            raise ValueError(
                f"Downloaded archive SHA-256 mismatch: {hasher.hexdigest()} != {eff_sha}"
            )

        res = extract_verified_runtime_archive(
            zip_path=tmp_zip,
            expected_sha256=eff_sha,
            models_dir=target_models,
            pii_models_dir=target_pii,
        )
        return {
            "action": "provisioned",
            "downloaded_bytes": downloaded,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            **res,
        }
    finally:
        tmp_zip.unlink(missing_ok=True)


def has_embedding_artifacts(embed_dir: Path) -> bool:
    """Return True if pinned embedding model config and weights exist locally."""
    return (embed_dir / "config.json").is_file() and (
        (embed_dir / "model.safetensors").is_file() or (embed_dir / "pytorch_model.bin").is_file()
    )


def provision_embedding_model_if_needed(
    rag_settings: RAGSettings | None = None,
    *,
    force_enable: bool = False,
) -> dict[str, Any]:
    """Fetch pinned Stage 4 MiniLM snapshot via Hugging Face without duplicate .bin weights."""
    cfg = rag_settings or resolve_rag_settings()
    embed_dir = cfg.resolved_embedding_model_dir().resolve()
    if has_embedding_artifacts(embed_dir):
        return {
            "action": "skipped_already_present",
            "embedding_dir": str(embed_dir),
            "duplicate_bin_present": (embed_dir / "pytorch_model.bin").is_file(),
        }

    auto_enabled = bool(force_enable or cfg.embedding_auto_provision)
    if not auto_enabled:
        return {
            "action": "skipped_auto_provision_disabled",
            "embedding_dir": str(embed_dir),
        }

    from huggingface_hub import snapshot_download

    embed_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=cfg.embedding_model_name,
        revision=cfg.embedding_model_revision,
        local_dir=str(embed_dir),
        ignore_patterns=list(_MINILM_IGNORE_PATTERNS),
    )
    if not (embed_dir / "model.safetensors").is_file() or not (embed_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Provisioned MiniLM snapshot in {embed_dir} is missing model.safetensors or config.json."
        )
    return {
        "action": "provisioned",
        "embedding_dir": str(embed_dir),
        "revision": cfg.embedding_model_revision,
        "duplicate_bin_present": (embed_dir / "pytorch_model.bin").is_file(),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _main() -> None:  # pragma: no cover - CLI utility
    parser = argparse.ArgumentParser(description="DocuMind runtime model archive builder.")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build-archive", help="Create minimal verified Stage 1+2 runtime ZIP.")
    b.add_argument(
        "--output",
        type=Path,
        default=Path("dist/documind-runtime-models-v2-pii.zip"),
        help="Destination archive path (outside Git).",
    )
    b.add_argument("--models-dir", type=Path, default=None, help="Optional models directory override.")
    args = parser.parse_args()
    if args.command == "build-archive":
        res = build_runtime_model_archive(models_dir=args.models_dir, output_zip_path=args.output)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":  # pragma: no cover
    _main()
