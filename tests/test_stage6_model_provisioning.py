"""Stage 6 Phase 6.7.3 tests for model provisioning, MiniLM dedup, lazy loading, and predictions."""

from __future__ import annotations

import hashlib
import shutil
import threading
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from ml.pii.masking import get_cached_pii_model
from ml.provision_models import (
    RUNTIME_STAGE1_FILES,
    RUNTIME_STAGE2_FILES,
    extract_verified_runtime_archive,
    has_active_stage1_and_stage2_artifacts,
    has_embedding_artifacts,
    provision_embedding_model_if_needed,
    provision_runtime_models_if_needed,
)
from ml.rag.config import RAGSettings
from ml.rag.embeddings import EmbeddingService, get_cached_embedding_model

_ARCHIVE_PATH = Path("dist/documind-runtime-models-v2-pii.zip")
_SHA256_PATH = Path("dist/documind-runtime-models-v2-pii.zip.sha256")


def test_runtime_archive_exclusions_and_verified_extraction(tmp_path: Path) -> None:
    assert _ARCHIVE_PATH.is_file(), "Minimal runtime archive missing; run build-archive first."
    assert _SHA256_PATH.is_file(), "Archive .sha256 sidecar missing."

    expected_sha = _SHA256_PATH.read_text(encoding="utf-8").strip().split()[0]
    with zipfile.ZipFile(_ARCHIVE_PATH, "r") as zf:
        names = set(zf.namelist())

    for rel in (*RUNTIME_STAGE1_FILES, *RUNTIME_STAGE2_FILES, "RUNTIME_ARCHIVE_MANIFEST.json"):
        assert rel in names
    assert not any(n.startswith("v3/") or "embeddings/" in n or n.endswith(".csv") or ".env" in n for n in names)

    target_models = tmp_path / "models"
    target_pii = target_models / "pii"
    res = extract_verified_runtime_archive(
        zip_path=_ARCHIVE_PATH,
        expected_sha256=expected_sha,
        models_dir=target_models,
        pii_models_dir=target_pii,
    )
    assert res["status"] == "extracted"
    assert has_active_stage1_and_stage2_artifacts(models_dir=target_models, pii_models_dir=target_pii)

    # Wrong SHA-256 fails closed before extraction
    bad_dir = tmp_path / "bad_models"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        extract_verified_runtime_archive(
            zip_path=_ARCHIVE_PATH,
            expected_sha256="0" * 64,
            models_dir=bad_dir,
            pii_models_dir=bad_dir / "pii",
        )
    assert not bad_dir.exists() or not any(bad_dir.iterdir())


def test_zip_slip_and_oversized_remote_archive_blocked(tmp_path: Path) -> None:
    # 1. Path traversal zip blocked
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "bad")
    bad_sha = hashlib.sha256(bad_zip.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Unsafe path"):
        extract_verified_runtime_archive(
            zip_path=bad_zip,
            expected_sha256=bad_sha,
            models_dir=tmp_path / "m1",
            pii_models_dir=tmp_path / "m1/pii",
        )

    # 2. HTTP scheme rejected
    with pytest.raises(ValueError, match="https://"):
        provision_runtime_models_if_needed(
            auto_provision=True,
            archive_url="http://example.com/models.zip",
            archive_sha256="a" * 64,
            models_dir=tmp_path / "m2",
            pii_models_dir=tmp_path / "m2/pii",
        )

    # 3. Streaming download enforces max_bytes and verifies SHA-256 via mock transport
    payload = _ARCHIVE_PATH.read_bytes()
    good_sha = hashlib.sha256(payload).hexdigest()

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload[:65536], headers={"content-length": str(len(payload))})

    with pytest.raises(ValueError, match="exceeds max_bytes"):
        provision_runtime_models_if_needed(
            auto_provision=True,
            archive_url="https://github.com/atharva-0605/DocuMind/releases/download/v1/models.zip",
            archive_sha256=good_sha,
            models_dir=tmp_path / "m3",
            pii_models_dir=tmp_path / "m3/pii",
            max_bytes=1024,
            transport=httpx.MockTransport(_handler),
        )


def test_minilm_provisioning_skips_duplicate_bin_and_embeds_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src_minilm = Path("models/embeddings/all-MiniLM-L6-v2")
    assert (src_minilm / "model.safetensors").is_file()

    dest_minilm = tmp_path / "minilm"
    cfg = RAGSettings(
        _env_file=None,
        embedding_model_dir=dest_minilm,
        embedding_local_files_only=True,
        embedding_auto_provision=True,
    )

    def _fake_snapshot_download(*, repo_id: str, revision: str, local_dir: str, ignore_patterns: list[str]) -> str:
        assert "pytorch_model.bin" in ignore_patterns
        assert repo_id == cfg.embedding_model_name
        assert revision == cfg.embedding_model_revision
        out_dir = Path(local_dir)
        for p in src_minilm.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(src_minilm)
            if ".cache" in rel.parts or p.name in ("pytorch_model.bin", "train_script.py"):
                continue
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
        return str(out_dir)

    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_snapshot_download)

    res = provision_embedding_model_if_needed(cfg)
    assert res["action"] == "provisioned"
    assert res["duplicate_bin_present"] is False
    assert has_embedding_artifacts(dest_minilm)
    assert not (dest_minilm / "pytorch_model.bin").exists()

    get_cached_embedding_model.cache_clear()
    svc = EmbeddingService(settings=cfg)
    vec = svc.embed_text("Invoice total USD 1250.00 paid on 2026-01-10.")
    assert len(vec) == 384
    assert abs(sum(x * x for x in vec) ** 0.5 - 1.0) < 1e-3


def test_lazy_model_loading_preserves_readiness_thread_safety_and_predictions() -> None:
    get_cached_pii_model.cache_clear()
    lazy_settings = Settings(
        _env_file=None,
        lazy_model_loading=True,
        gc_after_heavy_inference=True,
        allow_legacy_dev_sessions=True,
    )
    app = create_app(lazy_settings)
    with TestClient(app) as client:
        r_health = client.get("/api/v1/health")
        r_ready = client.get("/api/v1/ready")
        r_pii_ready = client.get("/api/v1/pii/ready")
        assert r_health.status_code == 200
        assert r_ready.status_code == 200
        assert r_pii_ready.status_code == 200
        assert r_pii_ready.json()["ready"] is True
        # DistilBERT weights remain deferred until first PII call
        assert r_pii_ready.json()["model_loaded"] is False
        assert app.state.pii_service.bundle is None

        # Stage 1 classification works immediately without loading Stage 2 DistilBERT
        cls_payload = {
            "text": (
                "INVOICE #INV-2026-4412\nInvoice Date: 2026-01-10\nDue Date: 2026-02-09\n"
                "Vendor: Northwind Logistics LLC\nBill To: Acme Operations\n"
                "Item Qty Unit Price Total\nCloud Hosting 1 420.00 420.00\n"
                "Subtotal: $420.00\nVAT Tax: $30.00\nTotal Amount Due: $450.00 Net 30."
            )
        }
        cls_res = client.post("/api/v1/classify/text", json=cls_payload)
        assert cls_res.status_code == 200
        assert cls_res.json()["candidate_known_class"] == "Invoice"
        assert app.state.pii_service.bundle is None

        # Thread-safe concurrent first PII calls trigger one-time DistilBERT load and match eager output
        sample_text = "Contact: Priya Sharma, Email: priya.sharma@example.com, Phone: +91 9822011223."
        results: list[dict[str, Any]] = []
        errors: list[BaseException] = []

        def _call_pii() -> None:
            try:
                resp = client.post("/api/v1/pii/detect", json={"text": sample_text})
                assert resp.status_code == 200
                results.append(resp.json())
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=_call_pii)
        t2 = threading.Thread(target=_call_pii)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors
        assert len(results) == 2
        assert app.state.pii_service.model_loaded is True
        assert results[0]["total_detected_entities"] == results[1]["total_detected_entities"] >= 2
        assert results[0]["entity_counts_by_category"] == results[1]["entity_counts_by_category"]

    # Compare predictions against eager baseline
    get_cached_pii_model.cache_clear()
    eager_app = create_app(Settings(_env_file=None, lazy_model_loading=False, allow_legacy_dev_sessions=True))
    with TestClient(eager_app) as eager_client:
        eager_cls = eager_client.post("/api/v1/classify/text", json=cls_payload).json()
        assert eager_cls["predicted_label"] == cls_res.json()["predicted_label"]
        assert eager_cls["confidence"] == cls_res.json()["confidence"]
        eager_res = eager_client.post("/api/v1/pii/detect", json={"text": sample_text}).json()
        assert eager_res["entity_counts_by_category"] == results[0]["entity_counts_by_category"]
        assert eager_res["total_detected_entities"] == results[0]["total_detected_entities"]
