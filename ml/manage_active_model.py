"""Administrative local helper for verified active model switching and rollback.

Switches models/active_model.json between verified versions ('v2', 'v3') without
retraining, mutating any frozen .joblib artifact, or lowering rejection gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.config import MODELS_DIR
from ml.predict_v3 import load_verified_v3_predictor
from ml.rejection import load_verified_predictor

SUPPORTED_VERSIONS: tuple[str, ...] = ("v2", "v3")

DEFAULT_REASONS: dict[str, str] = {
    "v2": (
        "Production-default Version 2 baseline retained: passes historical synthetic benchmark "
        "(86.02% vs V3 50.00% on unseen degraded drew-ipp invoices) while V3 remains preserved "
        "as an opt-in experimental candidate."
    ),
    "v3": (
        "Opt-in Version 3 experimental candidate activated locally after SHA-256 integrity "
        "verification (fresh open-set 90.84%, fresh unknown rejection 79.66%; note known "
        "regression on degraded historical drew-ipp synthetic invoices)."
    ),
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_version_artifacts(version: str, models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Load and SHA-256-verify target version bundle before touching active_model.json."""
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"Unsupported model version {version!r}; expected one of {SUPPORTED_VERSIONS}.")

    candidate_dir = models_dir / version
    if version == "v2":
        bundle = load_verified_predictor(candidate_dir)
    else:
        bundle = load_verified_v3_predictor(candidate_dir)

    cfg = bundle["config"]
    cfg_path = candidate_dir / "rejection_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing rejection_config.json in {candidate_dir}")

    return {
        "version": cfg.model_version,
        "artifact_dir": str(candidate_dir),
        "config_path": cfg_path,
        "config_sha256": cfg.config_sha256,
        "config_file_sha256": _sha256_file(cfg_path),
        "pipeline_sha256": cfg.pipeline_sha256,
        "similarity_sha256": cfg.similarity_reference_sha256,
    }


def switch_active_model(
    target_version: str,
    *,
    models_dir: Path = MODELS_DIR,
    reason: str | None = None,
) -> dict[str, Any]:
    """Atomically verify target_version artifacts and update models/active_model.json."""
    verified = verify_version_artifacts(target_version, models_dir=models_dir)
    manifest_path = models_dir / "active_model.json"

    existing: dict[str, Any] = {}
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Store repository-relative posix paths when inside project root so manifests stay portable
    def _portable(path: Path) -> str:
        try:
            return path.relative_to(models_dir.parent).as_posix()
        except ValueError:
            return path.as_posix()

    new_manifest: dict[str, Any] = {
        "active_model_version": target_version,
        "artifact_dir": _portable(models_dir / target_version),
        "rejection_config_path": _portable(verified["config_path"]),
        "config_sha256": verified["config_sha256"],
        "config_file_sha256": verified["config_file_sha256"],
        "pipeline_sha256": verified["pipeline_sha256"],
        "similarity_reference_sha256": verified["similarity_sha256"],
        "v1_preserved_hashes": existing.get("v1_preserved_hashes", {}),
        "selection_reason": reason or DEFAULT_REASONS[target_version],
        "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    tmp_path = models_dir / "active_model.json.tmp"
    tmp_path.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    tmp_path.replace(manifest_path)
    return new_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Activate or rollback verified DocuSafe AI model versions.")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("activate", "rollback"):
        p = sub.add_parser(cmd, help=f"{cmd.capitalize()} verified model manifest.")
        p.add_argument("--version", choices=SUPPORTED_VERSIONS, default="v2" if cmd == "rollback" else "v3")
        p.add_argument("--models-dir", type=Path, default=MODELS_DIR)
        p.add_argument("--reason", type=str, default=None)

    p_verify = sub.add_parser("verify", help="Verify currently active manifest and model artifacts.")
    p_verify.add_argument("--models-dir", type=Path, default=MODELS_DIR)

    args = parser.parse_args()
    if args.command == "verify":
        manifest = json.loads((args.models_dir / "active_model.json").read_text(encoding="utf-8"))
        info = verify_version_artifacts(manifest["active_model_version"], models_dir=args.models_dir)
        print(json.dumps({"active_model_version": manifest["active_model_version"], **info, "config_path": str(info["config_path"])}, indent=2))
        return

    updated = switch_active_model(args.version, models_dir=args.models_dir, reason=args.reason)
    print(json.dumps(updated, indent=2))


if __name__ == "__main__":
    main()
