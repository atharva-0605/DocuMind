"""Offline tests for Stage 2 Phase 2.4 preprocessing checks, baseline, dataset, losses, training, metrics, and bundle."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForTokenClassification, DistilBertConfig, DistilBertForTokenClassification

from ml.pii.alignment import IGNORE_LABEL_ID, build_o_allowed_mask, decode_allowed_label_mask, encode_allowed_label_mask
from ml.pii.baseline import (
    UNSUPPORTED_BASELINE_CATEGORIES,
    get_baseline_capabilities,
    iban_is_valid,
    luhn_is_valid,
    predict_deterministic_pii,
)
from ml.pii.config import PII_DATA_DIR
from ml.pii.dataset import PIIDynamicCollator, load_pii_window_dataset
from ml.pii.losses import PartialLabelCrossEntropyLoss, compute_partial_label_loss, decode_bitmasks_to_boolean_tensor
from ml.pii.metrics import aggregate_window_predictions_to_document, decode_doc_bio_tokens, evaluate_corpus_predictions
from ml.pii.schema import BIO_LABELS, ID_TO_LABEL, LABEL_TO_ID
from ml.pii.train import (
    PIITrainingConfig,
    resolve_execution_device,
    run_microbatch_accumulation_step,
    save_pii_model_bundle,
    train_distilbert_pii,
)


def test_preprocessing_closure_bitmasks_and_singletons() -> None:
    for idx, tag in enumerate(BIO_LABELS):
        mask = encode_allowed_label_mask([idx])
        assert mask == (1 << idx)
        assert decode_allowed_label_mask(mask) == [tag]

    nem_mask = build_o_allowed_mask(["PASSPORT"])
    assert nem_mask == 24577
    assert decode_allowed_label_mask(nem_mask) == ["O", "B-PASSPORT", "I-PASSPORT"]
    assert decode_allowed_label_mask(0) == []


def test_deterministic_baseline_rules_checksums_and_hard_negatives() -> None:
    caps = get_baseline_capabilities()
    assert caps["unsupported_categories"] == list(UNSUPPORTED_BASELINE_CATEGORIES)
    assert luhn_is_valid("4532015112830366")
    assert not luhn_is_valid("4532015112830367")
    assert iban_is_valid("DE89 3704 0044 0532 0130 00")
    assert not iban_is_valid("DE89 3704 0044 0532 0130 01")

    text = (
        "Applicant: Jane Doe lives at 100 Main St. "
        "Email jane.doe@example.com, Phone +1 (415) 555-0199, "
        "DOB: 1990-05-12, Card 4532-0151-1283-0366, "
        "IBAN DE89 3704 0044 0532 0130 00, Passport No: P1234567, SSN: 123-45-6789. "
        "Hard negatives: Invoice date 2025-01-10, Server IP 192.168.10.25, Ref #0000."
    )
    preds = predict_deterministic_pii(text)
    labels_found = {p["label"] for p in preds}
    assert {"EMAIL", "PHONE", "DOB", "CREDIT_CARD", "BANK_ACCOUNT", "PASSPORT", "ID_NUMBER"}.issubset(labels_found)
    assert "PERSON" not in labels_found and "ADDRESS" not in labels_found
    for p in preds:
        span_txt = text[p["start"] : p["end"]]
        assert span_txt != ""
        assert "192.168.10.25" not in span_txt
        assert "2025-01-10" not in span_txt


def test_partial_label_loss_equivalence_stability_and_grad_accum() -> None:
    torch.manual_seed(7)
    logits = torch.randn(2, 4, len(BIO_LABELS), requires_grad=True)

    # 1. Exact singleton equivalence to F.cross_entropy
    target_ids = torch.tensor([[0, 1, 3, 5], [7, 9, 11, 13]])
    singleton_masks = 1 << target_ids
    sup_mask = torch.ones_like(target_ids)
    pl_loss, cnt = compute_partial_label_loss(logits, singleton_masks, sup_mask, reduction="mean")
    ce_loss = F.cross_entropy(logits.view(-1, len(BIO_LABELS)), target_ids.view(-1))
    assert cnt == 8
    assert torch.allclose(pl_loss, ce_loss, atol=1e-6)

    # 2. Multi-label allowed set (Nemotron missing PASSPORT mask 24577) & ignored zero-grad tokens
    nem_mask = build_o_allowed_mask(["PASSPORT"])
    logits2 = torch.randn(1, 3, len(BIO_LABELS), requires_grad=True)
    masks2 = torch.tensor([[nem_mask, 0, 1 << LABEL_TO_ID["B-PERSON"]]])
    sup2 = torch.tensor([[1, 0, 1]])
    loss_fn = PartialLabelCrossEntropyLoss(reduction="mean")
    val2 = loss_fn(logits2, masks2, sup2)
    val2.backward()
    assert torch.all(logits2.grad[0, 1] == 0.0)  # Ignored position gets exact zero direct gradient
    # Manual logsumexp check on token 0
    allowed_set = [0, LABEL_TO_ID["B-PASSPORT"], LABEL_TO_ID["I-PASSPORT"]]
    manual0 = torch.logsumexp(logits2[0, 0], dim=-1) - torch.logsumexp(logits2[0, 0, allowed_set], dim=-1)
    assert torch.isfinite(manual0) and torch.isfinite(val2)

    # 3. Extreme logits stability & empty supervision batch handling
    extreme = torch.tensor([[[100.0] + [-100.0] * (len(BIO_LABELS) - 1)]], requires_grad=True)
    l_ext, _ = compute_partial_label_loss(extreme, torch.tensor([[1]]), torch.tensor([[1]]))
    assert torch.isfinite(l_ext) and float(l_ext.item()) == pytest.approx(0.0, abs=1e-5)

    empty_loss, empty_cnt = compute_partial_label_loss(extreme, torch.tensor([[0]]), torch.tensor([[0]]))
    assert empty_cnt == 0 and float(empty_loss.item()) == 0.0
    empty_loss.backward()
    assert torch.all(extreme.grad == 0.0)

    # 4. Inconsistency check: supervision_mask=1 with allowed_mask=0 must fail loudly
    with pytest.raises(ValueError, match="empty allowed_label_masks"):
        compute_partial_label_loss(logits, torch.zeros_like(target_ids), torch.ones_like(target_ids))

    # 5. Gradient accumulation normalization across microbatches with unequal supervised token counts
    class _TinyLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 8)
            self.head = torch.nn.Linear(8, len(BIO_LABELS))

        def forward(self, input_ids, attention_mask=None):
            class _Out:
                pass
            o = _Out()
            o.logits = self.head(self.emb(input_ids))
            return o

    m_single = _TinyLinear()
    m_accum = _TinyLinear()
    m_accum.load_state_dict(m_single.state_dict())

    mb1 = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1]]),
        "allowed_label_masks": torch.tensor([[0, 1, 2, 4]]),  # 3 sup tokens
        "supervision_mask": torch.tensor([[0, 1, 1, 1]]),
    }
    mb2 = {
        "input_ids": torch.tensor([[5, 6, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 0, 0]]),
        "allowed_label_masks": torch.tensor([[0, 24577, 0, 0]]),  # 1 sup token
        "supervision_mask": torch.tensor([[0, 1, 0, 0]]),
    }
    full_batch = {k: torch.cat([mb1[k], mb2[k]], dim=0) for k in mb1}

    m_single.zero_grad()
    loss_f, sup_f = compute_partial_label_loss(
        m_single(full_batch["input_ids"]).logits,
        full_batch["allowed_label_masks"],
        full_batch["supervision_mask"],
        reduction="mean",
    )
    loss_f.backward()

    m_accum.zero_grad()
    step_l, sup_a, _, _ = run_microbatch_accumulation_step(
        model=m_accum, accum_batches=[mb1, mb2], device=torch.device("cpu")
    )
    assert sup_f == sup_a == 4
    assert step_l == pytest.approx(float(loss_f.item()), abs=1e-6)
    assert torch.allclose(m_single.head.weight.grad, m_accum.head.weight.grad, atol=1e-6)


def test_dynamic_collator_device_guard_and_tiny_model_roundtrip(tmp_path: Path) -> None:
    collator = PIIDynamicCollator(pad_token_id=0, max_length=16, pad_to_multiple_of=8)
    features = [
        {
            "window_id": "d1::w000", "document_id": "d1", "source_key": "gretel_finance",
            "is_negative": False, "window_index": 0, "num_windows": 1,
            "content_start_token": 0, "content_end_token": 3,
            "input_ids": [101, 12, 13, 14, 102], "attention_mask": [1, 1, 1, 1, 1],
            "bio_labels": [-100, 1, 2, 0, -100], "supervision_mask": [0, 1, 1, 1, 0],
            "allowed_label_masks": [0, 2, 4, 1, 0],
            "token_char_starts": [0, 0, 2, 5, 0], "token_char_ends": [0, 2, 4, 8, 0],
            "doc_token_indices": [-1, 0, 1, 2, -1],
        },
        {
            "window_id": "d2::w000", "document_id": "d2", "source_key": "nemotron_pii",
            "is_negative": True, "window_index": 0, "num_windows": 1,
            "content_start_token": 0, "content_end_token": 1,
            "input_ids": [101, 15, 102], "attention_mask": [1, 1, 1],
            "bio_labels": [-100, 0, -100], "supervision_mask": [0, 1, 0],
            "allowed_label_masks": [0, 24577, 0],
            "token_char_starts": [0, 0, 0], "token_char_ends": [0, 3, 0],
            "doc_token_indices": [-1, 0, -1],
        },
    ]
    batch = collator(features)
    assert batch["input_ids"].shape == (2, 8)  # Padded to multiple of 8
    assert batch["attention_mask"][1, 3:].sum().item() == 0
    assert (batch["bio_labels"][1, 3:] == IGNORE_LABEL_ID).all()
    assert batch["supervision_mask"][1, 3:].sum().item() == 0
    assert batch["allowed_label_masks"][1, 3:].sum().item() == 0
    assert len(batch["metadata"]) == 2

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA is unavailable"):
            resolve_execution_device("cuda")

    # Save & reload tiny DistilBERT architecture via safetensors cleanly
    tiny_cfg = DistilBertConfig(
        vocab_size=64, max_position_embeddings=32, sinusoidal_pos_embds=False,
        n_layers=2, n_heads=2, dim=32, hidden_dim=64,
        num_labels=len(BIO_LABELS), id2label={i: l for i, l in ID_TO_LABEL.items()}, label2id=dict(LABEL_TO_ID),
    )
    tiny_model = DistilBertForTokenClassification(tiny_cfg)
    dummy_cfg = PIITrainingConfig(output_dir=str(tmp_path / "run"), data_dir=str(tmp_path))
    bundle_dir = tmp_path / "run/best_model"
    checksums = save_pii_model_bundle(
        model=tiny_model,
        bundle_dir=bundle_dir,
        tokenizer_cache_dir=None,
        config=dummy_cfg,
        model_info={"num_labels": len(BIO_LABELS)},
        metrics={"overall": {"micro_f1": 0.5}},
        history=[],
        dataset_fingerprints={},
        selection_reason="unit_test",
    )
    assert "model.safetensors" in checksums
    assert not (bundle_dir / "optimizer_state.pt").exists()
    reloaded = AutoModelForTokenClassification.from_pretrained(str(bundle_dir), local_files_only=True)
    assert reloaded.config.num_labels == len(BIO_LABELS)


def test_metrics_window_aggregation_unscorable_and_negative_separation() -> None:
    # Overlapping window prediction resolution via midpoint proximity (zero gold info)
    b_per = LABEL_TO_ID["B-PERSON"]
    i_per = LABEL_TO_ID["I-PERSON"]
    w0 = {
        "window_index": 0, "content_start_token": 0, "content_end_token": 4,
        "doc_token_indices": [-1, 0, 1, 2, 3, -1],
        "offsets": [(0, 0), (0, 4), (5, 8), (9, 12), (13, 16), (0, 0)],
        "pred_label_ids": [-100, 0, 0, b_per, 0, -100],  # edge token 3 mispredicted as O in W0
    }
    w1 = {
        "window_index": 1, "content_start_token": 2, "content_end_token": 6,
        "doc_token_indices": [-1, 2, 3, 4, 5, -1],
        "offsets": [(0, 0), (9, 12), (13, 16), (17, 20), (21, 24), (0, 0)],
        "pred_label_ids": [-100, b_per, i_per, 0, 0, -100],  # token 3 sits closer to W1 center!
    }
    spans, bio_st = aggregate_window_predictions_to_document([w0, w1])
    assert spans == [{"start": 9, "end": 16, "label": "PERSON"}]
    assert bio_st["raw_invalid_bio_transitions"] == 0

    # Invalid BIO counting before repair
    rep_spans, bad_st = decode_doc_bio_tokens([(0, 4)], [i_per])
    assert bad_st["raw_invalid_bio_transitions"] == 1
    assert rep_spans == [{"start": 0, "end": 4, "label": "PERSON"}]

    # Unscorable Nemotron PASSPORT + unsupported overlap + reliable vs restricted negative FPR
    docs = [
        {
            "document_id": "d_nem_pos", "source_key": "nemotron_pii", "is_negative": False, "num_windows": 1,
            "canonical_spans": [{"start": 0, "end": 10, "label": "EMAIL"}],
            "unsupported_spans": [{"start": 20, "end": 30}],
            "missing_categories": ["PASSPORT"],
            "predicted_spans": [
                {"start": 0, "end": 10, "label": "EMAIL"},       # exact TP
                {"start": 12, "end": 19, "label": "PASSPORT"},   # unscorable missing_category
                {"start": 20, "end": 30, "label": "ID_NUMBER"},  # unscorable unsupported overlap
            ],
        },
        {
            "document_id": "d_gre_neg", "source_key": "gretel_finance", "is_negative": True, "num_windows": 2,
            "canonical_spans": [], "unsupported_spans": [], "missing_categories": [],
            "predicted_spans": [{"start": 5, "end": 12, "label": "PHONE"}],  # 1 FP on reliable negative!
        },
        {
            "document_id": "d_nem_neg", "source_key": "nemotron_pii", "is_negative": True, "num_windows": 1,
            "canonical_spans": [], "unsupported_spans": [], "missing_categories": ["PASSPORT"],
            "predicted_spans": [],
        },
    ]
    ev = evaluate_corpus_predictions(docs, bio_diagnostics=bio_st)
    assert ev["overall"]["tp"] == 1
    assert ev["overall"]["fp"] == 1
    assert ev["overall"]["unscorable_predictions"]["missing_category_predictions"] == 1
    assert ev["overall"]["unscorable_predictions"]["unsupported_overlap_predictions"] == 1
    assert ev["overall"]["negative_document_fpr"]["reliable_negative_fpr"] == 1.0
    assert ev["overall"]["negative_document_fpr"]["category_restricted_negative_fpr"] == 0.0
    assert ev["by_document_length"]["long_multi_window"]["documents"] == 1


@pytest.mark.skipif(
    not (PII_DATA_DIR / "external/colab_training_bundle.zip").exists(),
    reason="External Colab bundle not present in this environment.",
)
def test_external_dataset_loader_split_guard_and_colab_bundle() -> None:
    with pytest.raises(ValueError, match="test splits are frozen"):
        load_pii_window_dataset(split="test_in_domain", subset="full")

    ds = load_pii_window_dataset(split="validation", subset="smoke", max_docs=5)
    assert len(ds.document_ids) == 5 and len(ds) >= 5
    # Verify metadata separation: dataset keys exist cleanly, collator keeps tensors clean
    collator = PIIDynamicCollator(pad_token_id=0, max_length=384)
    batch = collator([ds[0], ds[1]])
    assert set(batch.keys()) == {
        "input_ids", "attention_mask", "bio_labels", "supervision_mask",
        "allowed_label_masks", "sequence_lengths", "metadata",
    }

    # Verify bundle excludes test partitions & raw text
    zip_p = PII_DATA_DIR / "external/colab_training_bundle.zip"
    with zipfile.ZipFile(zip_p, "r") as zf:
        names = set(zf.namelist())
        assert "bundle/data/processed/train.parquet" in names
        assert "bundle/data/interim/validation_ground_truth.parquet" in names
        assert "bundle/data/interim/validated_records.parquet" not in names
        assert "bundle/data/reports/frozen_test_manifest.json" not in names
        assert not any("test_" in n or "raw/" in n or ".env" in n for n in names)
        manifest = json.loads(zf.read("bundle/bundle_manifest.json").decode("utf-8"))
        assert manifest["zero_test_data_verified"] is True
        assert "bundle/ml/pii/baseline.py" in names
        assert "bundle/data/reports/deterministic_baseline_validation.json" in names


def test_amp_overflow_recovery_zero_sup_and_fp32_strict_failure() -> None:
    from ml.pii.train import _execute_accumulated_optimizer_step

    class _TinyMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 8)
            self.head = torch.nn.Linear(8, len(BIO_LABELS))

        def forward(self, input_ids, attention_mask=None):
            class _O:
                pass
            o = _O()
            o.logits = self.head(self.emb(input_ids))
            return o

    # 1. Zero-supervision batch: optimizer and scheduler MUST NOT step
    mod = _TinyMod()
    before_w = mod.head.weight.detach().clone()
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-3, weight_decay=0.5)
    step_calls = 0

    class _Sched:
        def step(self):
            nonlocal step_calls
            step_calls += 1

    class _DisabledScaler:
        def is_enabled(self):
            return False

    zero_mb = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.tensor([[1, 1]]),
        "allowed_label_masks": torch.tensor([[0, 0]]),
        "supervision_mask": torch.tensor([[0, 0]]),
    }
    res0 = _execute_accumulated_optimizer_step(
        model=mod, optimizer=opt, scheduler=_Sched(), scaler=_DisabledScaler(),
        accum_batches=[zero_mb], device=torch.device("cpu"), use_fp16=False,
        max_grad_norm=1.0, consecutive_overflows=0, max_consecutive_overflows=4,
    )
    assert not res0["step_succeeded"] and res0["skip_reason"] == "zero_supervision"
    assert step_calls == 0
    assert torch.allclose(before_w, mod.head.weight)

    # 2. AMP GradScaler overflow recovery: step skipped, scale halved, scheduler NOT stepped!
    class _OverflowRecoveringScaler:
        def __init__(self) -> None:
            self._scale = 65536.0

        def is_enabled(self) -> bool:
            return True

        def scale(self, loss):
            return loss * self._scale

        def unscale_(self, optimizer) -> None:
            for p in optimizer.param_groups[0]["params"]:
                if p.grad is not None:
                    p.grad.mul_(float("inf"))  # simulate FP16 overflow

        def get_scale(self) -> float:
            return self._scale

        def step(self, optimizer) -> None:
            return  # Skips update on overflow

        def update(self) -> None:
            self._scale *= 0.5

    sup_mb = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.tensor([[1, 1]]),
        "allowed_label_masks": torch.tensor([[0, 1]]),
        "supervision_mask": torch.tensor([[0, 1]]),
    }
    amp_scaler = _OverflowRecoveringScaler()
    res_ov = _execute_accumulated_optimizer_step(
        model=mod, optimizer=opt, scheduler=_Sched(), scaler=amp_scaler,
        accum_batches=[sup_mb], device=torch.device("cpu"), use_fp16=False,
        max_grad_norm=1.0, consecutive_overflows=0, max_consecutive_overflows=4,
    )
    assert not res_ov["step_succeeded"] and res_ov["skip_reason"] == "amp_overflow_recovered"
    assert res_ov["new_scale"] == 32768.0
    assert res_ov["consecutive_overflows"] == 1
    assert step_calls == 0

    # Persistent consecutive overflows abort cleanly
    with pytest.raises(FloatingPointError, match="Persistent FP16 gradient overflow"):
        _execute_accumulated_optimizer_step(
            model=mod, optimizer=opt, scheduler=_Sched(), scaler=amp_scaler,
            accum_batches=[sup_mb], device=torch.device("cpu"), use_fp16=False,
            max_grad_norm=1.0, consecutive_overflows=3, max_consecutive_overflows=4,
        )

    # 3. FP32 strict non-finite gradient failure & safe infinite ignored logits in losses.py
    inf_logits = torch.tensor([[[float("inf")] * len(BIO_LABELS)]], requires_grad=True)
    l_safe, cnt_safe = compute_partial_label_loss(inf_logits, torch.tensor([[0]]), torch.tensor([[0]]))
    assert cnt_safe == 0 and torch.isfinite(l_safe) and float(l_safe.item()) == 0.0
    with pytest.raises(ValueError, match="out-of-range"):
        decode_bitmasks_to_boolean_tensor(torch.tensor([[1 << 20]]), num_labels=len(BIO_LABELS))
    with pytest.raises(ValueError, match="binary"):
        compute_partial_label_loss(torch.randn(1, 1, len(BIO_LABELS)), torch.tensor([[1]]), torch.tensor([[2]]))


def test_oversized_collator_rejection_and_unsupported_overlap_precision() -> None:
    collator = PIIDynamicCollator(pad_token_id=0, max_length=8)
    with pytest.raises(ValueError, match="Oversized window sequence"):
        collator([
            {
                "document_id": "d1", "window_index": 0, "num_windows": 1,
                "content_start_token": 0, "content_end_token": 8,
                "input_ids": list(range(10)), "attention_mask": [1] * 10,
                "bio_labels": [0] * 10, "supervision_mask": [1] * 10,
                "allowed_label_masks": [1] * 10,
                "token_char_starts": list(range(10)), "token_char_ends": list(range(1, 11)),
                "doc_token_indices": list(range(10)),
            }
        ])

    # Prediction overlapping BOTH a gold canonical entity (wrong label!) and an adjacent unsupported span
    # MUST be counted as FP, NOT excused as unscorable!
    ev = evaluate_corpus_predictions([
        {
            "document_id": "d_overlap_fp", "source_key": "gretel_finance", "is_negative": False, "num_windows": 1,
            "canonical_spans": [{"start": 10, "end": 20, "label": "PERSON"}],
            "unsupported_spans": [{"start": 19, "end": 26}],
            "missing_categories": [],
            "predicted_spans": [{"start": 10, "end": 22, "label": "BANK_ACCOUNT"}],
        }
    ])
    assert ev["overall"]["fp"] == 1
    assert ev["overall"]["fn"] == 1
    assert ev["overall"]["unscorable_predictions"]["total"] == 0

    # All-O prediction -> 0 recall; exact perfect prediction -> F1=1.0
    ev_perfect = evaluate_corpus_predictions([
        {
            "document_id": "d_perf", "source_key": "gretel_finance", "is_negative": False, "num_windows": 1,
            "canonical_spans": [{"start": 0, "end": 5, "label": "EMAIL"}],
            "unsupported_spans": [], "missing_categories": [],
            "predicted_spans": [{"start": 0, "end": 5, "label": "EMAIL"}],
        }
    ])
    assert ev_perfect["overall"]["micro_f1"] == 1.0

    ev_zero = evaluate_corpus_predictions([
        {
            "document_id": "d_all_o", "source_key": "gretel_finance", "is_negative": False, "num_windows": 1,
            "canonical_spans": [{"start": 0, "end": 5, "label": "EMAIL"}],
            "unsupported_spans": [], "missing_categories": [],
            "predicted_spans": [],
        }
    ])
    assert ev_zero["overall"]["recall"] == 0.0 and ev_zero["overall"]["micro_f1"] == 0.0


def test_complete_checkpoint_resume_validation_and_notebook_contract(tmp_path: Path) -> None:
    from ml.pii.train import _save_resume_checkpoint

    tiny_cfg = DistilBertConfig(
        vocab_size=64, max_position_embeddings=32, sinusoidal_pos_embds=False,
        n_layers=2, n_heads=2, dim=32, hidden_dim=64,
        num_labels=len(BIO_LABELS), id2label={i: l for i, l in ID_TO_LABEL.items()}, label2id=dict(LABEL_TO_ID),
    )
    tiny_model = DistilBertForTokenClassification(tiny_cfg)
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    # 1. Incomplete resume checkpoint (optimizer state only, no model.safetensors) must fail loudly
    bad_ckpt = tmp_path / "bad_ckpt"
    bad_ckpt.mkdir()
    torch.save({"global_step": 3}, bad_ckpt / "trainer_state.pt")
    with pytest.raises(FileNotFoundError, match="refusing to load optimizer state"):
        train_distilbert_pii(
            PIITrainingConfig(output_dir=str(tmp_path / "out"), data_dir=str(tmp_path), resume_from_checkpoint=str(bad_ckpt), device="cpu")
        )

    # 2. Valid resume checkpoint compatibility mismatch (fp16 mismatch) rejects loudly
    good_ckpt = tmp_path / "good_ckpt"
    cfg_orig = PIITrainingConfig(output_dir=str(tmp_path / "out"), data_dir=str(tmp_path), fp16=False, device="cpu")
    _save_resume_checkpoint(
        resume_dir=good_ckpt, model=tiny_model, optimizer=opt, scheduler=sched, scaler=scaler,
        config=cfg_orig, dataset_fingerprints={}, state_payload={"global_step": 1, "epoch": 1, "batch_in_epoch": 1, "best_micro_f1": 0.2, "best_val_loss": 1.0, "no_improve_evals": 0, "history": []},
    )
    assert (good_ckpt / "model.safetensors").exists() and (good_ckpt / "trainer_state.pt").exists()
    with pytest.raises(ValueError, match="precision mismatch"):
        train_distilbert_pii(
            PIITrainingConfig(output_dir=str(tmp_path / "out"), data_dir=str(tmp_path), fp16=True, device="cpu", resume_from_checkpoint=str(good_ckpt))
        )

    # 3. Verify synchronized Colab notebook contract (FP32 default, consistent eval fp16, RUN_FULL_TRAINING=False, empty outputs, export manifests)
    nb_path = Path("notebooks/DocuSafe_PII_Training.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 16
    assert "widgets" not in nb.get("metadata", {})
    sources = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "OPTIONAL_ENABLE_FP16 = False" in sources
    assert "fp16=OPTIONAL_ENABLE_FP16" in sources
    assert "use_fp16=BASE_CFG['fp16']" in sources
    assert "RUN_FULL_TRAINING = False" in sources
    assert "RUN_FULL_TRAINING = True" not in sources
    assert "SMOKE_GATE_PASSED" in sources
    assert "development_target_report.json" in sources
    assert "export_checksums.json" in sources
    assert "colab_trained_pii_artifacts.zip.sha256" in sources
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
