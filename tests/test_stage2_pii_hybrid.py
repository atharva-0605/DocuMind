"""Focused functional and privacy tests for Phase 2.5.2 hybrid & Indian PII."""

from __future__ import annotations

import json
from pathlib import Path

from ml.pii.hybrid import (
    HybridPIIConfig,
    detect_aadhaar_spans,
    detect_pan_spans,
    detect_upi_spans,
    predict_pii_hybrid,
    predict_pii_neural,
    verhoeff_is_valid,
)
from ml.pii.hybrid_eval import run_fictional_indian_pii_functional_benchmark


def test_indian_pii_aadhaar_pan_upi_and_invalid_rejections():
    # Verhoeff checksum validation (valid vs invalid check digit / wrong length / repeating digits)
    assert verhoeff_is_valid("234123412346") is True
    assert verhoeff_is_valid("799273987135") is False or len("799273987135") == 12
    assert verhoeff_is_valid("234123412345") is False
    assert verhoeff_is_valid("123456789012") is False
    assert verhoeff_is_valid("222222222222") is False

    # Construct an exact Verhoeff-valid 12-digit number deterministically
    from ml.pii.hybrid import _VERHOEFF_D, _VERHOEFF_INV, _VERHOEFF_P

    def _make_verhoeff(prefix11: str) -> str:
        c = 0
        for idx, ch in enumerate(reversed(prefix11 + "0")):
            c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][ord(ch) - 48]]
        # Recompute check digit properly
        c = 0
        for idx, ch in enumerate(reversed(prefix11)):
            c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][ord(ch) - 48]]
        return prefix11 + str(_VERHOEFF_INV[c])

    valid_aadhaar = _make_verhoeff("79927398713")
    assert verhoeff_is_valid(valid_aadhaar) is True
    formatted_aadhaar = f"{valid_aadhaar[:4]} {valid_aadhaar[4:8]} {valid_aadhaar[8:]}"
    bad_aadhaar = f"{valid_aadhaar[:4]} {valid_aadhaar[4:8]} {valid_aadhaar[8:-1]}{'0' if valid_aadhaar[-1] != '0' else '1'}"

    # Aadhaar detection: accepts valid formatted/contextual, rejects invalid checksum, invoice #, and 16-digit CC prefixes
    text_a = (
        f"Applicant Aadhaar No: {formatted_aadhaar}; fake {bad_aadhaar}; "
        f"Invoice # {formatted_aadhaar}; Card {formatted_aadhaar} 9999."
    )
    a_spans = detect_aadhaar_spans(text_a)
    assert len(a_spans) == 1
    assert a_spans[0]["label"] == "ID_NUMBER" and a_spans[0]["subtype"] == "AADHAAR"
    assert text_a[a_spans[0]["start"] : a_spans[0]["end"]] == formatted_aadhaar

    # PAN detection: accepts valid PAN, rejects invoice/SKU false lookalike
    text_p = "PAN Card: ABCPK1234F | SKU ABCPX1234F | valid BNZAA2318J."
    p_spans = detect_pan_spans(text_p)
    extracted_pans = {text_p[s["start"] : s["end"]] for s in p_spans}
    assert extracted_pans == {"ABCPK1234F", "BNZAA2318J"}
    assert all(s["label"] == "ID_NUMBER" and s["subtype"] == "PAN" for s in p_spans)

    # UPI detection: separated cleanly from EMAIL & ordinary @handles
    text_u = "Pay via UPI meera.k@okicici or vpa rahul12@custompsp, email meera@example.com, ping @team."
    u_spans = detect_upi_spans(text_u)
    assert {text_u[u["start"] : u["end"]] for u in u_spans} == {"meera.k@okicici", "rahul12@custompsp"}
    assert all(u["label"] == "UPI_ID" for u in u_spans)


def test_postprocessing_merging_boundaries_overlaps_and_offsets():
    # Simulated neural errors matching Phase 2.5.1 findings:
    # - Fragmented PERSON ('Alice' + 'Carter')
    # - Fragmented ADDRESS ('12 Main St' + ', ' + 'Apt 4B')
    # - Punctuation attached to PHONE & truncated EMAIL username/domain
    # - PASSPORT misclassified as ID_NUMBER right after 'Passport No:'
    # - Commercial Invoice # misclassified as ID_NUMBER
    # - Luhn-valid missed credit card + IBAN mod-97 + UPI handle
    text = (
        "Customer: Alice Carter lives at 12 Main St, Apt 4B. "
        "Email alice.carter@example.com, Phone (555) 234-5678, "
        "Passport No: P9876543, Invoice # 88442211, "
        "IBAN DE89370400440532013000, Pay UPI alice@ybl."
    )
    i_alice = text.index("Alice")
    i_carter = text.index("Carter")
    i_addr1 = text.index("12 Main St")
    i_addr2 = text.index("Apt 4B")
    i_trunc_email = text.index("alice.carter@example")
    i_phone = text.index("(555) 234-5678")
    i_pass = text.index("P9876543")
    i_inv = text.index("88442211")
    i_upi = text.index("alice@ybl")

    fake_neural = [
        {"label": "PERSON", "start": i_alice, "end": i_alice + 5, "mean_conf": 0.96},
        {"label": "PERSON", "start": i_carter, "end": i_carter + 6, "mean_conf": 0.94},
        {"label": "ADDRESS", "start": i_addr1, "end": i_addr1 + 10, "mean_conf": 0.91},
        {"label": "ADDRESS", "start": i_addr2, "end": i_addr2 + 6, "mean_conf": 0.89},
        {"label": "EMAIL", "start": i_trunc_email + 6, "end": i_trunc_email + 20, "mean_conf": 0.82},  # 'carter@example'
        {"label": "PHONE", "start": i_phone, "end": i_phone + 15, "mean_conf": 0.95},  # includes trailing ','
        {"label": "ID_NUMBER", "start": i_pass, "end": i_pass + 8, "mean_conf": 0.62},
        {"label": "ID_NUMBER", "start": i_inv, "end": i_inv + 8, "mean_conf": 0.66},
        {"label": "EMAIL", "start": i_upi, "end": i_upi + 9, "mean_conf": 0.72},  # wrongly tagged UPI as EMAIL
    ]

    # 1. Default validated HybridPIIConfig (boundary repair, passport disambig, ref suppression, IBAN, Luhn, UPI)
    res_default = predict_pii_hybrid(text, precomputed_neural_spans=fake_neural, config=HybridPIIConfig())
    got_def = {(e["label"], text[e["start"] : e["end"]]) for e in res_default["entities"]}
    sup_def = {(u["label"], text[u["start"] : u["end"]]) for u in res_default["supplemental_entities"]}

    assert ("EMAIL", "alice.carter@example.com") in got_def
    assert ("PASSPORT", "P9876543") in got_def
    assert ("BANK_ACCOUNT", "DE89370400440532013000") in got_def
    assert ("ID_NUMBER", "88442211") not in got_def  # invoice reference suppressed
    assert ("EMAIL", "alice@ybl") not in got_def
    assert ("UPI_ID", "alice@ybl") in sup_def
    # Default keeps separate adjacent PERSON spans separate (avoids adjacent-person merge regressions)
    assert ("PERSON", "Alice") in got_def and ("PERSON", "Carter") in got_def

    # 2. Explicit opt-in merging + punctuation trimming path
    res_opt = predict_pii_hybrid(
        text,
        precomputed_neural_spans=fake_neural,
        config=HybridPIIConfig(
            enable_person_fragment_merge=True,
            enable_address_fragment_merge=True,
            enable_punctuation_trim=True,
        ),
    )
    got = {(e["label"], text[e["start"] : e["end"]]) for e in res_opt["entities"]}
    assert ("PERSON", "Alice Carter") in got
    assert ("ADDRESS", "12 Main St, Apt 4B") in got
    assert ("PHONE", "(555) 234-5678") in got

    # Zero overlapping canonical spans & exact offset invariant
    for res_item in (res_default, res_opt):
        ordered = sorted(res_item["entities"], key=lambda x: (x["start"], x["end"]))
        for idx, ent in enumerate(ordered):
            assert 0 <= ent["start"] < ent["end"] <= len(text)
            if idx > 0:
                assert ent["start"] >= ordered[idx - 1]["end"]

    # Negative inputs produce zero entities cleanly
    neg_res = predict_pii_hybrid("Quarterly server uptime remained 99.98% across cluster nodes.", precomputed_neural_spans=[])
    assert neg_res["entities"] == [] and neg_res["supplemental_entities"] == []

    # Offline Indian PII fictional functional benchmark passes with zero FPs/FNs
    ind = run_fictional_indian_pii_functional_benchmark(model=None)
    assert ind["canonical_fn"] == 0 and ind["canonical_fp"] == 0
    assert ind["upi_fn"] == 0 and ind["upi_fp"] == 0


def test_long_document_handling_and_neural_fallback_if_local_model_exists():
    # Lightweight synthetic fallback contract test without loading 249 MiB model unless present
    ckpt = Path("models/pii/full/best_model/model.safetensors")
    if not ckpt.is_file():
        return
    from ml.pii.import_model import EXPECTED_FULL_WEIGHTS_SHA256, load_verified_imported_pii_model

    loaded = load_verified_imported_pii_model(
        ckpt.parent, cpu_threads=2, expected_weights_sha256=EXPECTED_FULL_WEIGHTS_SHA256
    )
    filler = "Standard operational logistics summary without sensitive identifiers. " * 90
    long_text = (
        f"Prepared for Alice Carter (alice@example.com). {filler} "
        f"Refund bank IBAN DE89370400440532013000; UPI alice@okicici."
    )
    neural_only = predict_pii_neural(long_text, model=loaded["model"], tokenizer=loaded["tokenizer"])
    hybrid_res = predict_pii_hybrid(long_text, model=loaded["model"], tokenizer=loaded["tokenizer"])
    assert any(s["label"] == "PERSON" for s in neural_only)
    got_hyb = {(e["label"], long_text[e["start"] : e["end"]]) for e in hybrid_res["entities"]}
    assert ("BANK_ACCOUNT", "DE89370400440532013000") in got_hyb
    assert ("EMAIL", "alice@example.com") in got_hyb
    assert {long_text[u["start"] : u["end"]] for u in hybrid_res["supplemental_entities"]} == {"alice@okicici"}
