"""Versioned source-to-canonical PII entity mappings and annotation completeness metadata.

Defines deterministic label mappings from approved public PII datasets into the 9 Stage 2
canonical categories without discarding unsupported annotations or conflating incomplete sources.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ml.pii.schema import PII_ENTITY_TYPES

MAPPING_SPEC_VERSION: str = "2.2.0"
SCHEMA_VERSION: str = "2.1.0"

_ADDRESS_SEP_RE = re.compile(r"^[\s,;/.-]{0,4}$")


@dataclass(frozen=True)
class SourceMappingSpec:
    """Versioned schema and completeness specification for a Stage 2 dataset source."""

    source_key: str
    dataset_name: str
    publisher: str
    source_url: str
    license_name: str
    academic_permitted: bool
    redistribution_notes: str
    origin_type: str  # "synthetic", "genuine", or "mixed"
    offset_convention: str
    supported_canonical: tuple[str, ...]
    unannotated_canonical: tuple[str, ...]
    suitable_for_full_training: bool
    empty_spans_reliable_negative: bool
    label_map: MappingProxyType[str, str | None]
    phase23_supervision_note: str


# Mapping dictionaries: mapped value is one of PII_ENTITY_TYPES, or None -> explicitly preserved
# in `unsupported_annotations` (never mapped silently to 'O' during training loss!).
NEMOTRON_LABEL_MAP: MappingProxyType[str, str | None] = MappingProxyType(
    {
        "first_name": "PERSON",
        "last_name": "PERSON",
        "email": "EMAIL",
        "phone_number": "PHONE",
        "fax_number": "PHONE",
        "street_address": "ADDRESS",
        "date_of_birth": "DOB",
        "ssn": "ID_NUMBER",
        "certificate_license_number": "ID_NUMBER",
        "employee_id": "ID_NUMBER",
        "customer_id": "ID_NUMBER",
        "medical_record_number": "ID_NUMBER",
        "health_plan_beneficiary_number": "ID_NUMBER",
        "unique_id": "ID_NUMBER",
        "national_id": "ID_NUMBER",
        "driver_license_number": "ID_NUMBER",
        "passport_number": "PASSPORT",
        "account_number": "BANK_ACCOUNT",
        "bank_routing_number": "BANK_ACCOUNT",
        "swift_bic": "BANK_ACCOUNT",
        "iban": "BANK_ACCOUNT",
        "credit_debit_card": "CREDIT_CARD",
        # Explicitly preserved unsupported / context / quasi-identifier labels
        "company_name": None,
        "city": None,
        "state": None,
        "country": None,
        "county": None,
        "postcode": None,
        "date": None,
        "date_time": None,
        "time": None,
        "age": None,
        "gender": None,
        "occupation": None,
        "education_level": None,
        "employment_status": None,
        "language": None,
        "race_ethnicity": None,
        "religious_belief": None,
        "political_view": None,
        "sexuality": None,
        "blood_type": None,
        "biometric_identifier": None,
        "cvv": None,
        "pin": None,
        "password": None,
        "user_name": None,
        "api_key": None,
        "ipv4": None,
        "ipv6": None,
        "mac_address": None,
        "http_cookie": None,
        "url": None,
        "coordinate": None,
        "device_identifier": None,
        "vehicle_identifier": None,
        "license_plate": None,
        "tax_id": None,
    }
)

GRETEL_FINANCE_LABEL_MAP: MappingProxyType[str, str | None] = MappingProxyType(
    {
        "name": "PERSON",
        "first_name": "PERSON",
        "last_name": "PERSON",
        "email": "EMAIL",
        "phone_number": "PHONE",
        "street_address": "ADDRESS",
        "date_of_birth": "DOB",
        "ssn": "ID_NUMBER",
        "driver_license_number": "ID_NUMBER",
        "employee_id": "ID_NUMBER",
        "customer_id": "ID_NUMBER",
        "passport_number": "PASSPORT",
        "iban": "BANK_ACCOUNT",
        "bban": "BANK_ACCOUNT",
        "bank_routing_number": "BANK_ACCOUNT",
        "swift_bic_code": "BANK_ACCOUNT",
        "credit_card_number": "CREDIT_CARD",
        # Explicitly preserved unsupported labels
        "company": None,
        "date": None,
        "date_time": None,
        "time": None,
        "account_pin": None,
        "credit_card_security_code": None,
        "api_key": None,
        "password": None,
        "user_name": None,
        "ipv4": None,
        "ipv6": None,
        "local_latlng": None,
        "tax_id": None,
    }
)

OPENPII_LABEL_MAP: MappingProxyType[str, str | None] = MappingProxyType(
    {
        "GIVENNAME": "PERSON",
        "SURNAME": "PERSON",
        "EMAIL": "EMAIL",
        "TELEPHONENUM": "PHONE",
        # Note: BUILDINGNUM/STREET/CITY/ZIPCODE handled via reproducible contiguous merge policy;
        # standalone CITY/ZIPCODE without street anchor remain unsupported (None).
        "STREET": "ADDRESS",
        "BUILDINGNUM": "ADDRESS",
        "CITY": None,
        "ZIPCODE": None,
        "SOCIALNUM": "ID_NUMBER",
        "IDCARDNUM": "ID_NUMBER",
        "DRIVERLICENSENUM": "ID_NUMBER",
        "PASSPORTNUM": "PASSPORT",
        "CREDITCARDNUMBER": "CREDIT_CARD",
        # Unsupported or conflated labels (DATE conflates DOB & ordinary dates -> NEVER -> DOB!)
        "DATE": None,
        "TIME": None,
        "AGE": None,
        "TITLE": None,
        "GENDER": None,
        "SEX": None,
        "TAXNUM": None,
    }
)

MASKARA_LABEL_MAP: MappingProxyType[str, str | None] = MappingProxyType(
    {
        "PERSON_NAME": "PERSON",
        "EMAIL": "EMAIL",
        "PHONE": "PHONE",
        "ADDRESS": "ADDRESS",
        "DATE_OF_BIRTH": "DOB",
        "SSN": "ID_NUMBER",
        "DRIVER_LICENSE": "ID_NUMBER",
        "PASSPORT": "PASSPORT",
        "CREDIT_CARD": "CREDIT_CARD",
        # Explicitly deferred Indian & credential categories preserved as unsupported
        "AADHAAR": None,
        "PAN_CARD": None,
        "UPI_ID": None,
        "USERNAME": None,
        "PASSWORD": None,
        "API_KEY": None,
        "IP_ADDRESS": None,
        "VEHICLE_REG": None,
    }
)

SOURCE_SPECS: MappingProxyType[str, SourceMappingSpec] = MappingProxyType(
    {
        "nemotron_pii": SourceMappingSpec(
            source_key="nemotron_pii",
            dataset_name="nvidia/Nemotron-PII",
            publisher="NVIDIA Corporation",
            source_url="https://huggingface.co/datasets/nvidia/Nemotron-PII",
            license_name="CC-BY-4.0",
            academic_permitted=True,
            redistribution_notes="Permitted under CC-BY-4.0 with NVIDIA attribution; synthetic persona-grounded records.",
            origin_type="synthetic",
            offset_convention="unicode_char_half_open_[start,end)",
            supported_canonical=tuple(c for c in PII_ENTITY_TYPES if c != "PASSPORT"),
            unannotated_canonical=("PASSPORT",),
            suitable_for_full_training=True,
            empty_spans_reliable_negative=True,
            label_map=NEMOTRON_LABEL_MAP,
            phase23_supervision_note=(
                "PASSPORT labels are absent or unverified in inspected Nemotron-PII samples; "
                "Phase 2.3 masks explicit unsupported spans and excludes PASSPORT negative penalty on Nemotron-only shards if absent."
            ),
        ),
        "gretel_finance": SourceMappingSpec(
            source_key="gretel_finance",
            dataset_name="gretelai/synthetic_pii_finance_multilingual",
            publisher="Gretel AI",
            source_url="https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual",
            license_name="Apache-2.0",
            academic_permitted=True,
            redistribution_notes="Permitted under Apache-2.0; English financial subset only.",
            origin_type="synthetic",
            offset_convention="unicode_char_half_open_[start,end)",
            supported_canonical=PII_ENTITY_TYPES,
            unannotated_canonical=(),
            suitable_for_full_training=True,
            empty_spans_reliable_negative=True,
            label_map=GRETEL_FINANCE_LABEL_MAP,
            phase23_supervision_note=(
                "All 9 canonical entity classes supported; mask only explicit unsupported spans "
                "(e.g., company, date, account_pin) with -100 during BIO loss computation."
            ),
        ),
        "openpii_1m": SourceMappingSpec(
            source_key="openpii_1m",
            dataset_name="ai4privacy/pii-masking-openpii-1m",
            publisher="Ai4Privacy / Ai Suisse SA",
            source_url="https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m",
            license_name="CC-BY-4.0 (card README; YAML other)",
            academic_permitted=True,
            redistribution_notes="Evaluation-only English validation slice; synthetic PII only with Ai4Privacy attribution.",
            origin_type="synthetic",
            offset_convention="unicode_char_half_open_[start,end)",
            supported_canonical=("PERSON", "EMAIL", "PHONE", "ADDRESS", "ID_NUMBER", "PASSPORT", "CREDIT_CARD"),
            unannotated_canonical=("DOB", "BANK_ACCOUNT"),
            suitable_for_full_training=False,
            empty_spans_reliable_negative=False,
            label_map=OPENPII_LABEL_MAP,
            phase23_supervision_note=(
                "Unseen-publisher evaluation only (test_source_heldout). Incomplete for DOB (conflated into DATE) "
                "and BANK_ACCOUNT; evaluate strictly over the 7 annotated categories."
            ),
        ),
        "maskara_indian": SourceMappingSpec(
            source_key="maskara_indian",
            dataset_name="somukandula/maskara-indian-pii-200k",
            publisher="Somu Kandula",
            source_url="https://huggingface.co/datasets/somukandula/maskara-indian-pii-200k",
            license_name="MIT",
            academic_permitted=True,
            redistribution_notes="MIT synthetic template_disjoint_eval only (real_world_eval excluded); stress eval only.",
            origin_type="synthetic",
            offset_convention="unicode_char_half_open_[start,end)",
            supported_canonical=("PERSON", "EMAIL", "PHONE", "ADDRESS", "DOB", "ID_NUMBER", "PASSPORT", "CREDIT_CARD"),
            unannotated_canonical=("BANK_ACCOUNT",),
            suitable_for_full_training=False,
            empty_spans_reliable_negative=False,
            label_map=MASKARA_LABEL_MAP,
            phase23_supervision_note=(
                "Isolated Indian-format/Hinglish stress evaluation only (test_indian_stress). Retains AADHAAR, PAN_CARD, "
                "UPI_ID in unsupported_annotations for future deterministic rule evaluation; excludes BANK_ACCOUNT metric."
            ),
        ),
    }
)


def merge_contiguous_openpii_address_spans(
    text: str,
    raw_spans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministically merge adjacent OpenPII address sub-components anchored by STREET/BUILDINGNUM.

    Standalone CITY or ZIPCODE mentions without an adjacent STREET/BUILDINGNUM remain unsupported.
    """
    addr_tags = {"BUILDINGNUM", "STREET", "CITY", "ZIPCODE"}
    anchor_tags = {"BUILDINGNUM", "STREET"}

    other: list[dict[str, Any]] = []
    addr_cands: list[dict[str, Any]] = []
    for sp in raw_spans:
        if str(sp.get("label", "")) in addr_tags:
            addr_cands.append(dict(sp))
        else:
            other.append(dict(sp))

    addr_cands.sort(key=lambda s: (int(s["start"]), int(s["end"])))
    clusters: list[list[dict[str, Any]]] = []
    for sp in addr_cands:
        if not clusters:
            clusters.append([sp])
            continue
        prev = clusters[-1][-1]
        gap = text[int(prev["end"]) : int(sp["start"])]
        if int(sp["start"]) >= int(prev["end"]) and _ADDRESS_SEP_RE.match(gap):
            clusters[-1].append(sp)
        else:
            clusters.append([sp])

    merged: list[dict[str, Any]] = list(other)
    for grp in clusters:
        labels_in_grp = {str(x["label"]) for x in grp}
        if labels_in_grp & anchor_tags:
            st = int(grp[0]["start"])
            en = int(grp[-1]["end"])
            merged.append(
                {
                    "start": st,
                    "end": en,
                    "label": "STREET" if "STREET" in labels_in_grp else "BUILDINGNUM",
                    "raw_components": [str(x["label"]) for x in grp],
                    "text": text[st:en],
                }
            )
        else:
            merged.extend(grp)

    merged.sort(key=lambda s: (int(s["start"]), int(s["end"])))
    return merged


def map_source_label(source_key: str, raw_label: str) -> tuple[str | None, bool]:
    """Map raw source entity label to canonical PII category.

    Returns (canonical_or_none, recognized_in_spec).
    """
    spec = SOURCE_SPECS[source_key]
    norm = raw_label.strip()
    if norm in spec.label_map:
        return spec.label_map[norm], True
    low = norm.lower()
    if low in spec.label_map:
        return spec.label_map[low], True
    return None, False
