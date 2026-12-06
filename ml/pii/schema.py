"""Canonical Stage 2 sensitive entity schema and deterministic BIO label mappings.

Defines the curated 9-category initial schema grounded in verified public PII datasets,
stable BIO label/ID dictionaries, and explicit tracking of deferred/unsupported categories.
"""

from __future__ import annotations

from types import MappingProxyType

# 9 core sensitive entity categories supported reliably across primary Stage 2 datasets.
PII_ENTITY_TYPES: tuple[str, ...] = (
    "PERSON",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "DOB",
    "ID_NUMBER",
    "PASSPORT",
    "BANK_ACCOUNT",
    "CREDIT_CARD",
)

# Categories deferred from the Phase 2.1 primary learned schema due to inconsistent or
# missing supervision across general-document corpora (reassessed / hybrid-handled later).
DEFERRED_ENTITY_TYPES: tuple[str, ...] = (
    "TAX_ID",
    "USERNAME",
    "IP_ADDRESS",
    "DRIVING_LICENSE",
    "NATIONAL_ID",
    "AADHAAR",
    "PAN",
    "UPI_ID",
)

INDIAN_IDENTIFIER_NOTES: MappingProxyType[str, str] = MappingProxyType(
    {
        "AADHAAR": "Unsupported in global PII corpora (Nemotron-PII, Gretel Finance); synthetic Hinglish/JSON coverage only in somukandula/maskara-indian-pii-200k. Planned for deterministic Verhoeff+regex validation + conditional supplemental evaluation.",
        "PAN": "Unsupported in global PII corpora; supported deterministically via Stage 1 _PAN_RE ([A-Z]{5}[0-9]{4}[A-Z]) + conditional maskara-indian-pii-200k supplement.",
        "UPI_ID": "Unsupported in global PII corpora; syntax overlaps superficially with EMAIL ([id]@[handle]) without TLD; synthetic coverage only in maskara-indian-pii-200k.",
    }
)


def build_bio_labels(entity_types: tuple[str, ...] = PII_ENTITY_TYPES) -> tuple[str, ...]:
    """Build deterministic BIO tag sequence with 'O' pinned to index 0."""
    labels: list[str] = ["O"]
    for ent in entity_types:
        labels.append(f"B-{ent}")
        labels.append(f"I-{ent}")
    return tuple(labels)


BIO_LABELS: tuple[str, ...] = build_bio_labels(PII_ENTITY_TYPES)
LABEL_TO_ID: MappingProxyType[str, int] = MappingProxyType(
    {label: idx for idx, label in enumerate(BIO_LABELS)}
)
ID_TO_LABEL: MappingProxyType[int, str] = MappingProxyType(
    {idx: label for idx, label in enumerate(BIO_LABELS)}
)


def is_valid_bio_transition(prev_tag: str, curr_tag: str) -> bool:
    """Return True if transitioning from prev_tag -> curr_tag obeys strict BIO rules."""
    if curr_tag == "O" or curr_tag.startswith("B-"):
        return curr_tag == "O" or curr_tag[2:] in PII_ENTITY_TYPES
    if curr_tag.startswith("I-"):
        ent = curr_tag[2:]
        if ent not in PII_ENTITY_TYPES:
            return False
        return prev_tag in (f"B-{ent}", f"I-{ent}")
    return False
