"""Lightweight, generalizable document structural evidence checks for Stage 1 classification.

Supplements the frozen TF-IDF + Logistic Regression model with multi-signal structural
evidence for Letter, Resume, and Form disambiguation without hardcoding documents or
fabricating probabilities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Letter correspondence signals (general formatting & communicative structure)
# ---------------------------------------------------------------------------
_SALUTATION_RE = re.compile(
    r"(?im)^\s*(?:"
    r"dear\s+(?:sir|madam|mr\.?|ms\.?|mrs\.?|dr\.?|prof\.?|hiring\s+manager|recruiter|committee|team|member|applicant|[a-z][a-z.'\-\[\]\s]{1,45})[,:]?"
    r"|to\s+whom\s+it\s+may\s+concern[:,]?"
    r"|respected\s+(?:sir|madam|dean|principal|chair)[,:]?"
    r"|greetings[,:]?"
    r")\s*$"
)
_SALUTATION_INLINE_RE = re.compile(
    r"(?im)^\s*(?:dear\s+(?:sir|madam|mr\.?|ms\.?|mrs\.?|dr\.?|hiring\s+manager|[a-z][a-z.'\-]{1,25}(?:\s+[a-z][a-z.'\-]{1,25}){0,2})[,:]|to\s+whom\s+it\s+may\s+concern[,:])"
)
_CLOSING_RE = re.compile(
    r"(?im)^\s*(?:"
    r"sincerely(?:\s+yours)?"
    r"|yours\s+(?:truly|sincerely|faithfully)"
    r"|(?:best|warm|kind)\s+regards"
    r"|respectfully(?:\s+submitted)?"
    r"|cordially(?:\s+yours)?"
    r"|regards"
    r"|on\s+behalf\s+of\s+the\s+[a-z0-9\s.'-]{3,40}"
    r"|for\s+the\s+commission"
    r")\s*[,:]?\s*$"
)
_SUBJECT_HEADER_RE = re.compile(
    r"(?im)^\s*(?:re|subject|ref|reference|attn|attention)\s*:\s*\S+"
    r"|^\s*advisory\s+opinion\s*(?:no\.?|#|\d)"
)
_DELIVERY_HEADER_RE = re.compile(
    r"(?im)^\s*(?:certified\s+mail|via\s+(?:email|electronic\s+mail|courier)|from\s*:|to\s*:|cc\s*:)"
)
_LETTER_PROSE_RE = re.compile(
    r"(?i)\b(?:"
    r"thank\s+you\s+for\s+(?:your\s+)?(?:letter|correspondence|inquiry|request|application|time|interest)"
    r"|i\s+am\s+writing\s+to\b"
    r"|we\s+are\s+(?:writing|pleased)\s+to\b"
    r"|please\s+(?:find\s+(?:attached|enclosed)|be\s+advised|let\s+(?:me|us)\s+know)"
    r"|in\s+response\s+to\s+your\b"
    r"|i\s+look\s+forward\s+to\s+(?:hearing|speaking|discussing)"
    r"|should\s+you\s+have\s+any\s+questions"
    r"|this\s+letter\s+(?:confirms|serves\s+as|is\s+to)"
    r"|we\s+are\s+responding\s+to\s+your"
    r")\b"
)

# ---------------------------------------------------------------------------
# Resume / CV structural signals
# ---------------------------------------------------------------------------
_RESUME_EDU_HEAD_RE = re.compile(
    r"(?im)^\s*(?:education|academic\s+background|educational\s+qualifications|academics)\b[:\s]*$"
)
_RESUME_DEGREE_RE = re.compile(
    r"(?i)\b(?:bachelor\s+of|master\s+of|b\.?\s*tech|m\.?\s*tech|b\.?\s*sc|m\.?\s*sc|b\.?e\.|m\.?b\.?a|ph\.?\s*d|cgpa|gpa\s*:)\b"
)
_RESUME_EXP_HEAD_RE = re.compile(
    r"(?im)^\s*(?:work\s+experience|professional\s+experience|experience|employment\s+history|career\s+history|internships?)\b[:\s]*$"
)
_RESUME_SKILLS_HEAD_RE = re.compile(
    r"(?im)^\s*(?:skills|technical\s+skills|core\s+competencies|key\s+skills|technologies|technical\s+proficiencies|tools\s*(?:&|and)\s*technologies)\b[:\s]*$"
)
_RESUME_PROJ_CERT_HEAD_RE = re.compile(
    r"(?im)^\s*(?:projects|key\s+projects|academic\s+projects|certifications|licenses\s*(?:&|and)\s*certifications|achievements|awards|professional\s+summary|profile\s+summary|technical\s+summary|career\s+objective)\b[:\s]*$"
)
_RESUME_TIMELINE_RE = re.compile(
    r"(?i)\b(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2}\s*[-–to]+\s*(?:(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2}|present|current|till\s+date)\b"
)

# ---------------------------------------------------------------------------
# Form structural signals (avoiding hardcoding individual agency forms)
# ---------------------------------------------------------------------------
_FORM_CHECKBOX_RE = re.compile(r"(?:\[\s*\]|\(\s*\)|☐|☑|□|■)")
_FORM_MARKER_RE = re.compile(
    r"(?i)(?:"
    r"\bcheck\s+(?:here|one|box|all\s+that\s+apply)\b"
    r"|\bdo\s+not\s+write\s+(?:in\s+this\s+space|below)\b"
    r"|\bfor\s+(?:official|office|internal)\s+use\s+only\b"
    r"|\bplease\s+(?:print\s+or\s+type|fill\s+out|complete\s+all\s+fields)\b"
    r"|\bsignature\s+of\s+(?:applicant|taxpayer|claimant)\b"
    r"|\bomb\s+no\.?"
    r"|\byes\s*/\s*no\b|\byes\s+no\b"
    r"|\battach\s+copy\b|\benter\s+(?:amount|total|name|date|line)\b"
    r")"
)
_FORM_HEADER_RE = re.compile(
    r"(?im)^\s*(?:form\s+[a-z0-9-]{1,12}|application\s+form|registration\s+form|enrollment\s+form)\b"
)


@dataclass(frozen=True)
class StructuralAssessment:
    """Non-identifying structural evidence extracted from cleaned document text."""

    letter_signals: tuple[str, ...]
    resume_signals: tuple[str, ...]
    form_signals: tuple[str, ...]
    letter_score: int
    resume_score: int
    form_score: int
    strong_letter_structure: bool
    strong_resume_structure: bool
    strong_form_structure: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "letter_signals": list(self.letter_signals),
            "resume_signals": list(self.resume_signals),
            "form_signals": list(self.form_signals),
            "letter_score": self.letter_score,
            "resume_score": self.resume_score,
            "form_score": self.form_score,
            "strong_letter_structure": self.strong_letter_structure,
            "strong_resume_structure": self.strong_resume_structure,
            "strong_form_structure": self.strong_form_structure,
        }


def analyze_document_structure(text: str) -> StructuralAssessment:
    """Extract independent multi-signal structural indicators for Letter, Resume, and Form."""
    if not text or not text.strip():
        return StructuralAssessment((), (), (), 0, 0, 0, False, False, False)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    head_block = "\n".join(lines[:35])
    tail_block = "\n".join(lines[-25:])
    head_tail_check_text = head_block if len(lines) <= 35 else f"{head_block}\n{tail_block}"

    letter_sigs: list[str] = []
    if _SALUTATION_RE.search(head_block) or _SALUTATION_INLINE_RE.search(head_block):
        letter_sigs.append("salutation")
    if _CLOSING_RE.search(tail_block):
        letter_sigs.append("closing_signature")
    if _SUBJECT_HEADER_RE.search(head_block):
        letter_sigs.append("subject_header")
    if _DELIVERY_HEADER_RE.search(head_block):
        letter_sigs.append("sender_recipient_header")
    if _LETTER_PROSE_RE.search(text):
        letter_sigs.append("correspondence_prose")

    # Paragraph narrative check (multiple >=65-char prose lines ending with punctuation)
    prose_paragraphs = sum(1 for ln in lines if len(ln) >= 65 and ln[-1:] in (".", "!", "?"))
    if prose_paragraphs >= 3 and ("salutation" in letter_sigs or "closing_signature" in letter_sigs or "subject_header" in letter_sigs):
        letter_sigs.append("narrative_paragraphs")

    resume_sigs: list[str] = []
    if _RESUME_EDU_HEAD_RE.search(text) or _RESUME_DEGREE_RE.search(text):
        resume_sigs.append("education_section")
    if _RESUME_EXP_HEAD_RE.search(text):
        resume_sigs.append("work_experience_section")
    if _RESUME_SKILLS_HEAD_RE.search(text):
        resume_sigs.append("skills_section")
    if _RESUME_PROJ_CERT_HEAD_RE.search(text):
        resume_sigs.append("projects_or_certifications_section")
    if len(_RESUME_TIMELINE_RE.findall(text)) >= 1:
        resume_sigs.append("employment_or_edu_timeline")

    form_sigs: list[str] = []
    if len(_FORM_CHECKBOX_RE.findall(text)) >= 2:
        form_sigs.append("checkbox_fields")
    marker_hits = len(_FORM_MARKER_RE.findall(text))
    if marker_hits >= 2:
        form_sigs.append("fillable_form_directives")
    elif marker_hits == 1 and _FORM_HEADER_RE.search(head_tail_check_text):
        form_sigs.append("fillable_form_directives")
    if _FORM_HEADER_RE.search(head_block):
        form_sigs.append("form_title_header")

    letter_score = len(letter_sigs)
    resume_score = len(resume_sigs)
    form_score = len(form_sigs)

    # Multi-signal thresholds (never trigger on a single isolated word)
    has_sal_or_close = ("salutation" in letter_sigs) or ("closing_signature" in letter_sigs)
    strong_letter = (letter_score >= 3 and has_sal_or_close) or (
        "salutation" in letter_sigs and ("closing_signature" in letter_sigs or "subject_header" in letter_sigs or "correspondence_prose" in letter_sigs)
    )
    strong_resume = resume_score >= 3 or (
        resume_score >= 2
        and ("work_experience_section" in resume_sigs or "skills_section" in resume_sigs)
        and "education_section" in resume_sigs
    )
    strong_form = form_score >= 2

    return StructuralAssessment(
        letter_signals=tuple(letter_sigs),
        resume_signals=tuple(resume_sigs),
        form_signals=tuple(form_sigs),
        letter_score=letter_score,
        resume_score=resume_score,
        form_score=form_score,
        strong_letter_structure=strong_letter,
        strong_resume_structure=strong_resume,
        strong_form_structure=strong_form,
    )


def evaluate_structural_conflict(
    *,
    candidate_class: str | None,
    accepted: bool,
    assessment: StructuralAssessment,
) -> dict[str, Any]:
    """Compare ML candidate prediction against multi-signal structural evidence.

    Preserves ML outputs untouched; only identifies strong conflicts, uncertainty,
    and Unknown abstention recommendations.
    """
    conflicts: list[str] = []
    reject_to_unknown = False
    recommend_manual_review = False

    if not candidate_class:
        return {
            "conflict_detected": False,
            "reject_to_unknown": False,
            "recommend_manual_review": False,
            "conflict_reasons": [],
            "advisory_note": None,
        }

    # 1. Ambiguous Letter + Resume signals co-occurring strongly
    if candidate_class in ("Letter", "Resume") and assessment.strong_letter_structure and assessment.strong_resume_structure:
        conflicts.append(
            f"ambiguous_letter_and_resume_structure(letter={list(assessment.letter_signals)}, resume={list(assessment.resume_signals)})"
        )
        recommend_manual_review = True

    # 2. ML predicted Form (often high-conf on unseen modern Letters!), but document has strong Letter structure and weak/no Form structure
    elif candidate_class == "Form" and assessment.strong_letter_structure and not assessment.strong_form_structure:
        conflicts.append(
            f"structural_conflict_letter_evidence_for_form_prediction(letter={list(assessment.letter_signals)})"
        )
        reject_to_unknown = True
        recommend_manual_review = True

    # 3. ML predicted Letter, but document has strong Resume section hierarchy and zero/weak Letter salutation/closing
    elif candidate_class == "Letter" and assessment.strong_resume_structure and not assessment.strong_letter_structure:
        conflicts.append(
            f"structural_conflict_resume_evidence_for_letter_prediction(resume={list(assessment.resume_signals)})"
        )
        reject_to_unknown = True
        recommend_manual_review = True

    # 4. ML predicted Resume, but document has strong Letter correspondence structure without strong Resume headings
    elif candidate_class == "Resume" and assessment.strong_letter_structure and not assessment.strong_resume_structure:
        conflicts.append(
            f"structural_conflict_letter_evidence_for_resume_prediction(letter={list(assessment.letter_signals)})"
        )
        reject_to_unknown = True
        recommend_manual_review = True

    advisory_note: str | None = None
    if conflicts:
        if reject_to_unknown:
            advisory_note = (
                f"Structural document cues strongly conflict with ML prediction '{candidate_class}'. "
                "Preserved original model score and routed to Unknown / manual confirmation."
            )
        else:
            advisory_note = (
                "Both correspondence (Letter) and CV/profile (Resume) structural signals are present; "
                "manual category confirmation is recommended."
            )

    return {
        "conflict_detected": bool(conflicts),
        "reject_to_unknown": reject_to_unknown if accepted else False,
        "recommend_manual_review": recommend_manual_review,
        "conflict_reasons": conflicts,
        "advisory_note": advisory_note,
    }
