# DocuSafe AI — Stage 2 Canonical PII Entity Schema & BIO Tagging Policy

> **Goal:** Define a focused **9-category core entity schema** (`19` BIO tags) grounded in verified dataset supervision, while documenting deferred and unsupported categories transparently.

---

## 1. Initial 9-Category Canonical Schema (`ml/pii/schema.py`)

| # | Canonical Entity | `B-` / `I-` IDs | Verified Dataset Supervision | Appropriate Detection Strategy |
|---:|---|---|---|---:|
| 1 | **`PERSON`** | `B-PERSON` (`1`), `I-PERSON` (`2`) | `Nemotron-PII` (`first_name`/`last_name`), `gretelai_finance` (`name`), `maskara` (`PERSON_NAME`), `openpii-1m` | Neural DistilBERT (primary) |
| 2 | **`EMAIL`** | `B-EMAIL` (`3`), `I-EMAIL` (`4`) | All primary datasets (`email`, `EMAIL`) | Neural + RFC-5322 regex validation |
| 3 | **`PHONE`** | `B-PHONE` (`5`), `I-PHONE` (`6`) | All primary datasets (`phone_number`, `TELEPHONENUM`, `PHONE`) | Neural + phone-digit/format check |
| 4 | **`ADDRESS`** | `B-ADDRESS` (`7`), `I-ADDRESS` (`8`) | `Nemotron-PII` (`street_address`), `gretelai_finance` (`street_address`), `maskara` (`ADDRESS`), `openpii` merged street blocks | Neural DistilBERT (primary) |
| 5 | **`DOB`** | `B-DOB` (`9`), `I-DOB` (`10`) | `Nemotron-PII` (`date_of_birth`), `gretelai_finance` (`date_of_birth`), `maskara` (`DATE_OF_BIRTH`) | Neural context (mandatory) + date check |
| 6 | **`ID_NUMBER`** | `B-ID_NUMBER` (`11`), `I-ID_NUMBER` (`12`) | `Nemotron-PII` (`ssn`/`medical_record_number`), `gretelai` (`ssn`/`driver_license_number`/`employee_id`/`customer_id`), `openpii` (`SOCIALNUM`/`IDCARDNUM`/`DRIVERLICENSENUM`) | Neural context + regex checks (SSN/DL) |
| 7 | **`PASSPORT`** | `B-PASSPORT` (`13`), `I-PASSPORT` (`14`) | `gretelai_finance` (`passport_number`), `openpii` (`PASSPORTNUM`), `maskara` (`PASSPORT`), `Nemotron-PII` | Neural context + alphanumeric check |
| 8 | **`BANK_ACCOUNT`** | `B-BANK_ACCOUNT` (`15`), `I-BANK_ACCOUNT` (`16`) | `gretelai_finance` (`iban`, `bban`, `bank_routing_number`, `swift_bic_code`), `Nemotron-PII` (`bank_routing_number`/`swift_bic`) | Neural context + IBAN/MOD-97 validation |
| 9 | **`CREDIT_CARD`** | `B-CREDIT_CARD` (`17`), `I-CREDIT_CARD` (`18`) | `Nemotron-PII` (`credit_debit_card`), `gretelai` (`credit_card_number`), `openpii` (`CREDITCARDNUMBER`), `maskara` | Neural context + Luhn checksum |

*(Out-of-entity tag `O` = ID `0`; deterministic tuples and bijections verified in [ml/pii/schema.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/schema.py).)*

---

## 2. Detailed Entity Definitions, Boundaries & Disambiguation Rules

### 1. `PERSON`
- **Definition:** Full, partial, first, middle, or last names identifying a natural person (including initials with surnames like `A. K. Sharma`).
- **Inclusion:** Applicants, patients, recipients, signatories, account holders, students, contacts.
- **Exclusion:** Organization/company names (`Acme Corp`), honorific titles standing alone (`Mr.`, `Dr.` excluded unless part of source span policy — strip standalone titles during alignment), fictional/generic roles (`Cashier 04`, `Customer`), city/street names (`Franklin St`, `Washington DC`).
- **Ambiguity:** Surname/street or surname/company overlap (`Morgan Chase` company vs `Morgan Smith` person); solved by contextual DistilBERT classification (`Attn:` vs `Ltd.`).
- **Example:** `Dr. Ravi K. Menon` -> entity span covers `Ravi K. Menon` (`B-PERSON`, `I-PERSON`, `I-PERSON`).

### 2. `EMAIL`
- **Definition:** Personal or contact electronic mail addresses (`local@domain.tld`).
- **Inclusion:** `priya.nair@example-mail.org`, `billing+acct42@northstar.test`.
- **Exclusion:** `@handle` social usernames without domain TLD, bare domains (`example.org`), generic UPI VPAs without a valid DNS domain TLD (`user@okaxis` — distinguish cleanly!).
- **Boundaries:** Exclude trailing sentence punctuation (`.` / `,` / `)` / `>`); retain internal dots/hyphens/pluses.

### 3. `PHONE`
- **Definition:** Personal or direct contact telephone, mobile, or fax numbers.
- **Inclusion:** International and regional formats (`+1-555-019-2834`, `(415) 555-0132`, `+91 98765 43210`).
- **Exclusion:** Bare numeric invoice IDs, order numbers, ZIP codes, currency values, or plain dates (`2024-03-15`).
- **Boundaries:** Include leading `+country_code` and grouping parentheses/hyphens; strip adjacent words like `Tel:` or `Phone:`.

### 4. `ADDRESS`
- **Definition:** Postal, residential, mailing, or street addresses identifying a person's or party's physical address block.
- **Inclusion:** Street number + street name + optional unit/city/state/postal code when forming a multi-component address (`428 Maplewood Ave, Apt 4B, Austin, TX 78701`).
- **Exclusion:** Standalone country names (`India`, `United States`), standalone city references in narrative prose (`Conference held in Chicago`), and non-address organizational mentions.
- **Boundary Policy:** Group contiguous address sub-tokens (`BUILDINGNUM + STREET + CITY + ZIPCODE`) separated only by commas/whitespace when adjacent inside dataset conversion (`openpii`) so `ADDRESS` forms one cohesive entity span matching `Nemotron-PII`/`gretelai`.

### 5. `DOB`
- **Definition:** Calendar dates explicitly referring to an individual's date of birth.
- **Inclusion:** `May 22, 1987`, `1987-05-22`, `22/05/1987` when anchored by birth context (`DOB:`, `Date of Birth`, `Born on`).
- **Exclusion:** **All ordinary dates** (invoice issue date, payment due date, signature date, expiration date, transaction timestamp).
- **Supervision Warning:** Datasets tagging generic `DATE` (`ai4privacy`) must **never** map `DATE -> DOB` or map `DATE -> O` carelessly without filtering, since real birth dates would become false negatives!

### 6. `ID_NUMBER`
- **Definition:** Personal government, national, civil, healthcare, or institutional identification numbers tied to an individual.
- **Inclusion:** SSN/ITIN (`000-12-3456`), national ID card numbers, driver's license numbers, medical record numbers (`MRN-004812`), personal employee/student IDs (`EMP-99210`).
- **Exclusion:** Invoice numbers (`INV-2026-001`), Purchase Orders (`PO-4412`), Receipt/Bill numbers (`REC-881`), Tracking numbers, Form numbers (`Form W-9`, `OMB No. 1545-0074`).

### 7. `PASSPORT`
- **Definition:** National passport document numbers.
- **Inclusion:** Alphanumeric passport strings anchored by passport/travel document context (`Passport No: P9048217`, `US-004918231`).
- **Exclusion:** Ordinary alphanumeric SKU codes, flight/booking PNRs, or invoice codes lacking identity-document context.

### 8. `BANK_ACCOUNT`
- **Definition:** Individual/party banking account, IBAN, BBAN, ABA routing, or SWIFT/BIC identifiers.
- **Inclusion:** `DE00370400440532013000` (synthetic IBAN), `ACCT 0004928174`, routing/IFSC when part of account details.
- **Exclusion:** Bank transaction reference IDs / UTR receipts (`TXN-88291042` without account ownership semantics), check numbers, or invoice totals.

### 9. `CREDIT_CARD`
- **Definition:** Payment card Primary Account Numbers (13–19 digits, spaced/hyphenated/plain).
- **Inclusion:** `4000 0000 0000 0002` (synthetic test pattern) with card/payment context.
- **Exclusion:** 16-digit barcode numbers, order references, or arbitrary phone strings; note Luhn checksum validity alone does **not** prove a number is a credit card (`False Positives`).

---

## 3. Deferred & Unsupported Categories (Explicit Audit)

- **Deferred Global Categories:** `TAX_ID` (corporate VAT/EIN vs personal TIN ambiguity — SSN/personal TIN covered under `ID_NUMBER`), `USERNAME` (too noisy outside social/code domains), `IP_ADDRESS` (network logs rather than core documents), `DRIVING_LICENSE` & `NATIONAL_ID` (folded cleanly into `ID_NUMBER` until dataset granularity justifies splitting).
- **Unsupported / Conditionally Covered Indian Identifiers (`AADHAAR`, `PAN`, `UPI_ID`):**
  - Major English document corpora (`nvidia/Nemotron-PII`, `gretelai/synthetic_pii_finance_multilingual`, `ai4privacy/pii-masking-openpii-1m`) contain **no explicit `AADHAAR`, `PAN`, or `UPI_ID` labels**.
  - Stage 1 preserves deterministic `_PAN_RE`, while **`somukandula/maskara-indian-pii-200k` (`MIT`)** supplies synthetic Indian PII coverage (`AADHAAR`, `PAN_CARD`, `UPI_ID`), primarily in short Hinglish/chat/JSON texts rather than long formal PDFs. These remain **deferred** from the primary Stage 2 learned schema and will be evaluated strictly in Phase 2.2/2.5 as a **conditional Indian extension + deterministic checksum/regex validators** (e.g., Verhoeff for Aadhaar, `[A-Z]{5}\d{4}[A-Z]` for PAN).

---

## 4. BIO Annotation Format & Conversion Rules

- **Tagging Scheme:** Standard **BIO** (`O` outside, `B-ENTITY` first token of span, `I-ENTITY` continuation tokens of span). Repeated consecutive entities of the same class (`Alice` followed immediately by `Bob`) always emit `[B-PERSON, B-PERSON]` without merging.
- **Subword Alignment Rule (`Phase 2.3` Plan):** Align WordPiece subwords to character offsets via tokenizer `offset_mapping`: subwords starting at/containing span start get `B-ENTITY`, remaining subwords strictly intersecting the same character span get `I-ENTITY`; punctuation trailing outside `[start, end)` stays `O` (internal separators like `@`, `-`, `/` within `[start, end)` retain `I-ENTITY`).
- **Invalid BIO Transitions:** Any decoded sequence jumping directly `O -> I-X` or `B-X -> I-Y` (`X != Y`) is constrained/repaired consistently during decoding (preserving contiguous span identity or promoting isolated `I-X` to `B-X` when probability exceeds confidence threshold, never silently dropping valid entities).
- **Overlapping & Nested Spans:** Source schemas with flat character spans allow priority resolution preserving the **more specific/sensitive span** (`CREDIT_CARD` / `EMAIL` / `PASSPORT` > `ID_NUMBER` > `ADDRESS` > `PERSON`) or outermost complete `ADDRESS` when `BUILDINGNUM+STREET+CITY` nest inside full address spans.
- **Incomplete Annotation Protection (Critical Rule):**
  - Never treat missing entity types from a partially annotated dataset (e.g., `Learning Agency Lab` lacks `CREDIT_CARD`/`DOB`/`BANK_ACCOUNT`; `CoNLL/WikiNEURAL` lacks `EMAIL`/`PHONE`/`ID_NUMBER`) as negative `O` ground truth for unannotated classes!
  - Partial datasets must only supervise their **declared supported classes** (via sample-level/corpus-level loss masking or dedicated partial-evaluation subsets), preventing false-negative label poisoning.
