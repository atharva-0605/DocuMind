
# Datasets

DocuMind uses publicly available datasets for document classification and PII detection. Datasets are stored locally and excluded from Git.

## Document Classification

The classification dataset contains 2,227 documents, of which 2,122 were eligible for training and evaluation.

| Category | Dataset Sources | Documents |
|---|---|---:|
| Invoice | [Donut Invoices](https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1), [Invoice Extraction Benchmark](https://github.com/DrewKraken/invoice-extraction-benchmark), [Company Documents](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2), FATURA2 | 370 |
| Receipt | [CORD](https://huggingface.co/datasets/Voxel51/consolidated_receipt_dataset), [Synthetic Receipts](https://huggingface.co/datasets/albertobarnabo/synthetic-receipts-ocr), Company Documents, ICDAR2019-SROIE | 600 |
| Resume | [Resume Parsing Vision](https://huggingface.co/datasets/sukhrobnurali/resume-parsing-vision), [Resumes](https://huggingface.co/datasets/LithiVR/Resumes), [ResumeBench](https://huggingface.co/datasets/Careerflow/ResumeBench) | 257 |
| Letter | [SEC EDGAR](https://www.sec.gov/edgar/searchedgar/companysearch), [Federal Reserve](https://www.federalreserve.gov/supervisionreg/srletters/srletters.htm), FEC Advisory Opinions | 330 |
| Form | [OPM Forms](https://www.opm.gov/forms/standard-forms/), [US Tax Forms](https://huggingface.co/datasets/hyturing/US_tax_forms_donut), [CommonForms](https://huggingface.co/datasets/jbarrow/CommonForms), IRS Forms | 325 |
| Unknown | [DocLayNet](https://huggingface.co/datasets/docling-project/DocLayNet-v1.2), CUAD, Bank Statements, PubLayNet | 345 |

Sources include datasets distributed under MIT, Apache-2.0, CC-BY-4.0, CDLA-1.0 and public-domain terms. Refer to the original sources for applicable licenses and attribution requirements.

### Dataset Splits

| Dataset | Raw | Eligible |
|---|---:|---:|
| V2 — Baseline | 1,402 | 1,326 |
| V3 — Expansion | 825 | 796 |
| Total | 2,227 | 2,122 |

V2 uses 718 training, 235 validation and 373 test documents. The V3 expansion includes an independent test set of 262 documents. ResumeBench is used exclusively for evaluation.

## PII Detection

The PII dataset contains 30,000 synthetic documents, with 29,621 eligible samples.

| Dataset | Eligible Samples | Reported License |
|---|---:|---|
| [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) | 17,964 | CC-BY-4.0 |
| [Gretel Synthetic PII Finance](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) | 9,919 | Apache-2.0 |
| [OpenPII-1M](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m) | 963 | CC-BY-4.0 |
| [Maskara Indian PII](https://huggingface.co/datasets/somukandula/maskara-indian-pii-200k) | 775 | MIT |

The model detects nine PII categories: person, email, phone, address, date of birth, ID number, passport, bank account and credit card. Additional rules support Aadhaar, PAN and UPI identifiers.

### Dataset Splits

| Split | Documents |
|---|---:|
| Training | 19,943 |
| Validation | 3,464 |
| In-domain test | 4,095 |
| Template-held-out test | 381 |
| Source-held-out test | 963 |
| Indian PII stress test | 775 |

## Data Preparation

Configure dataset directories in `.env`. SEC EDGAR downloads require `SEC_EDGAR_CONTACT_EMAIL` or `SEC_EDGAR_USER_AGENT`.

```bash
# Document classification
python -m ml.download_data
python -m ml.download_data --resumebench-real
python -m ml.preprocess
python -m ml.expand_data_v3
python -m ml.preprocess_v3

# PII detection
python -m ml.pii.acquire_data
python -m ml.pii.preprocess
```

## Model Training

Train the document classifier locally:

```bash
python -m ml.train
python -m ml.improve_v2
```

For PII detection, export the training bundle:

```bash
python -m ml.pii.export_training_bundle
```

Open [pii_model_training.ipynb](notebooks/pii_model_training.ipynb) in Google Colab with a T4 GPU. Training dependencies are available in [requirements-training.txt](requirements-training.txt).

Import the trained model after downloading the exported archive:

```bash
python -m ml.pii.import_model --archive <archive_path>
```

## Limitations

- Invoice and resume datasets are predominantly synthetic.
- Letter and form datasets are biased toward U.S. government documents.
- PII training and evaluation use synthetic data, which may not represent real-world documents accurately.
- Indian identifier detection and unseen document formats require further evaluation.
- Dataset usage and redistribution must comply with upstream licenses.

See [Model Evaluation](docs/model_evaluation.md) for benchmark results and model limitations.
