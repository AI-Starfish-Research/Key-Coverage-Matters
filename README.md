# Key Coverage Matters

This repository is the public code release for **Key Coverage Matters:
Semi-Structured Extraction of OCR Clinical Reports**.

## What is included

- `src/pre_struct/ebqa/`: key-conditioned extractive QA implementation used by
  the Chinese coverage protocol.
- `src/pre_struct/kv_ner/`: BERT--BiLSTM--CRF supplementary extractor.
- `scripts/c0/`: inventory-gated coverage rerun, package verification, and
  table rendering utilities.
- `scripts/c1/`--`scripts/d2/`: evaluation utilities for the conditional
  extraction, DocILE, OCR-noise, TCGA bootstrap, and unseen-surface-key
  analyses.
- `configs/`: path-free configuration templates.

The code is released without trained checkpoints, predictions, OCR text,
clinical reports, Label Studio exports, internal endpoints, database access,
or credentials.

## Clinical-data boundary

The original clinical reports cannot be released because they are patient data.
This repository therefore contains no patient-level data, images, OCR output,
annotation export, or model prediction. The canonical inventory, alias mapping,
and de-identified/synthetic examples remain **pending a separate privacy and
sensitive-information review**; they are not included in this initial code
snapshot. Public-benchmark data are not vendored: obtain DocILE and TCGA assets
from their respective official sources under their licences.

## Quick start

Create an environment and install the declared dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python scripts/c0/run_c0_coverage.py --help
python scripts/c1/c1_evaluate.py --help
```

Set local model and data paths in a copy of the templates in `configs/`.
`src/model_path_conf.py` provides a Hugging Face model-id default that can be
overridden locally. The templates are examples only; they do not reconstruct
the historical C0 checkpoint-training configuration.

## Reproducibility scope

The camera-ready manuscript distinguishes two protocols:

1. **C0 Chinese coverage:** a historical 7,639/849 split with train-derived
   Top-N inventories and an EBQA query-time inventory gate. The public code
   exposes the runner and verifier, while the private clinical package,
   checkpoints, and predictions remain unavailable.
2. **C1/C3 conditional extraction:** a content-deduplicated protocol whose
   evaluation utilities are included here. It is oracle-key-conditioned and
   must not be interpreted as open-world inventory-gated extraction.

The DocILE and TCGA scripts operate on public data once the user supplies
locally obtained, appropriately licensed inputs. The TCGA utility analysis
uses structured fields from a separate DSv4-Flash deployment; it is not a
validation of the proposed extractor.

## Release checklist

- [x] Source code and path-free configuration templates
- [x] No clinical data, model predictions, credentials, or internal hosts
- [ ] Canonical key inventory and alias mappings after privacy review
- [ ] Synthetic/de-identified example after privacy review
- [ ] Tagged release and licence selection before final submission

## Citation

If you use this repository, please cite the accompanying MLHC camera-ready
paper. A formal citation record will be added with the archival release.
