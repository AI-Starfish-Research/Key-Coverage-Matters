# Public field-level resources

`canonical_inventory.json` and `alias_mappings.json` are field-level resources
exported from a reviewed source snapshot. They contain only report-type labels,
canonical field labels, and alias labels. They contain no field values, OCR
text, report identifier, person name, institution name, path, or annotation
record.

The snapshot is used by the documented E1/E3 proxy-hospital key-yield analysis
and has source SHA-256
`5c367dca97e0b09a7f330a717da2ffc49c21547860ac496422190e203b29849f`.
It is not the historical C0 Top-N inventory, nor the 2,394 surface-key
aggregate reported for the separate pre-deduplication corpus snapshot.

`synthetic_examples.jsonl` contains hand-authored examples for illustrating the
expected input/output schema. Every row declares `synthetic: true`; none was
derived from a clinical report or annotation export.

To regenerate the two field-level resources from an authorized local source,
run:

```bash
python scripts/release/export_public_inventory.py \
  --source /path/to/keys_merged.json \
  --out-dir resources
```
