# Reproducibility and release boundary

This public snapshot intentionally separates source code from restricted
clinical artifacts. It is sufficient to inspect implementation details,
recreate public-benchmark preprocessing and evaluation, and adapt the models to
appropriately governed local data.

It is not a release of the private Chinese corpus, its Label Studio annotations,
historical C0 checkpoints, or prediction artifacts. In particular, do not infer
historical EBQA training-loss or span-post-processing hyperparameters from the
configuration templates: the camera-ready C0 rerun verified an inference
contract, not a checkpoint-linked historical training configuration.

Before an archival release, the project will separately review canonical key
inventories, alias mappings, and synthetic/de-identified samples for sensitive
information. No raw report or patient-level record is planned for release.
