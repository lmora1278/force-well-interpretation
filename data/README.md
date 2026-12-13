# FORCE data access

The scientific dataset is the FORCE 2020 training archive (NLOD 2.0), not the
inherited Wine smoke example. Download the training ZIP from the link in
[DATASET_CARD.md](../docs/DATASET_CARD.md) and save it unchanged as
`data/local/force-train.zip`. Then run from the repository root:

```powershell
uv run --locked python scripts/check_force_data.py
```

Expected SHA256: `e996c8466f2d0dc7116daa71485cc90c31fcfac6345a5bb33165026478b642e9`.
Do not change the expected hash to bypass a mismatch. See the dataset card for
source attribution, schema, units, licensing, selection and privacy limitations.
`data/local/` stays ignored. Synthetic test fixtures are constructed measurements,
not redistributed field records. Full FORCE notebook tests skip without the archive.
