# PDF page-classification benchmark

Run the deterministic synthetic benchmark from the repository root:

```sh
uv run python -m scripts.pdf_classification_benchmark
```

The dataset manifest is `dataset.json`. It records the expected class, fixture
identifier, and label basis for each page. Synthetic labels are accepted only
when the fixture contract and the generated PDF/page signals match. The runner
does not execute OCR and does not calculate WER/CER.

Results are written to `results/classification_results.json` and
`results/classification_report.md`. They include the dataset hash, verification
status, per-page classifier signals, metrics, and exclusions. Outputs are
deterministic for the same dataset and runtime dependencies.

The pre-image-metadata-fix outputs are preserved under
`results/baseline_before_image_metadata_fix/` for comparison with the current
results.

To extend the dataset, add page records and a deterministic fixture in
`scripts/pdf_classification_benchmark.py`. Real PDFs must be placed under
`benchmarks/pdf_classification/pdfs/`, have an explicitly verified expected
classification in the manifest, and require the `--allow-real-pdfs` option.
Unverified or missing references are excluded from metrics.
