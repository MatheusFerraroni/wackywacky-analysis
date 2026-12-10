# Analysing the WackyWacky web corpus

How much distinct Portuguese text remains after removing duplicate pages and repeated site navigation? This package measures the difference at each cleaning step, then examines vocabulary, sentence structure, repetition and variation across domains.

The [WackyWacky crawler](https://github.com/MatheusFerraroni/wackywacky) collects the pages. This repository works independently on two read-only exports, `pages.tsv` and `domain.tsv`. The [documented snapshot](docs/dataset.md) contains a 56 GB page file. The analysis streams records, stores intermediate features in Parquet and uses DuckDB for disk-backed queries. A run can resume from checkpoints without loading the corpus into memory.

## Which counts belong together?

A page can become a duplicate after a shared header or footer disappears. The pipeline therefore checks for duplicates again after cleaning. Each view has its own denominator.

| View | What it counts |
| --- | --- |
| `R_valid` | Completed pages with nonempty text that decodes from hexadecimal through Zstandard to UTF-8 |
| `E_exact` | One representative per normalized text |
| `B_clean` | Text after reviewed within-domain boilerplate removal and another exact deduplication pass |
| `B_clean_v2` | The main view, after a second structural cleanup and a final exact pass |
| `N_near` | An optional sensitivity analysis using MinHash and Jaccard similarity, kept separate from the main counts |

The [methodology](docs/analysis.md) explains the sampling, review thresholds and lexical measures. Use the manifest and `summary.json` from the same snapshot when reporting results. The export captures a running crawl at a particular cutoff.

## Try the analysis

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The lockfile includes the Portuguese spaCy model. The tests use synthetic fixtures and can run without the private exports.

```sh
uv sync --locked --extra dev
uv run pytest
```

With local copies of both TSVs, the [tiny profile](configs/tiny.toml) reads windows spread across the page file and selects up to 10,000 pages. Use this preview to check the workflow and plots. Its sampling design does not support estimates for the full corpus.

```sh
export WACKYWACKY_DATA_ROOT=/path/to/wacky
CFG=configs/tiny.toml
uv run wackywacky sample --config "$CFG"
uv run wackywacky verify --config "$CFG"
uv run wackywacky run --config "$CFG"
```

Keep the working directory and review samples private. Progress goes to stderr so scripts can read JSON from stdout.

## Review repeated passages

When the pipeline needs a decision, it pauses with exit code 2. Export the review CSV and inspect the file at the printed path. Every row starts with the label `boilerplate`. Change exceptions to `conteúdo` (content) or `incerto` (uncertain). The marker `[QUEBRA]` represents a line break.

```sh
uv run wackywacky review export --config "$CFG"
# Edit the exported CSV, then supply its path below.
uv run wackywacky review import --config "$CFG" --input /path/to/review.csv
uv run wackywacky run --config "$CFG" --resume
```

The first review checks whether automatic removal meets the precision and confidence thresholds. If the second cleanup requests review, repeat the export and import with `--stage v2` on both commands and use the new CSV. This second review confirms structural rules. It does not provide an independent precision estimate.

## Run the full snapshot

Copy [full.toml](configs/full.toml), set the source paths, cutoff date and scratch directory, and adjust the resource budget. The supplied profile uses eight workers, a 96 GiB DuckDB memory limit and **at least 300 GB of free scratch space** in addition to the inputs.

```sh
CFG=/path/to/full.toml
uv run wackywacky verify --config "$CFG"
uv run wackywacky run --config "$CFG"
```

Verification checks input identity and available space. Save the exact configuration used for a published analysis. The [pipeline](src/wackywacky_analysis/pipeline.py) checkpoints expensive passes, including tokenization and n-gram counting. Use `--resume` after an interruption or review.

## Work with completed results

Set `ID` to the snapshot identifier from verification. Choose the operation that matches the change.

```sh
ID=REPLACE_WITH_SNAPSHOT_ID
uv run wackywacky render --config "$CFG" --snapshot-id "$ID"
uv run wackywacky refresh --config "$CFG" --snapshot-id "$ID"
uv run wackywacky near-duplicates --config "$CFG"
uv run python scripts/export_text_length_histogram.py --config "$CFG" --snapshot-id "$ID"
```

- `render` redraws figures from aggregates. `refresh` also updates inventory and tables, preserving the first previous output under `revisions/method-v1/`.
- The optional near-duplicate pass measures sensitivity to similar documents.
- The [histogram exporter](scripts/export_text_length_histogram.py) reads completed lexical Parquets for `B_clean_v2`, records exclusions and updates checksums.
- For domain tables, see `domain_children` and `domain_levels` in `summary.json` for denominators and reconciliation counts.

The optional [read-only mount helper](mount_remote_results.sh) exposes completed remote results outside the checkout. Review its host and path settings before using it. It supports `status`, `verify` and `unmount`.
