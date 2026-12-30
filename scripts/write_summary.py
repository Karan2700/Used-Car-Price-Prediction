#!/usr/bin/env python3
"""Write project documentation from the saved model evaluation."""
import json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO='https://github.com/Karan2700/Used-Car-Price-Prediction'
SITE='https://karan2700.github.io/Used-Car-Price-Prediction/'

def write_summary():
    root=ROOT;r=json.loads((root/'artifacts/results.json').read_text());v=json.loads((root/'artifacts/release_verification.json').read_text());assert v['status']=='complete'
    t=r['test'][0];base=next(x for x in r['test'] if x['model']==r['selected_baseline']);improvement=1-t['mae']/base['mae'];a=r['audit']
    with (root/'artifacts/subgroup_metrics.csv').open() as f:groups=list(csv.DictReader(f))
    table=['| Model | MAE | RMSE | R² | Within 20% |','| --- | ---: | ---: | ---: | ---: |']
    for row in r['test']:table.append(f"| {row['model']} | {row['mae']:,.0f} | {row['rmse']:,.0f} | {row['r2']:.3f} | {row['within_20_percent']:.1%} |")
    bands=['| Recorded-price band | Test listings | MAE | Within 20% |','| --- | ---: | ---: | ---: |']
    for row in groups:
        if row['dimension']=='price_band':bands.append(f"| {row['segment']} | {row['n']} | {float(row['mae']):,.0f} | {float(row['within_20_percent']):.1%} |")
    results=f'''# Used Car Price Analysis Results

## Dataset

The source contains {a['source_rows']:,} listings and nine columns. Excluding {a['missing_or_invalid_price_rows']} rows without a valid price and removing {a['duplicate_labeled_rows_removed']} exact duplicates among labeled rows leaves {a['analysis_rows']:,} listings. Of the retained rows, {a['invalid_engine_values_set_missing']} invalid engine values are set to missing. Imputation is fitted inside each training fold.

Development uses {r['development_rows']:,} listings in {r['development_groups']:,} configuration groups. Testing uses {r['test_rows']:,} listings in {r['test_groups']:,} separate groups. Shared configuration groups: {r['group_overlap']}.

Price errors use original recorded price units. The source CSV does not document currency, mileage units, collection date, or market.

## Test Results

'''+ '\n'.join(table)+f'''

Five-fold grouped cross-validation selected **{r['winner']}** from {r['candidate_count']} configurations. It reduces test MAE by **{improvement:.1%}** versus the development-selected {r['selected_baseline'].lower()} baseline. Median absolute error is **{t['median_absolute_error']:,.0f}** recorded price units.

The alternative linear regression and Random Forest configurations were also selected using development results, before their test evaluation. All reported R² and errors use the original price scale.

## Performance by Price Range

'''+ '\n'.join(bands)+'''

Large absolute errors remain for expensive vehicles. Plausible high-price and high-mileage listings were retained rather than trimmed from the test set. Small subgroup counts limit interpretation.

## Feature Importance

'''+', '.join(x['feature'].replace('_',' ') for x in r['top_drivers'][:4])+''' are the leading development-validation permutation groups. Brand and Model are shuffled jointly. Importance is model-specific, can be shared between correlated features, and does not establish causal price premiums.

## Limitations

The sample omits condition, service history, location, trim, and accident records. Some vehicle models have very few observations; a subset appears only in the test set. Configuration groups limit repeated-configuration leakage but do not verify vehicle identity. Units and collection context remain undocumented. Estimates describe this source sample, and calibrated prediction intervals are not included.

Full subgroup metrics are in `artifacts/subgroup_metrics.csv`. Figures are in `artifacts/figures/`. Source identity is recorded in `data/provenance.json`.
'''
    (root/'RESULTS.md').write_text(results)
    readme=f'''# Used Car Price Explorer

[Interactive dashboard]({SITE}Used_Car_Price_Explorer.html) · [Analysis report]({SITE}Used_Car_Analysis_Report.html)

Estimate recorded used-car listing prices, compare an asking price, and explore similar vehicles across seven brands. The analysis uses a 4,345-row sample with manufacturing years from 1969 through 2016.

## Results

The selected model is **Support Vector Regression with log-transformed price**. On {r['test_rows']:,} held-out listings:

| Metric | Result |
| --- | ---: |
| Mean absolute error | {t['mae']:,.0f} recorded price units |
| Root mean squared error | {t['rmse']:,.0f} recorded price units |
| R² | {t['r2']:.3f} |
| Predictions within 20% of recorded price | {t['within_20_percent']:.1%} |
| MAE reduction vs. brand/model median | {improvement:.1%} |

See `RESULTS.md` for the complete comparison and subgroup results. Price currency, mileage units, engine units, collection date, and market are not documented in the source CSV. Values retain their recorded scale.

## Project Files

| File or folder | Purpose |
| --- | --- |
| `Used_Car_Price_Analysis.ipynb` | Executed notebook with data audit, analysis, and modeling |
| `Used_Car_Analysis_Report.html` | Readable report with eight figures |
| `Used_Car_Price_Explorer.html` | Self-contained interactive dashboard |
| `src/usedcars/` | Data validation, grouped modeling, matching, and export |
| `web/` | App interface and portable model inference |
| `scripts/` | Data download, training, builds, and verification |
| `tests/` | Data, grouping, leakage, matching, and metric checks |
| `artifacts/` | Evaluation tables, figures, and portable model |
| `thumbnails/` | Dashboard and report cover images |

## Run Locally

Open `Used_Car_Price_Explorer.html` directly in a browser to use the app offline.

For analysis, create a Python environment and run these commands from the project folder. The saved results were produced with Python 3.9.6 and the pinned packages. Python 3.10–3.12 is recommended for a new environment with this dependency set.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/build_notebook.py --execute
python scripts/build_demo.py
python -m unittest discover -s tests -v
python scripts/verify_release.py
python scripts/write_summary.py
```

On Windows, activate with `.venv\\Scripts\\activate`. For Jupyter, install `requirements-notebook.txt` and run `jupyter lab`. Keep the notebook beside `src/` and `data/`. An existing source copy can be imported with `python scripts/download_data.py --input /absolute/path/to/used_cars.csv`.

Node.js is required for browser parity and interaction verification. If it is outside PATH, set `USEDCAR_NODE` to its executable. Training alone is available through `python scripts/train.py`.

## Methodology

Rows without a positive known price are excluded. Exact duplicates among labeled rows are removed. Nonpositive or greater-than-10 engine values are treated as missing under a fixed validity rule; predictor imputation is learned from training data. Plausible expensive and high-mileage vehicles remain eligible.

All eight cleaned predictors, excluding price, define a configuration group. An 80/20 group split with seed 27 reserves the final test set. Five-fold grouped cross-validation compares {r['candidate_count']} configurations: three median baselines, linear regression, Ridge, SVR, Random Forest, and gradient boosting. Encoding, scaling, imputation, and baseline medians are fitted within folds.

Model selection uses validation MAE before test evaluation. Log-price predictions are transformed back to the original price scale, and all models use a zero floor. Brand and Model are encoded together; an ablation assesses omission of the model field. The browser exports the same fitted estimator, including SVR's support vectors, RBF kernel, scaling, and inverse target transform.

Permutation importance uses a held-out development fold, with Brand and Model shuffled jointly. Ridge coefficients supply a secondary descriptive view. These are associations rather than causal effects.

## Comparable Listings

Match the same brand/model within two years and 25% mileage difference. If fewer than three match, expand to four years and 50%. If still sparse, try the same-brand/body equivalents. Mileage difference is divided by the larger of entered mileage and one recorded mileage unit, allowing zero-mileage inputs.

Rank by absolute year difference divided by four plus relative mileage difference, then source row ID for deterministic ties. Display up to six matches. Price does not influence matching or ranking. The reference pool contains development listings, and the starting example is excluded from its own matches. The matching stage and available count are shown.

## Verification

The executed notebook has 12 code cells. Ten Python tests cover data accounting, configuration isolation, feature leakage, baselines, matching, metrics, and invalid inputs. Browser checks cover {v['python_browser_parity']['all_families']['predictions']} predictions across {v['python_browser_parity']['all_families']['configurations']} model configurations, {v['python_browser_parity']['selected_model']['cases']} selected-model cases, and {v['python_browser_parity']['comparable_cases']} independent comparable cases. The shipped scripts also pass a DOM interaction harness. See `artifacts/release_verification.json` for automated verification results.

## Limitations

The data lacks verified vehicle IDs, listing dates, market, units, condition, trim, and accident history. Groups identify identical configurations rather than physical cars. Sparse models and unusual inputs may be unreliable. The app provides sample-based point estimates rather than current transaction valuations or calibrated prediction intervals.

## Source

[Used-car CSV mirror]({r['provenance']['source_repository']}). Pinned commit: `{r['provenance']['source_commit']}`. Source bytes and SHA-256 are recorded in `data/provenance.json`.

The raw CSV and unnecessary row-level outputs are excluded from Git by default. The app embeds source-derived development listings. Preserve source attribution when sharing the bundle; the mirror's repository metadata does not specify a data license.
'''
    (root/'README.md').write_text(readme)
    (root/'data/SOURCE_NOTES.md').write_text(f'''# Dataset Source

Source repository: {r['provenance']['source_repository']}

File: `1.04. Real-life example.csv`

Commit: `{r['provenance']['source_commit']}`

Git blob: `{r['provenance']['git_blob_sha']}`

SHA-256: `{r['provenance']['sha256']}`

The original bytes contain 4,345 rows and nine columns. The snapshot is a redistribution mirror of an educational used-car sample. Original collection date, market, price currency, mileage scale, engine units, and the legal meaning of registration are not established by this CSV. The project keeps neutral unit labels. Model years range from 1969 to 2016; this range does not identify collection date.

Cleaning removes 172 records with missing prices and 50 exact duplicates among labeled records. Twenty engine values outside the fixed validity rule become missing. Predictors are imputed within training folds. High prices and mileage are retained. Full accounting is in `artifacts/audit.json`.

The repository metadata does not specify a data license. Retain attribution. Raw CSV data is excluded from Git; the dashboard contains source-derived reference listings.
''')
    print('Updated README.md, RESULTS.md, and source notes.')
if __name__=='__main__':write_summary()
