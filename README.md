# Used Car Price Explorer

[Interactive dashboard](https://karan2700.github.io/Used-Car-Price-Prediction/Used_Car_Price_Explorer.html) · [Analysis report](https://karan2700.github.io/Used-Car-Price-Prediction/Used_Car_Analysis_Report.html)

Estimate recorded used-car listing prices, compare an asking price, and explore similar vehicles across seven brands. The analysis uses a 4,345-row sample with manufacturing years from 1969 through 2016.

## Results

The selected model is **Support Vector Regression with log-transformed price**. On 827 held-out listings:

| Metric | Result |
| --- | ---: |
| Mean absolute error | 3,276 recorded price units |
| Root mean squared error | 7,806 recorded price units |
| R² | 0.911 |
| Predictions within 20% of recorded price | 73.0% |
| MAE reduction vs. brand/model median | 65.2% |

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

On Windows, activate with `.venv\Scripts\activate`. For Jupyter, install `requirements-notebook.txt` and run `jupyter lab`. Keep the notebook beside `src/` and `data/`. An existing source copy can be imported with `python scripts/download_data.py --input /absolute/path/to/used_cars.csv`.

Node.js is required for browser parity and interaction verification. If it is outside PATH, set `USEDCAR_NODE` to its executable. Training alone is available through `python scripts/train.py`.

## Methodology

Rows without a positive known price are excluded. Exact duplicates among labeled rows are removed. Nonpositive or greater-than-10 engine values are treated as missing under a fixed validity rule; predictor imputation is learned from training data. Plausible expensive and high-mileage vehicles remain eligible.

All eight cleaned predictors, excluding price, define a configuration group. An 80/20 group split with seed 27 reserves the final test set. Five-fold grouped cross-validation compares 18 configurations: three median baselines, linear regression, Ridge, SVR, Random Forest, and gradient boosting. Encoding, scaling, imputation, and baseline medians are fitted within folds.

Model selection uses validation MAE before test evaluation. Log-price predictions are transformed back to the original price scale, and all models use a zero floor. Brand and Model are encoded together; an ablation assesses omission of the model field. The browser exports the same fitted estimator, including SVR's support vectors, RBF kernel, scaling, and inverse target transform.

Permutation importance uses a held-out development fold, with Brand and Model shuffled jointly. Ridge coefficients supply a secondary descriptive view. These are associations rather than causal effects.

## Comparable Listings

Match the same brand/model within two years and 25% mileage difference. If fewer than three match, expand to four years and 50%. If still sparse, try the same-brand/body equivalents. Mileage difference is divided by the larger of entered mileage and one recorded mileage unit, allowing zero-mileage inputs.

Rank by absolute year difference divided by four plus relative mileage difference, then source row ID for deterministic ties. Display up to six matches. Price does not influence matching or ranking. The reference pool contains development listings, and the starting example is excluded from its own matches. The matching stage and available count are shown.

## Verification

The executed notebook has 12 code cells. Ten Python tests cover data accounting, configuration isolation, feature leakage, baselines, matching, metrics, and invalid inputs. Browser checks cover 96 predictions across 12 model configurations, 43 selected-model cases, and 12 independent comparable cases. The shipped scripts also pass a DOM interaction harness. See `artifacts/release_verification.json` for automated verification results.

## Limitations

The data lacks verified vehicle IDs, listing dates, market, units, condition, trim, and accident history. Groups identify identical configurations rather than physical cars. Sparse models and unusual inputs may be unreliable. The app provides sample-based point estimates rather than current transaction valuations or calibrated prediction intervals.

## Source

[Used-car CSV mirror](https://github.com/mohamed-reda/used_car_price_prediction_with_linear_regression). Pinned commit: `2acef376799cfaf77b9a28cb15d1c6974806fdc1`. Source bytes and SHA-256 are recorded in `data/provenance.json`.

The raw CSV and unnecessary row-level outputs are excluded from Git by default. The app embeds source-derived development listings. Preserve source attribution when sharing the bundle; the mirror's repository metadata does not specify a data license.
