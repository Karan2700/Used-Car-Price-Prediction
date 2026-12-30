# Used Car Price Analysis Results

## Dataset

The source contains 4,345 listings and nine columns. Excluding 172 rows without a valid price and removing 50 exact duplicates among labeled rows leaves 4,123 listings. Of the retained rows, 20 invalid engine values are set to missing. Imputation is fitted inside each training fold.

Development uses 3,296 listings in 3,204 configuration groups. Testing uses 827 listings in 801 separate groups. Shared configuration groups: 0.

Price errors use original recorded price units. The source CSV does not document currency, mileage units, collection date, or market.

## Test Results

| Model | MAE | RMSE | R² | Within 20% |
| --- | ---: | ---: | ---: | ---: |
| SVR · log price · C=3 | 3,276 | 7,806 | 0.911 | 73.0% |
| Linear regression · log price | 4,122 | 11,672 | 0.800 | 68.3% |
| Random Forest · raw price | 3,962 | 9,834 | 0.858 | 67.0% |
| Global median | 13,496 | 27,582 | -0.117 | 20.9% |
| Brand median | 13,128 | 26,809 | -0.055 | 22.4% |
| Brand/model median | 9,416 | 25,509 | 0.045 | 38.9% |

Five-fold grouped cross-validation selected **SVR · log price · C=3** from 18 configurations. It reduces test MAE by **65.2%** versus the development-selected brand/model median baseline. Median absolute error is **1,286** recorded price units.

The alternative linear regression and Random Forest configurations were also selected using development results, before their test evaluation. All reported R² and errors use the original price scale.

## Performance by Price Range

| Recorded-price band | Test listings | MAE | Within 20% |
| --- | ---: | ---: | ---: |
| Under 10,000 | 355 | 1,084 | 69.0% |
| 10,000–24,999 | 292 | 2,186 | 79.5% |
| 25,000–49,999 | 119 | 5,568 | 71.4% |
| 50,000+ | 61 | 16,774 | 68.9% |

Large absolute errors remain for expensive vehicles. Plausible high-price and high-mileage listings were retained rather than trimmed from the test set. Small subgroup counts limit interpretation.

## Feature Importance

year, Brand + model, engine volume, mileage are the leading development-validation permutation groups. Brand and Model are shuffled jointly. Importance is model-specific, can be shared between correlated features, and does not establish causal price premiums.

## Limitations

The sample omits condition, service history, location, trim, and accident records. Some vehicle models have very few observations; a subset appears only in the test set. Configuration groups limit repeated-configuration leakage but do not verify vehicle identity. Units and collection context remain undocumented. Estimates describe this source sample, and calibrated prediction intervals are not included.

Full subgroup metrics are in `artifacts/subgroup_metrics.csv`. Figures are in `artifacts/figures/`. Source identity is recorded in `data/provenance.json`.
