# Dataset Source

Source repository: https://github.com/mohamed-reda/used_car_price_prediction_with_linear_regression

File: `1.04. Real-life example.csv`

Commit: `2acef376799cfaf77b9a28cb15d1c6974806fdc1`

Git blob: `7dbe08c83bc05e45556da2e03c19a37098318bc3`

SHA-256: `4be0c406c4dd157f03f490f6fb2685deec890fc104f4eb55b6e7fa225b16b4bf`

The original bytes contain 4,345 rows and nine columns. The snapshot is a redistribution mirror of an educational used-car sample. Original collection date, market, price currency, mileage scale, engine units, and the legal meaning of registration are not established by this CSV. The project keeps neutral unit labels. Model years range from 1969 to 2016; this range does not identify collection date.

Cleaning removes 172 records with missing prices and 50 exact duplicates among labeled records. Twenty engine values outside the fixed validity rule become missing. Predictors are imputed within training folds. High prices and mileage are retained. Full accounting is in `artifacts/audit.json`.

The repository metadata does not specify a data license. Retain attribution. Raw CSV data is excluded from Git; the dashboard contains source-derived reference listings.
