# YMS Financials Assignment

This model predicts before 09:15 IST whether a Nifty 50 stock will trade more than 2% above or below its previous close during the session. It returns one `True` or `False` prediction per stock.

## Model

The base score combines a fixed volatility estimate (85%) with an L2-regularized logistic regression (15%). It uses stock-level implied volatility, the previous session's trading range and turnover, and the stock's history of large moves. The Earnings Calendar adjustment gives additional weight to qualifying NSE earnings releases, advance board-meeting notices, and selected company disclosures available before the forecast. [NSE announcements](https://www.nseindia.com/companies-listing/corporate-filings-announcements) · [NSE board meetings](https://www.nseindia.com/companies-listing/corporate-filings-board-meetings)

The model and its 0.62 decision cutoff were selected on the practice data before final grading. On each forecast date, the predictor uses a training snapshot ending strictly before that date. [Model and validation details](NOTES.md)

## Grader results

| Split | Sessions | Predictions | Precision | Recall | Assignment score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Practice | 97 | 4,850 | 72.17% | 27.81% | 0.7183 |
| Official test | 41 | 2,050 | **61.68%** | **37.39%** | **0.7285** |

The official test passed the precision requirement of greater than 60% and produced all 2,050 predictions.

## Run the submission

Place the submission files at the root of the assignment template. Prediction runs offline with Python 3.10 or later and uses the supplied model and feature CSV. [Assignment template](https://github.com/shantanusinghyms/YMS-Financial-Assignment)

Run a prediction for one trading date from the repository root.

```bash
python predict.py --date 20260304 --historical-info data/historical_info --user-historical-info user_historical_info.csv --out-dir predictions
```

Run the official grader on the practice and test splits.

```bash
python evaluator/run_evaluation.py .
python evaluator/run_evaluation.py . --data evaluator/data
```

To rebuild the historical features and model snapshots, install the fitting dependencies and run the preparation script. This step retrieves the historical company filings from NSE.

```bash
python -m pip install -r requirements.txt
python prepare_user_historical_info.py
```

## Submission files

| File | Purpose |
| --- | --- |
| `predict.py` | Runs the predictor for one trading date |
| `model.json` | Stores the fitted model snapshots by training cutoff date |
| `user_historical_info.csv` | Stores date-specific risk priors and company-filing signals |
| `prepare_user_historical_info.py` | Rebuilds the feature CSV and model snapshots |
| `nse_filings.py` | Retrieves and filters the NSE corporate filings during preparation |
| `requirements.txt` | Lists the dependencies for rebuilding |
| `NOTES.md` | Documents the features, model selection, and validation |
