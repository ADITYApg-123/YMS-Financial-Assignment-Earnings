# Nifty 50 pre-open move predictor

The predictor flags a stock if it expects the session high or low to move more than 2% away from the previous close. It combines a pre-open volatility estimate with public, timestamped company filings.

## Stock risk estimate

The starting model mixes an 85% fixed volatility probability with a 15% L2-regularized logistic regression. Inputs include each stock’s implied volatility, rank within the day’s universe, previous trading range relative to its close, turnover and its history of large moves. The history uses exponentially weighted training observations. Stock move rates and average log move sizes shrink toward market estimates, with respective half-lives of 40 and 80 calendar days. The regression uses a 125-day half-life. On each forecast date the predictor uses only the training snapshot ending strictly before that date. If both volatility readings are missing, a turnover-and-history model makes the decision at a cutoff of 0.75.

## Company filings

The preparation script reads the NSE announcement archive and the advance board-meeting calendar separately for each stock. The CSV records the latest qualifying exchange times in India Standard Time. It also contains each stock’s historical risk priors. Prediction reads only the row for the forecast date and the supplied pre-open market file. [NSE announcements](https://www.nseindia.com/companies-listing/corporate-filings-announcements) · [NSE board meetings](https://www.nseindia.com/companies-listing/corporate-filings-board-meetings)

An earnings release counts from 15:30 on the previous NSE cash session up to, and strictly before, 09:15 on the forecast date. The code requires an exchange dissemination time and uses the later of receipt and dissemination. It applies the same time window to other board outcomes and selected material disclosures. A scheduled earnings meeting counts only once its advance notice was public. The previous-meeting flag requires a notice issued before its meeting date. The preparation accounts for weekends and the exchange’s holidays during the assignment. [NSE holiday calendar](https://www.nseindia.com/resources/exchange-communication-holidays)

For stocks with volatility inputs, a confirmed earnings release adds 1.65 to the base log-odds. A recently scheduled earnings meeting adds 0.90. The larger of these two adjustments applies. A meeting scheduled for the forecast date adds 0.43, another board outcome adds 0.32, and a selected material disclosure adds 0.33. The total adjustment is capped at 1.90. The final probability cutoff is 0.62. Dates without a qualifying filing use the base probability. The masked-input model uses its original cutoff.

## Model selection

Ten variants compared company events, overnight index futures, US-listed India funds and depositary receipts, stock sensitivities, barrier probabilities, historical excursions and combinations. The comparison used the 68 practice dates with volatility inputs. Parameters learned from labels used strictly earlier dates. The same 29 masked dates were also scored for the full practice run.

The initial screening tried cutoffs from 0.62 to 0.72 using data through July. None met both the May–July 65% precision buffer and the minimum of 85 flags while also meeting the broader precision target. At the base cutoff of 0.62, the company-filings model improved both May–July precision and recall over the original. Its identity and cutoff were fixed before checking the August–October results for these variants. The official test data were reserved for one final grading run of this candidate. Earlier experiments had already reported scores for other candidates on that same official test set.

| Complete-input practice period | Model | Precision | Recall | Assignment score |
| --- | --- | ---: | ---: | ---: |
| May–July, 23 dates | Original | 63.06% | 24.32% | 0.6716 |
| May–July, 23 dates | Company filings | 64.04% | 28.01% | 0.6961 |
| August–October, 23 dates | Original | 68.37% | 18.82% | 0.6421 |
| August–October, 23 dates | Company filings | 68.87% | 20.51% | 0.6582 |

## Reproduce

Put the seven submission files in the assignment repository root. Prediction and grading use Python 3.10+ and the standard library. The supplied CSV and fitted model can be used immediately. [Assignment and grader](https://github.com/shantanusinghyms/YMS-Financial-Assignment)

```bash
python evaluator/run_evaluation.py .
python evaluator/run_evaluation.py . --data evaluator/data
```

To regenerate the CSV and model, install the two fitting dependencies and run the preparation command. Rebuilding downloads the exchange’s historical filings. The optional cache preserves those records across runs. Archives may be amended by the exchange after the submission date.

```bash
python -m pip install -r requirements.txt
python prepare_user_historical_info.py --filings-cache /tmp/yms-nse-filings
```
