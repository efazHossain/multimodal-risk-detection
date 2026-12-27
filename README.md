# Customer churn risk detection

Do synthetic notes add predictive value beyond the customer attributes used to generate them? This project compares logistic regression and XGBoost on the same customers, with and without Sentence-BERT embeddings.

## Held-out results

[Reproducible run, December 2026](https://github.com/efazHossain/multimodal-risk-detection/actions/runs/52183603212) · 7,043 IBM sample customers · 1,409 held out · top group of 141

| Model | Features | ROC-AUC | Average precision | Lift at 10% |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | Structured | 0.8413 | 0.6326 | 2.86 |
| Logistic regression | Combined | 0.8470 | 0.6530 | 2.83 |
| XGBoost | Structured | 0.8461 | 0.6640 | 2.86 |
| XGBoost | Combined | 0.8459 | 0.6546 | 2.83 |

For a team that could contact 141 customers, each structured model identified 107 actual churners. Adding synthetic notes reduced that count to 106. The logistic model's overall ranking improved slightly, but that did not improve the top group. I would start with structured features for this use case and validate on another sample before making a deployment decision.

[Current comparison CSV](reports/model_evaluation.csv) · [JSON](reports/model_evaluation.json). Other tracked figures, lift tables and binary models are historical until regenerated locally.

## Evaluation

- Split customer rows 80/20 with stratification and seed 42. Fit imputers, scaling and category encoding on training rows only.
- Generate notes from account attributes. They contain no independent support history. Keep the pretrained text encoder frozen.
- Compare four models on one holdout using ROC-AUC, average precision, precision, recall, F1 and lift. Rank ties in input order and round the first tenth up to a whole customer.
- Earlier reports, notebooks and checked-in model binaries predate this protocol. Treat them as historical. Retrain before scoring. A fixed, previously inspected holdout is useful for comparison but does not establish performance on new production data.

## Run locally

Use Python 3.11 in a fresh environment. Download the [IBM sample](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) and save it as data/raw/Telco-Customer-Churn.csv. The first run downloads all-MiniLM-L6-v2.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/train_model.py --input data/raw/Telco-Customer-Churn.csv
python src/evaluate_model.py
python -m streamlit run app/streamlit_app.py
```

The evaluation writes reports/model_evaluation.csv. Rows ending in _structured exclude the embeddings. The app uses the combined logistic model and training rows for SHAP explanations. [SQL examples](sql/) cover customer segments and revenue exposure. Neither predicted churn nor revenue exposure measures the effect of a retention campaign.
