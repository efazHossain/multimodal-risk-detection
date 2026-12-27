# Customer churn risk detection

Do synthetic notes add predictive value beyond the customer attributes used to generate them? This project compares logistic regression and XGBoost on the same customers, with and without Sentence-BERT embeddings.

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
