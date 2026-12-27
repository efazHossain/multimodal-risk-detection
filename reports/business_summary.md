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
