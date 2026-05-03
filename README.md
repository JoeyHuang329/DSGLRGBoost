## Research: Dynamic Signed Graph-Laplacian Regularized Gradient Boosting for Highly Heterophilic Financial Fraud Networks (DSLRGBoost)

## Initial model training results: 0504, Joey H

| | | tabular | b1 | b2 | c1 | c2 | c3 | b3 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| module | XGBoost | V | V | V | V | V | V | V |
| | dynamic | | V | V | | | | V |
| | signed | | | V | V | | V | V |
| | laplacian | | | | | V | V | V |
| val | AUCPR | 0.0292 | 0.0302 | 0.0306 | | | | 0.0304 |
| | ROC_AUC | 0.7256 | 0.7318 | 0.7336 | | | | 0.7325 |
| | Recall@1% | 0.3360 | 0.0353 | 0.0353 | | | | 0.0327 |
| | Recall@5% | 0.1312 | 0.1321 | 0.1277 | | | | 0.1268 |
| test | AUCPR | 0.0275 | 0.0280 | 0.0285 | | | | 0.0282 |
| | ROC_AUC | 0.7111 | 0.7162 | 0.7173 | | | | 0.7160 |
| | Recall@1% | 0.0272 | 0.0302 | 0.0237 | | | | 0.0246 |
| | Recall@5% | 0.1060 | 0.1060 | 0.1159 | | | | 0.1181 |
