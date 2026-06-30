# House Price Prediction using Linear Regression
### AI & Machine Learning — Task 1 (California Housing Dataset)

**Name:** Janani.S
**Department:** Computer Science and Engineering (CSE)
**Internship:** Artificial Intelligence & Machine Learning — Maincrafts Technology

## Objective
This project walks through the full machine learning workflow — data loading,
exploratory data analysis (EDA), preprocessing, model training, evaluation, and
reporting — using a **Linear Regression** model to predict median house values
from the **California Housing** dataset.

## What's in this repo
| File | Description |
|---|---|
| `task1_ml_linear_regression.ipynb` | Full Jupyter notebook: EDA, training, evaluation, coefficient analysis, actual-vs-predicted, residual analysis, future improvements |
| `Task1_Report.pdf` | Project report summarizing EDA, model, metrics, and improvement ideas |

## Tech Stack
Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter Notebook

## Dataset
California Housing Dataset (built into scikit-learn), 20,640 records, 9 columns,
no missing values.

**Input features:** MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup,
Latitude, Longitude
**Target:** HouseValue (median house price)

## Workflow
1. Load the California Housing dataset
2. Exploratory Data Analysis (shape, info, statistical summary, missing values, histograms, correlation heatmap)
3. Train/test split (80% / 20%)
4. Train a `LinearRegression` model
5. Evaluate using **MAE**, **RMSE**, and **R² Score**
6. Analyze feature coefficients (feature importance)
7. Actual vs. Predicted analysis
8. Residual analysis (model diagnostics)
9. Save the trained model with `pickle`
10. Document ideas for improving the model

## Results
| Metric | Value |
|---|---|
| MAE | 0.5332 |
| RMSE | 0.7456 |
| R² Score | 0.5758 |

*(Target is in units of $100,000, as defined by the California Housing dataset.)*

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook task1_ml_linear_regression.ipynb
```

## Key Takeaways
- `AveBedrms` and `MedInc` (median income) carry the strongest positive coefficients in the model.
- Location features (`Latitude`, `Longitude`) have a strong negative effect — prices vary meaningfully by region.
- Residuals are randomly scattered around zero with no major systematic pattern, indicating a reasonable linear fit without major bias.
- A simple Linear Regression model is a solid, interpretable baseline — Random Forest, Gradient Boosting/XGBoost, regularization (Ridge/Lasso), feature engineering, and cross-validation are natural next steps to improve accuracy further.

## Future Improvements
- Feature Scaling
- Feature Engineering
- Outlier Detection and Removal
- Polynomial Regression
- Ridge / Lasso Regression
- Random Forest Regressor
- Gradient Boosting / XGBoost
- Hyperparameter Tuning (GridSearchCV)
- Cross-Validation for better generalization

## References
- Scikit-learn Documentation
- Python Documentation
- Pandas Documentation
- NumPy Documentation
- Matplotlib Documentation
- Seaborn Documentation

## Author
Built as part of the Artificial Intelligence & Machine Learning internship task
at **Maincrafts Technology**.
