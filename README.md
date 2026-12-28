# Medical Insurance Cost Prediction

Predicting annual individual medical insurance charges using exploratory data analysis and six regression models in Python and scikit-learn.

## Dataset
[Medical Cost Personal dataset (Kaggle)](https://www.kaggle.com/datasets/abdullahcetin/mirichoi0218insurance): 1,338 records with age, sex, BMI, children, smoker status, region and charges.

## Approach
1. Checked for missing values
2. Explored charges by smoker status, region, age and BMI
3. Grouped customers into BMI cohorts and one-hot encoded categorical features
4. Split the data 85/15 and scaled features for Linear Regression, K-NN and SVR
5. Compared six models using MAE, RMSE and R²

## Results (test set)
| Model | MAE ($) | RMSE ($) | R² |
|---|---|---|---|
| Gradient Boosting | 2,623 | 4,716 | 0.853 |
| Decision Tree | 2,851 | 4,731 | 0.852 |
| Random Forest | 2,679 | 4,747 | 0.851 |
| SVR | 1,735 | 4,963 | 0.837 |
| K-NN | 3,142 | 5,249 | 0.818 |
| Linear Regression | 4,546 | 6,360 | 0.733 |

Gradient Boosting has the highest R² and lowest RMSE, while SVR has the lowest MAE.

## Key findings
- Smoking status is by far the strongest cost driver, followed by BMI and age
- Tree-based models clearly outperform Linear Regression

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter Notebook

## How to run
1. Install: `pip install pandas numpy matplotlib seaborn scikit-learn notebook`
2. Download `insurance.csv` from Kaggle into the same folder as the notebook
3. Open the notebook and run all cells
