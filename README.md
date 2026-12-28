# Gold Price Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/ML-Regression-10B981)
![Dataset](https://img.shields.io/badge/Dataset-2008--2018%20(2%2C290%20rows)-2563EB)
![Report](https://img.shields.io/badge/Paper-PDF-DC2626)](./Gold_Price_Prediction_Report.pdf)

A machine learning study forecasting gold prices (`GLD`) from historical financial market indicators—equity index (`SPX`), oil fund (`USO`), silver (`SLV`), and exchange rate (`EUR/USD`)—covering the period **2008–2018**. Implemented in Python, the workflow compares statistical and ensemble regression models to capture both linear and non-linear market relationships.

---

## Key Highlights

- **Problem:** Predict gold prices (`GLD`) from concurrent market indicators (`SPX`, `USO`, `SLV`, `EUR/USD`).
- **Dataset:** **2,290** complete records spanning **2008–2018** with an **80% / 20%** train–test split (**1,832** train / **458** test samples).
- **Models Evaluated:** Multiple Linear Regression, Random Forest Regression, and Gradient Boosting Regression (with Random Forest highlighted as the primary model in the final evaluation).
- **Key Finding:** Silver (`SLV`) exhibits the strongest linear correlation with gold (`0.9`), while ensemble learning with Random Forest closely tracks actual `GLD` trends across the test set, outperforming purely linear assumptions.
- **Full Report:** [`Gold_Price_Prediction_Report.pdf`](./Gold_Price_Prediction_Report.pdf)

---

## Dataset Overview

The dataset contains **2,290** rows across five numerical financial series plus `Date`, with no missing values reported in the summary counts.

| Column | Description | Role |
| :--- | :--- | :--- |
| `Date` | Trading date (`MM/DD/YYYY`, starting `1/2/2008`) | Index / Timestamp |
| `SPX` | Stock market index (S&P 500) | Feature |
| `USO` | Oil fund index | Feature |
| `SLV` | Silver price | Feature |
| `EUR/USD` | Euro to US Dollar exchange rate | Feature |
| `GLD` | Gold price | **Target** |

### Sample Records (First 5 Rows)

| Index | Date | SPX | GLD | USO | SLV | EUR/USD |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 1/2/2008 | 1447.160034 | 84.860001 | 78.470001 | 15.180 | 1.471692 |
| 1 | 1/3/2008 | 1447.160034 | 85.570000 | 78.370003 | 15.285 | 1.474491 |
| 2 | 1/4/2008 | 1411.630005 | 85.129997 | 77.309998 | 15.167 | 1.475492 |
| 3 | 1/7/2008 | 1416.180054 | 84.769997 | 75.500000 | 15.053 | 1.468299 |
| 4 | 1/8/2008 | 1390.189941 | 86.779999 | 76.059998 | 15.590 | 1.557099 |

### Descriptive Statistics

| Statistic | SPX | GLD | USO | SLV | EUR/USD |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **count** | 2290.000000 | 2290.000000 | 2290.000000 | 2290.000000 | 2290.000000 |
| **mean** | 1654.315776 | 122.732875 | 31.842221 | 20.084997 | 1.283653 |
| **std** | 519.111540 | 23.283346 | 19.523517 | 7.092566 | 0.131547 |
| **min** | 676.530029 | 70.000000 | 7.960000 | 8.850000 | 1.039047 |
| **25%** | 1239.874969 | 109.725000 | 14.380000 | 15.570000 | 1.171313 |
| **50%** | 1551.434998 | 120.580002 | 33.869999 | 17.268500 | 1.303297 |
| **75%** | 2073.010070 | 132.840004 | 37.827501 | 22.882500 | 1.369971 |
| **max** | 2872.870117 | 184.589996 | 117.480003 | 47.259998 | 1.598798 |

---

## Exploratory Data Analysis

### Gold Price Distribution (`Figure 01` in Report)
- Across 2008–2018, `GLD` spans from **70.00** to **184.59** (mean **122.73**, median **120.58**).
- The histogram and KDE curve show a multi-modal distribution centered around **120** (dominant density peak), with smaller secondary clusters near **90** and **160**.

### Correlation Matrix (`Figure 02` in Report)

| Feature | SPX | GLD | USO | SLV | EUR/USD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SPX** | 1.0 | 0.0 | -0.6 | -0.3 | -0.7 |
| **GLD** | 0.0 | 1.0 | -0.2 | **0.9** | -0.0 |
| **USO** | -0.6 | -0.2 | 1.0 | 0.2 | 0.8 |
| **SLV** | -0.3 | **0.9** | 0.2 | 1.0 | 0.3 |
| **EUR/USD** | -0.7 | -0.0 | 0.8 | 0.3 | 1.0 |

**Notable relationships:**
- **`GLD` ↔ `SLV` (`0.9`):** Strongest positive linear relationship with the target variable.
- **`USO` ↔ `EUR/USD` (`0.8`):** Strong co-movement between oil prices and the Euro/Dollar exchange rate.
- **`SPX` ↔ `EUR/USD` (`-0.7`) & `SPX` ↔ `USO` (`-0.6`):** Strong inverse correlations.
- **`GLD` ↔ `SPX` (`0.0`), `EUR/USD` (`-0.0`), `USO` (`-0.2`):** Weak or near-zero linear correlation individually, motivating non-linear tree-based models.

---

## Methodology

### 1. Data Split & Preprocessing
- The dataset (**2,290** records) is partitioned into **80% training** (**1,832** samples) and **20% testing** (**458** samples).
- Correlation analysis and exploratory distribution inspection are used to evaluate feature relevance prior to modeling.

### 2. Regression Models
Implemented in **Python**:

- **Multiple Linear Regression** — Models linear dependence between gold price ($Y$) and multiple market features ($X_1, X_2, \dots, X_p$):

$$Y = a + b_1 X_1 + b_2 X_2 + \dots + b_p X_p$$

- **Random Forest Regression** — An ensemble of decision trees using **bootstrap aggregation (bagging)** to reduce variance, mitigate overfitting compared to single deep trees, capture non-linear interactions, and support feature importance analysis.
- **Gradient Boosting Regression** — Sequential ensemble regression model included in the Python implementation for comparative evaluation.

### 3. Evaluation Metrics & Diagnostics
Model assessment in the study uses:
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **$R^2$** (Coefficient of Determination)
- **Residual analysis** to inspect systematic deviations and identify unexpected market regimes where predictions diverge.

---

## Results & Discussion

- **Actual vs. Predicted Comparison (`Figure 03` in Report):** Evaluated over the **458**-point test set (`20%` split), the predicted `GLD` trajectory closely overlaps actual gold prices across the full range (~`70` to ~`180`).
- **Error Behavior:** Minor visual discrepancies occur around abrupt fluctuations, consistent with sudden market events or unmodeled macroeconomic shocks (such as inflation expectations, interest rate changes, or investor sentiment).
- **Model Takeaway:** The **Random Forest** model effectively captures the underlying patterns connecting `GLD` to `SPX`, `USO`, `SLV`, and `EUR/USD`, demonstrating strong potential for financial forecasting.
- *Note:* The attached report presents the visual Actual vs. Predicted evaluation (`Figure 03`) without reporting tabulated scalar `MSE`, `RMSE`, `MAE`, or `R²` values.

---

## Environment Setup

To run or reproduce the Python workflow in this project locally, install standard scientific and machine learning libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### Documented Project File
- `Gold_Price_Prediction_Report.pdf` — Full 4-page technical report covering abstract, literature review, methodology, dataset summary tables, exploratory/correlation plots, and results discussion.

---

## Future Improvements

1. **Publish Quantitative Benchmark Table:** Report exact test-set `MSE`, `RMSE`, `MAE`, and `R²` side by side for Linear Regression, Random Forest, and Gradient Boosting.
2. **Time-Series Validation:** Replace random train/test splitting with chronological splitting and walk-forward cross-validation to prevent look-ahead leakage.
3. **Feature Engineering & Macro Data:** Add lagged prices, rolling moving averages, volatility measures, inflation rates, interest rates, and a USD index.
4. **Sequence Modeling:** Implement and benchmark deep time-series architectures such as **LSTM** or **GRU** against the tree-based regressors.
5. **Hyperparameter Tuning & Diagnostics:** Tune ensemble parameters via cross-validation and export standalone residual-vs-predicted plots and feature importance rankings.

---

<details>
<summary><strong>References (from Report)</strong></summary>

1. W. Du and J. Schreger, "Local Currency Sovereign Risk," *SSRN Scholarly Paper ID 2976788*, Dec. 2013.
2. J. Jagerson and S. W. Hansen, *All About Investing in Gold*, McGraw-Hill Publishing, 2011.
3. H. Naser, "Can Gold Investments Provide a Good Hedge Against Inflation? An Empirical Analysis," *Int. J. Econ. Financ. Issues*, vol. 7, no. 1, pp. 470–475, 2017.
4. P. Khaemasunun, "Forecasting Thai gold prices," 2014.
5. S. M. Hammoudeh, Y. Yuan, M. McAleer, and M. A. Thompson, "Precious metals-exchange rate volatility transmissions and hedging strategies," *Int. Rev. Econ. Finance*, vol. 19, no. 4, pp. 633–647, 2010.
6. A. Han, K. K. Lai, S. Wang, and S. Xu, "An interval method for studying the relationship between the Australian dollar exchange rate and the gold price," *J. Syst. Sci. Complex.*, vol. 25, no. 1, pp. 121–132, 2012.
7. B. T. Ewing and F. Malik, "Volatility transmission between gold and oil futures under structural breaks," *Int. Rev. Econ. Finance*, vol. 25, pp. 113–121, 2013.
8. D. Ghosh, E. J. Levin, P. Macmillan, and R. E. Wright, "Gold as an inflation hedge?," *Stud. Econ. Finance*, vol. 22, no. 1, pp. 1–25, 2004.
9. H. Mombeini and A. Yazdani-Chamzini, "Modeling gold price via artificial neural network," *J. Econ. Bus. Manag.*, vol. 3, no. 7, pp. 699–703, 2015.

</details>

---
