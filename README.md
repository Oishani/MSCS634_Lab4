# MSCS-634: Advanced Big Data and Data Mining
### Lab 4: Regression Analysis with Regularization Techniques

**Name:** Oishani Ganguly
---

## Purpose

The goal of this lab is to explore and compare multiple regression techniques — including regularization-based approaches — using the Diabetes Dataset from sklearn. Specifically, the lab covers:

- **Data Preparation:** Loading and exploring the Diabetes dataset, examining feature distributions, computing feature–target correlations, and establishing a consistent 80/20 train/test split used across all models
- **Simple Linear Regression:** Establishing a single-feature baseline using BMI (the most correlated predictor) to understand the model's fundamental behavior before adding complexity
- **Multiple Linear Regression:** Extending the model to all 10 features to capture combined clinical effects on disease progression, and examining which features carry the most weight
- **Polynomial Regression:** Testing degrees 1, 2, and 3 to demonstrate how increasing polynomial complexity improves training fit while eventually causing severe overfitting on the test set
- **Ridge and Lasso Regularization:** Applying L2 (Ridge) and L1 (Lasso) penalties across a range of alpha values to observe how regularization controls overfitting, manages multicollinearity, and — in the case of Lasso — performs automatic feature selection
- **Model Comparison:** Synthesizing all results into a single comparison table and visualization to identify the best-performing model and draw conclusions about the trade-offs between simplicity, expressiveness, and generalizability

The dataset used is the [Diabetes Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) from `sklearn.datasets`, which contains 442 patient samples with 10 standardized clinical features and a continuous disease progression target.

---

## Key Insights

### Simple Linear Regression

- Using BMI alone as the predictor yields an R² of approximately 0.33 — a meaningful but limited result, confirming that BMI is a strong individual predictor but insufficient on its own.
- The regression line captures a clear positive relationship between BMI and disease progression, consistent with clinical understanding. The actual vs. predicted scatter shows wide residuals, establishing the performance floor that subsequent models must improve upon.

### Multiple Linear Regression

- Including all 10 features raises R² to approximately 0.53 — the single largest performance jump in the lab. This confirms that the other clinical measurements (particularly serum values `s5` and `s1`) carry real predictive signal.
- Several serum measurements (`s1`–`s6`) are clinically correlated with each other, leading to inflated and partially-canceling coefficients in the OLS solution. This multicollinearity is the primary motivation for regularization.

### Polynomial Regression

- Degree-2 polynomial features (65 expanded features) provide a modest improvement over linear regression by capturing non-linear interactions between clinical variables.
- Degree-3 (285 features from 442 samples) produces near-perfect training R² but catastrophic test performance — a clear demonstration of overfitting. The train/test R² divergence plot makes this visually unmistakable.
- This result directly motivates regularization: adding model complexity without controlling for it leads to memorization of training noise rather than generalizable patterns.

### Ridge and Lasso Regression

- **Ridge (L2)** performs comparably to Multiple Linear Regression across a wide range of alpha values on this pre-scaled dataset. Its primary benefit is numerical stability — shrinking the inflated serum feature coefficients toward zero reduces variance in the coefficient estimates without eliminating any feature.
- **Lasso (L1)** demonstrates feature selection behavior: as alpha increases, progressively more feature coefficients are driven to exactly zero. The features that survive aggressive Lasso regularization — primarily `bmi` and `s5` — are confirmed to be the most informative, consistent with the Step 1 correlation analysis.
- Neither regularized model dramatically outperforms plain Multiple LR on this small, clean dataset. The advantage of regularization would compound significantly with more features, more noise, or stronger multicollinearity.

### Final Model Ranking

Multiple Linear Regression and Ridge Regression (low alpha) achieve the best test-set performance. Ridge at a modest alpha is the preferred deployment choice: it matches OLS accuracy while providing greater stability against the correlated serum features.

---

## Challenges and Decisions

**Single Feature Selection for Simple LR:**
BMI was selected as the independent variable for Simple Linear Regression because it has the highest absolute correlation with the target variable. Using the best available single feature produces the most meaningful baseline — a weak, arbitrarily chosen feature would understate what Simple LR can achieve.

**Consistent Train/Test Split:**
A single 80/20 split with `random_state=42` was established at the outset and reused identically across all five model types. This ensures that metric differences reflect model quality rather than test set composition. A stratified split was not applied since the target is continuous.

**Polynomial Degree Selection:**
Degree-3 is included specifically to demonstrate overfitting — it is not presented as a viable production model. Degree-2 is the "best" polynomial model reported in the summary table because it offers improved expressiveness without the severe generalization failure of degree-3. A Pipeline (PolynomialFeatures → StandardScaler → LinearRegression) was used to prevent data leakage from the expanded feature set.

**Alpha Range for Regularization:**
Alpha values of {0.01, 0.1, 1.0, 10.0, 100.0} span four orders of magnitude on a log scale, which is the conventional approach for hyperparameter search when the optimal value is unknown. This range is sufficient to observe both the low-penalty regime (where Ridge/Lasso approximate OLS) and the high-penalty regime (where underfitting begins and Lasso zeros out multiple features).

**Visualization Design:**
All charts were built with `matplotlib` only to ensure the notebook runs in any standard Python environment without additional dependencies.
