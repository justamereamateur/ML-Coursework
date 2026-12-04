================================================================================

MOTORCYCLE ACCIDENT SEVERITY PREDICTION — PROJECT README

================================================================================



1. PROJECT OVERVIEW

--------------------------------------------------------------------------------

This project analyzes motorcycle road accident records from Bangladesh to predict

accident severity ("No Accident", "Moderate Accident", and "Severe Accident").

The goal is to examine how rider characteristics, traffic exposure, and road/

environmental conditions relate to crash severity in order to support safety

agencies, insurers, and infrastructure planners.



2. DATASET SUMMARY

--------------------------------------------------------------------------------

- Source: Mendeley Data (https://data.mendeley.com/datasets/rm8t8kmhpj/3)

- Raw Dimensions: 15,102 rows x 21 columns (2 rows with missing values removed,

  leaving 15,100 clean observations)

- Target Variable: Accident_Severity (3 classes: Moderate ~5,350; No Accident

  ~5,100; Severe ~4,650)

- Predictor Features (20):

  * Rider Attributes: Biker Age, Biker Occupation, Biker Education Level,

    Riding Experience, Talk While Riding, Smoke While Riding, Wearing Helmet,

    Motorcycle Ownership, Valid Driving License, Biker Alcohol

  * Traffic & Vehicle Context: Daily Travel Distance, Traffic Density,

    Speed Limit, Bike Speed, Number of Vehicles, Bike Condition

  * Environment & Time: Road Type, Road Condition, Weather, Time of Day



3. PREPROCESSING & METHODOLOGY

--------------------------------------------------------------------------------

- Train/Test Split: 80% Training (12,080 rows) / 20% Testing (3,020 rows),

  performed prior to fitting transformers to prevent data leakage.

- Preprocessing Pipeline (fitted on training data only):

  * Numeric features: Median imputation + StandardScaler

  * Categorical features: Most-frequent imputation + OneHotEncoder

- Models Evaluated (Baseline + 5-Fold Stratified GridSearchCV):

  1. Logistic Regression (Linear baseline)

  2. K-Nearest Neighbors / KNN (Distance-based neighborhood model)

  3. Gaussian Naive Bayes (Probabilistic benchmark)



4. EVALUATION METRICS & RESULTS SUMMARY

--------------------------------------------------------------------------------

Metrics tracked: Accuracy, Precision, Recall (identical to TPR), F1 Score,

True Negative Rate (TNR), and Area Under the ROC Curve (AUC).



Approximate Test Performance (tuning yielded only minor shifts from baseline):

- KNN:                 Core metrics ~0.936 | TNR ~0.967 | AUC ~0.987

- Logistic Regression: Core metrics ~0.840 | TNR ~0.919 | AUC ~0.953

- Gaussian Naive Bayes:Core metrics ~0.805 | TNR ~0.900 | AUC ~0.930



5. FINAL MODEL SELECTION

--------------------------------------------------------------------------------

- Selected Final Model: Logistic Regression

- Rationale: Although KNN achieved the highest raw scores (~0.936), correlated

  predictors in the dataset (e.g., Biker Age with Riding Experience, and Speed

  Limit with Bike Speed) can disproportionately reinforce Euclidean distance

  proximity. Logistic Regression is selected over Gaussian Naive Bayes because

  it achieves higher overall performance (~0.84 vs. ~0.805, AUC 0.953 vs. 0.93),

  handles regularization cleanly, and jointly weights correlated features

  without relying on a strict conditional-independence assumption.



6. DATA LIMITATIONS

--------------------------------------------------------------------------------

- Survey-Based Collection: Observations were gathered through field interviews

  with victims and bystanders rather than verified police or sensor records.

- Label/Feature Inconsistencies: Records labeled "No Accident" still report

  1 to 8 vehicles involved (~600 cases per value), indicating potential data

  entry or coding noise that can limit model reliability.



7. REPOSITORY / DELIVERABLES STRUCTURE

--------------------------------------------------------------------------------

- dataset/          : Raw dataset file (15,102 rows)

- notebooks/        : EDA, preprocessing, model training, tuning, and

                      severity-subset visualization scripts

- report/           : Final written analysis (Parts A-D, Conclusion,

                      Limitations, and AI Usage Declaration)

- README.txt        : Project summary and documentation

================================================================================
