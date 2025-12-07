# XGBoost ActualTheo Prediction Project  
**Master’s Capstone – Project Planning & Task Breakdown**  

This document outlines the phased plan for the XGBoost ActualTheo prediction project. The project will progress through structured phases, with each phase delivering tangible outputs to support the final executive presentation.  

---

## Phase 1: Data Preparation (Week 1–2)  
**Tasks:**  
- [X] Load the CSV dataset into Python (`pandas`).  
- [X] Explore data: check missing values, outliers, and data types.  
- [X] Clean data: impute/drop missing values, correct types, remove duplicates.  
- [X] Sort/index each customer’s data chronologically (create sequential quarter index if needed).  
- [X] Select required features:  
  - [X] Q-1 Theo, Q-2 Theo, Q-3 Theo  
  - [X] Q-1 Visits, Q-2 Visits  
  - [X] Age, Distance_From_Prop, PD Program  
  - [X] ActualTheo  
- [X] Remove leakage-prone columns (e.g., current quarter’s GamingTheo, GamingWin).  
- [X] Save cleaned dataset for modeling.  

**Deliverable:**  
✅ Cleaned, feature-selected dataset ready for modeling.  

---

## Phase 2: Exploratory Data Analysis (Week 2)  
**Tasks:**  
- [X] Visualize feature distributions and detect anomalies.  
- [X] Analyze correlations between features and ActualTheo.  
- [X] Summarize descriptive statistics (mean, median, min, max).  
- [X] Document key patterns/insights (which features appear most predictive).  

**Deliverable:**  
✅ EDA summary report with plots and findings (to include in appendix or slides).  

---

## Phase 3: Model Development (Week 3–4)  
**Tasks:**  
- [ ] Split data into training/testing sets using **time-based split** (train: earlier quarters, test: later quarters).  
- [ ] Set up XGBoost regression model (via `scikit-learn` or `xgboost`).  
- [ ] Train the model on training set.  
- [ ] (Optional) Perform hyperparameter tuning (grid/random search).  
- [ ] Generate predictions for test set.  

**Deliverable:**  
✅ Trained XGBoost model and test set predictions.  

---

## Phase 4: Model Evaluation & Explainability (Week 4–5)  
**Tasks:**  
- [ ] Evaluate model with metrics: MAE, RMSE, R².  
- [ ] Create scatter plot: Predicted vs. Actual ActualTheo.  
- [ ] Apply SHAP for feature importance (global + individual explanations).  
- [ ] Generate SHAP waterfall plots for sample customers (e.g., Customer 18).  

**Deliverable:**  
✅ Model performance report + SHAP explainability visuals.  

---

## Phase 5: Results Analysis & Business Translation (Week 5–6)  
**Tasks:**  
- [ ] Summarize model performance: accuracy, top features, example predictions.  
- [ ] Segment customers by predicted ActualTheo (high, medium, low).  
- [ ] Highlight business implications for marketing/operations.  
- [ ] Draft actionable recommendations.  

**Deliverable:**  
✅ Written results summary + business recommendations (to support presentation).  

---

## Phase 6: Executive Presentation Preparation (Week 6–7)  
**Tasks:**  
- [ ] Draft slide deck (problem → approach → results → business value → next steps).  
- [ ] Insert visuals: dataset overview, model performance, SHAP plots, customer examples.  
- [ ] Rehearse delivery: emphasize clarity and business impact.  
- [ ] Prepare answers to expected executive questions (accuracy, trust, implementation, ROI).  

**Deliverable:**  
✅ Final executive presentation slide deck.  

---

## Final Deliverables Checklist  
- [ ] Cleaned dataset (Phase 1)  
- [ ] EDA report (Phase 2)  
- [ ] Trained XGBoost model + predictions (Phase 3)  
- [ ] Model evaluation + SHAP visuals (Phase 4)  
- [ ] Business analysis + recommendations (Phase 5)  
- [ ] Executive presentation deck (Phase 6)  
