# CommerceIQ Delivery Delay Risk: Model Evaluation

**Project:** CommerceIQ — AI-Powered Predictive Business Intelligence Platform  
**Target:** Delivered orders arriving more than three calendar days after the estimated delivery date  
**Evaluation scope:** Logistic Regression, Random Forest, and XGBoost baselines

## 1. Executive Summary

This report documents an approval-time delivery-delay prediction baseline and its final chronological evaluation. The final test artifacts were **reconstructed** from the cleaned Olist source data because the original final-test features and labels had never been persisted. The reconstructed cohort follows the documented inclusive approval-date window of May 1–August 17, 2018 and uses an actual-delivery maturity cutoff strictly before November 1, 2018 at 00:00.

The test set contains 23,917 delivered orders and 660 late orders (2.759543%). Logistic Regression had the strongest final-test ranking results (Average Precision 0.040040; ROC-AUC 0.576473), while all models had substantially lower precision and recall on test than validation. The validation advantage Random Forest had at a top-5% alert capacity did not carry over: Logistic Regression had the highest test precision at 5% and 10% capacity, and XGBoost led at 1%. These findings are descriptive final-test results, not a basis for another model-selection or threshold-tuning cycle.

The models show modest exploratory signal, but class imbalance, probability calibration concerns, period and geographic shifts, and the historical nature of Olist data prevent any production-readiness claim.

## 2. Business Problem

The business objective is to identify delivered orders at elevated risk of arriving late, early enough to support operational review or proactive customer communication. The modeled prediction point is order approval. Accordingly, predictors are restricted to order, basket, customer-geography, and seller-geography information constructed from the existing feature-engineering workflow.

The target is retrospective and conditional on an order eventually being delivered with the required timestamps. It does not predict cancellations, undelivered orders, or all fulfillment failures.

## 3. Dataset and Target Definition

The initial eligible feature dataset in [Notebook 05](../05_delivery_delay_feature_engineering.ipynb) contains 96,456 delivered orders with valid approval, actual delivery, and estimated delivery timestamps. Its target distribution is 91,792 non-late orders and 4,664 late orders.

The target uses normalized calendar dates:

```text
delay_calendar_days =
    actual_delivery_date.normalize()
    - estimated_delivery_date.normalize()

target = 1 when delay_calendar_days > 3; otherwise 0
```

Thus, an order is positive only if it is more than three calendar days late. Actual delivery and estimated delivery timestamps are used for cohort eligibility and label construction, never as predictors. Raw identifiers are also excluded from the feature matrix.

## 4. Feature Engineering

The approved 21 predictors are:

`approval_hour`, `approval_day_of_week`, `approval_month`, `approval_is_weekend`, `purchase_to_approval_hours`, `item_count`, `unique_product_count`, `unique_seller_count`, `total_price`, `total_freight`, `total_order_value`, `average_item_price`, `average_freight`, `unique_category_count`, `total_product_weight`, `average_product_weight`, `average_product_volume`, `missing_product_measurements`, `customer_state`, `seller_state_count`, and `same_state_seller_fraction`.

Order items are aggregated to one row per order. Product/category measurements and seller/customer geography are joined using explicit cardinality checks. `order_id` is retained separately for traceability and audit, not supplied to the models. The same 21 columns, ordering, and compatible dtypes were verified across training, validation, and reconstructed test data. The test feature set contained four missing values in each of `total_product_weight` and `average_product_weight`; pipeline imputers handle these values.

## 5. Chronological Train, Validation, and Test Strategy

The split is based on normalized **approval date**, not purchase date. Delivery maturity uses the actual delivery timestamp, with strict “before” comparisons at midnight cutoffs.

| Partition | Approval-date window | Delivery maturity rule | Rows | Non-late | Late |
|---|---|---|---:|---:|---:|
| Training | Through 2017-10-31 inclusive | Actual delivery `< 2018-01-01 00:00` | 30,794 | 29,992 | 802 |
| Validation | 2018-01-01 through 2018-02-28 inclusive | Actual delivery `< 2018-05-01 00:00` | 13,491 | 12,542 | 949 |
| Final test | 2018-05-01 through 2018-08-17 inclusive | Actual delivery `< 2018-11-01 00:00` | 23,917 | 23,257 | 660 |

The original final-test artifacts were **not saved**. The final-test partition was reconstructed and explicitly persisted later using the approved rules; it must not be described as an originally saved test set. Training and validation order IDs were recovered from the source using the original split rules. The reconstruction notebook verified no duplicate IDs, no pairwise train/validation/test ID overlaps, and disjoint approval-date ranges. The separate test ID audit file is not part of the predictors.

Training prevalence was 2.60%, validation prevalence 7.034319%, and final-test prevalence 2.759543%. The validation period therefore had a substantially higher positive prevalence than the later test period.

## 6. Model Architectures and Training Configuration

All preprocessing was inside scikit-learn pipelines and fit on training data only. The numeric group used median imputation. Categorical columns (`customer_state`, `approval_month`, `approval_day_of_week`) used most-frequent imputation and one-hot encoding with unknown values ignored.

| Model | Configuration |
|---|---|
| Logistic Regression | Standardized numeric variables; one-hot encoded categorical variables; `class_weight="balanced"`, `random_state=42`, `max_iter=2000`. |
| Random Forest | 300 trees; `class_weight="balanced_subsample"`; `max_depth=12`; `min_samples_split=10`; `min_samples_leaf=5`; `random_state=42`; `n_jobs=-1`. |
| XGBoost | 400 estimators; depth 3; learning rate 0.03; subsample and column sample 0.8; `min_child_weight=5`; `reg_lambda=5`; binary logistic objective; `eval_metric="aucpr"`; histogram tree method; training-derived `scale_pos_weight=37.3965`; `random_state=42`; `n_jobs=-1`. |

The XGBoost class-weight ratio was calculated from the training labels (29,992 class 0 to 802 class 1). No SMOTE, validation-driven hyperparameter tuning, or test-based model changes were used.

## 7. Validation Results

Metrics below use the same 13,491-row validation cohort. The PR baseline is validation prevalence, 7.034319%. Precision, recall, and F1 use threshold 0.50.

| Model | Average Precision | ROC-AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.107323 | 0.625435 | 0.112500 | 0.578504 | 0.188369 | 0.228736 |
| Random Forest | 0.101175 | 0.611350 | 0.124294 | 0.092729 | 0.106216 | 0.137770 |
| XGBoost | 0.096036 | 0.606117 | 0.105015 | 0.445732 | 0.169982 | 0.197044 |

Logistic Regression led on validation Average Precision, ROC-AUC, recall, and F1. Random Forest had the highest threshold-0.50 precision, but substantially lower recall. Validation results informed the prior model comparison; they are not final-test evidence.

## 8. Final Test Results

The final test evaluation used the reconstructed 23,917-row test cohort once. The PR baseline is the observed test prevalence, 2.759543%. Precision, recall, and F1 use threshold 0.50.

| Model | Average Precision | ROC-AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | **0.040040** | **0.576473** | **0.043961** | **0.306061** | **0.076879** | 0.179099 |
| Random Forest | 0.033102 | 0.551605 | 0.039666 | 0.057576 | 0.046972 | **0.122594** |
| XGBoost | 0.034838 | 0.555953 | 0.033871 | 0.286364 | 0.060577 | 0.173916 |

Confusion matrices use `[[TN, FP], [FN, TP]]`:

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 18,864 | 4,393 | 458 | 202 |
| Random Forest | 22,337 | 920 | 622 | 38 |
| XGBoost | 17,866 | 5,391 | 471 | 189 |

Logistic Regression had the strongest test ranking performance, but the absolute Average Precision and ROC-AUC were modest. At threshold 0.50, all three models generated many false alerts relative to true late-order alerts.

## 9. Validation-versus-Test Comparison

Values below are validation → final test, using the same definitions and threshold. The test-minus-validation differences are included to make the change explicit.

| Model | AP | ROC-AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.107323 → 0.040040 (**−0.067283**) | 0.625435 → 0.576473 (**−0.048962**) | 0.112500 → 0.043961 (**−0.068539**) | 0.578504 → 0.306061 (**−0.272443**) | 0.188369 → 0.076879 (**−0.111489**) | 0.228736 → 0.179099 (**−0.049637**) |
| Random Forest | 0.101175 → 0.033102 (**−0.068073**) | 0.611350 → 0.551605 (**−0.059745**) | 0.124294 → 0.039666 (**−0.084628**) | 0.092729 → 0.057576 (**−0.035153**) | 0.106216 → 0.046972 (**−0.059244**) | 0.137770 → 0.122594 (**−0.015176**) |
| XGBoost | 0.096036 → 0.034838 (**−0.061197**) | 0.606117 → 0.555953 (**−0.050164**) | 0.105015 → 0.033871 (**−0.071144**) | 0.445732 → 0.286364 (**−0.159369**) | 0.169982 → 0.060577 (**−0.109405**) | 0.197044 → 0.173916 (**−0.023129**) |

The validation and test rankings were not fully preserved. Logistic Regression remained the AP and ROC-AUC leader, while XGBoost moved ahead of Random Forest on both measures. Prevalence fell by 4.2748 percentage points from validation to test. Precision and Average Precision are sensitive to prevalence; the decline in these metrics should therefore be interpreted alongside both the prevalence change and the observed ranking/distribution changes, rather than attributed solely to model degradation.

## 10. Operational Alert Capacity Analysis

Capacity analysis ranks each cohort’s risk scores independently and flags `ceil(capacity × cohort size)` orders. Stable sorting makes cutoff ties deterministic; the notebook records cutoff tie counts. Validation counts come from the same top-k analysis as Notebook 10. The table reports precision, recall, true positives, and false positives for both cohorts.

| Capacity | Model | Validation flagged | Validation precision | Validation recall | Validation TP / FP | Test flagged | Test precision | Test recall | Test TP / FP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | Logistic Regression | 135 | 0.1852 | 0.0263 | 25 / 110 | 240 | 0.0375 | 0.0136 | 9 / 231 |
| 1% | Random Forest | 135 | 0.0815 | 0.0116 | 11 / 124 | 240 | 0.0458 | 0.0167 | 11 / 229 |
| 1% | XGBoost | 135 | 0.1333 | 0.0190 | 18 / 117 | 240 | **0.0583** | **0.0212** | 14 / 226 |
| 2% | Logistic Regression | 270 | 0.1370 | 0.0390 | 37 / 233 | 479 | **0.0522** | **0.0379** | 25 / 454 |
| 2% | Random Forest | 270 | 0.1111 | 0.0316 | 30 / 240 | 479 | 0.0438 | 0.0318 | 21 / 458 |
| 2% | XGBoost | 270 | 0.1111 | 0.0316 | 30 / 240 | 479 | **0.0522** | **0.0379** | 25 / 454 |
| 5% | Logistic Regression | 675 | 0.0948 | 0.0674 | 64 / 611 | 1,196 | **0.0594** | **0.1076** | 71 / 1,125 |
| 5% | Random Forest | 675 | **0.1244** | **0.0885** | 84 / 591 | 1,196 | 0.0360 | 0.0652 | 43 / 1,153 |
| 5% | XGBoost | 675 | 0.0948 | 0.0674 | 64 / 611 | 1,196 | 0.0493 | 0.0894 | 59 / 1,137 |
| 10% | Logistic Regression | 1,350 | 0.0963 | 0.1370 | 130 / 1,220 | 2,392 | **0.0527** | **0.1909** | 126 / 2,266 |
| 10% | Random Forest | 1,350 | **0.1289** | **0.1834** | 174 / 1,176 | 2,392 | 0.0376 | 0.1364 | 90 / 2,302 |
| 10% | XGBoost | 1,350 | 0.1044 | 0.1486 | 141 / 1,209 | 2,392 | 0.0410 | 0.1485 | 98 / 2,294 |

At 1% capacity, XGBoost had the highest test precision; at 2%, Logistic Regression and XGBoost tied; Logistic Regression led at 5% and 10%. Random Forest’s validation advantage at 5% was **not preserved** on test (precision 0.1244 validation versus 0.0360 test). The validation-specific Random Forest cutoff of 0.501913 is not a universal production threshold and was not applied to the test set.

Operationally, precision is the proportion of flagged orders that are actually late; recall is the proportion of all late orders captured. At these low prevalences, even a top-ranked alert set contains many non-late orders, and small capacities capture only a small fraction of late deliveries. Selection of any operating policy requires explicit alert capacity and false-positive/false-negative costs; this report does not select one.

## 11. Model Interpretation and Feature Importance

Notebook 07 interpreted the already-fitted Logistic Regression pipeline on validation data. The largest positive state coefficients included Alabama (+2.050934), Pernambuco (+1.185784), and Paraíba (+1.173843); the largest negative state coefficients included Paraná (−1.398971), Minas Gerais (−1.353829), and Rondônia (−1.333231). Coefficient signs describe conditional changes in the model’s late-delivery log-odds, not causal effects. State indicators are relative to the encoded reference category, and rare-category estimates may be unstable.

Validation permutation importance for Logistic Regression ranked `customer_state` highest (mean Average Precision decrease 0.036170), followed by `total_freight` (0.017051), `average_item_price` (0.014103), `average_product_weight` (0.006166), and `purchase_to_approval_hours` (0.004186). These are exploratory validation results, not independent test evidence.

The Random Forest’s leading impurity importances were `purchase_to_approval_hours` (0.089800), `average_freight` (0.089271), `total_freight` (0.077027), `total_order_value` (0.066803), and `average_product_volume` (0.066016). XGBoost’s leading gain importances included customer-state indicators (MG 0.047952; PR 0.034161; BA 0.031027; RS 0.030430; SP 0.029743) and `average_freight` (0.033700).

Importance methods answer different questions and should not be read causally. Coefficients are conditional model associations; permutation importance estimates the change in validation score after shuffling an input; tree impurity/gain values are model-specific split diagnostics. Correlated price, freight, basket, measurement, geography, and calendar features can share or mask importance. Impurity methods can also favor features with many possible splits, and one-hot encoding separates category levels across multiple features.

## 12. Class Imbalance and Calibration Limitations

Late orders are a minority in every partition: 2.60% in training, 7.034319% in validation, and 2.759543% in test. The class-weighted Logistic Regression and Random Forest, and XGBoost’s training-derived `scale_pos_weight`, were used to address imbalance during training. These measures do not make precision high by themselves and can distort absolute probability levels.

Brier scores were lower on test than validation for all three models, but this does **not** establish that the models are calibrated or that calibration improved. Brier scores depend on prevalence and probability distribution; Notebook 10’s reliability diagnostics also showed predicted probabilities can substantially exceed observed late frequencies. No calibration model was fit in the final evaluation. Scores should be treated as risk-ranking outputs, not reliable individual probabilities.

## 13. Temporal and Geographic Distribution Shift

The test cohort is later than validation: validation approvals fall in January–February 2018, while test approvals fall in May–August 2018. Positive prevalence changed from 7.034319% to 2.759543%. Notebook 07’s earlier training/validation analysis found prevalence changes within common customer and seller geographies, not solely from geography composition.

Notebook 11 measured customer-state composition change between validation and test (total variation distance 0.0485). São Paulo’s share increased from 41.346% to 45.466%; Rio de Janeiro’s decreased from 12.608% to 11.615%; Minas Gerais’ decreased from 12.052% to 11.105%. These are descriptive distribution differences, not causal explanations. Temporal and geographic shifts can change score ranking, alert yield, and probability calibration.

## 14. Business Implications

The results support further investigation of risk prioritization, not automated delivery promises or customer outcomes. A fixed alert capacity may be easier to operationalize than a fixed probability cutoff when score distributions and prevalence shift. At 10% capacity, Logistic Regression flagged 2,392 test orders, identified 126 late orders, and produced 2,266 false positives. Teams would need to decide whether that review workload and yield justify intervention.

Proactive customer communication or fulfillment review should remain human-guided and should not imply certainty. Results should be monitored by approval period and geography, with operations defining the acceptable alert volume and costs of missed delays versus unnecessary reviews.

## 15. Limitations and Future Improvements

- The cohort is restricted to delivered orders with valid target timestamps; it does not cover cancellations or unresolved/undelivered orders.
- Olist is historical marketplace data and may not represent current CommerceIQ operations, merchants, routes, or customer mix.
- The target prevalence is low and differs substantially between validation and test; threshold metrics and capacity yields are sensitive to this shift.
- Geographic and temporal relationships can reflect changing operations or data composition and are not causal findings.
- Class weighting and `scale_pos_weight` may impair probability calibration; Brier score alone does not resolve that issue.
- The baseline uses 21 approval-time features. Future research could assess additional features only when their values are genuinely available at prediction time, along with broader time-based validation and predeclared operational costs.
- The test set was reconstructed under an explicitly documented rule because original test artifacts were never saved. The reconstruction passed count, schema, index, ID uniqueness, and partition-overlap checks; it is not an originally persisted split.
- The final test results should remain held out. Do not tune, calibrate, or make another model-selection decision from these results.

## 16. Final Conclusion

Logistic Regression remained the strongest broad-ranking model on the reconstructed final test cohort, with Average Precision 0.040040 and ROC-AUC 0.576473. The validation ranking was not fully preserved because XGBoost moved ahead of Random Forest, and Random Forest’s validation advantage at 5% alert capacity did not generalize. Capacity leaders differed by alert volume, which reinforces that operational performance depends on review constraints and distribution.

The results show some exploratory ranking signal but low precision, limited recall at small capacities, class imbalance, calibration concerns, and temporal/geographic differences. They do not establish production value or readiness. Any future use requires representative current data, a separately justified operational policy, prospective monitoring, and evaluation practices that preserve the final test as a one-time held-out assessment.

### Source notebooks

- [05 — Delivery-delay feature engineering](../05_delivery_delay_feature_engineering.ipynb)
- [06 — Baseline models and persisted train/validation data](../06_delivery_delay_baseline_models.ipynb)
- [07 — Logistic Regression interpretation](../07_delivery_delay_model_interpretation.ipynb)
- [08 — Random Forest baseline](../08_delivery_delay_random_forest.ipynb)
- [09 — XGBoost baseline](../09_delivery_delay_xgboost.ipynb)
- [10 — Validation model comparison](../10_delivery_delay_model_selection.ipynb)
- [10b — Reconstructed final-test artifacts](../10b_reconstruct_final_test_artifacts.ipynb)
- [11 — One-time final test evaluation](../11_delivery_delay_final_test_evaluation.ipynb)
