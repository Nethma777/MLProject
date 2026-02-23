# Predicting Extreme Rainfall for Agricultural Flood-Risk in Sri Lanka

## 1. Problem Definition & Dataset Collection

### 1.1 Problem Description and Relevance

Sri Lanka's economy and food security are significantly dependent on agriculture, particularly rice, tea, and vegetable cultivation. Extreme rainfall events frequently result in flooding, crop damage, soil erosion, and disruptions to planting and harvesting schedules. These events not only affect farmers' livelihoods but also influence national food supply stability. Therefore, early identification of potential extreme rainfall days is important for agricultural planning and disaster preparedness.

This project addresses a binary classification problem: predicting whether the following day will experience extreme rainfall, defined as precipitation exceeding 50 mm. The prediction is made using current-day meteorological conditions and recent rainfall history. The selected threshold of 50 mm serves as a proxy indicator for high flood-risk rainfall events. Although this threshold does not directly measure flooding, it represents a meteorologically significant rainfall level that may contribute to agricultural and hydrological risks.

### 1.2 Data Source

Weather data for this study was collected from the Open-Meteo Historical Weather API. The archive endpoint (`https://archive-api.open-meteo.com/v1/archive`) was used to retrieve daily meteorological data for the period from 1 January 2020 to 31 December 2024. The data was requested in the `Asia/Colombo` timezone, and no API key was required.

Data was collected for three geographically distinct and agriculturally important regions in Sri Lanka: **Colombo**, **Kandy**, and **Batticaloa**. These locations represent different climatic zones and rainfall patterns within the country — Colombo (Western coast, flood-prone), Kandy (Central Highlands, landslide risk), and Batticaloa (Eastern coast, cyclone and flood exposure). A Python script (`src/fetch_weather.py`) was developed to automate the process of sending HTTP GET requests and compiling the responses into a structured dataset.

The following daily variables were retrieved:

- Maximum temperature at 2 metres (`temperature_2m_max`)
- Minimum temperature at 2 metres (`temperature_2m_min`)
- Total daily precipitation (`precipitation_sum`)
- Maximum wind speed at 10 metres (`wind_speed_10m_max`)

### 1.3 Features and Target Variable

Feature engineering was performed to enhance the predictive capability of the model. In addition to the raw meteorological variables, several derived features were created to capture temporal rainfall dynamics, soil wetness conditions, and antecedent moisture.

The final feature set consisted of eleven variables:

1. `location_id` — Encoded location (0 = Colombo, 1 = Kandy, 2 = Batticaloa)
2. `temperature_2m_max` — Daily maximum temperature (°C)
3. `temperature_2m_min` — Daily minimum temperature (°C)
4. `temperature_mean` — Mean of max and min temperature
5. `precipitation_sum` — Daily precipitation (mm)
6. `precipitation_rolling_1d` — Total rainfall over the previous 1 day
7. `precipitation_rolling_3d` — Total rainfall over the previous 3 days
8. `precipitation_rolling_7d` — Total rainfall over the previous 7 days
9. `antecedent_precip_index` — Weighted sum of past 7 days' precipitation (decay factor 0.9)
10. `heavy_rain_day` — Binary indicator: 1 if today's precipitation exceeded 50 mm
11. `wind_speed_10m_max` — Maximum wind speed at 10 metres (km/h)

Rolling precipitation features were calculated separately for each location to capture antecedent rainfall accumulation. The Antecedent Precipitation Index (API) was computed using an exponential decay formula: each preceding day's rainfall was weighted by 0.9 raised to the power of its lag, approximating soil saturation dynamics. The `heavy_rain_day` feature flags current-day extreme rainfall, providing the model with contextual information about today's conditions that may influence tomorrow's risk.

The target variable, `high_flood_risk_tomorrow`, was constructed by shifting the precipitation variable forward by one day within each location. The target was defined as 1 if next-day precipitation exceeded 50 mm, and 0 otherwise. This formulation ensures that the model uses only current and past information to predict future events, avoiding data leakage.

### 1.4 Dataset Size

After preprocessing and removal of rows affected by rolling-window initialization and target shifting, the dataset contained **5,478 records**. The dataset covers approximately five years of daily data across three locations.

To avoid data leakage and preserve temporal consistency, a chronological split was applied:

| Split       | Size  | Proportion |
|-------------|-------|------------|
| Training    | 3,834 | 70%        |
| Validation  | 822   | 15%        |
| Test        | 822   | 15%        |

No random shuffling was performed, ensuring that future observations were not used during model training or validation.

### 1.5 Preprocessing Steps

Preprocessing involved several structured steps (`src/preprocess.py`). First, date columns were parsed and organised chronologically. Derived features — including rolling precipitation sums (1, 3, and 7 days), mean temperature, and the Antecedent Precipitation Index — were calculated per location group.

The `heavy_rain_day` binary indicator was derived directly from the daily precipitation column. The target variable was generated using a one-day forward shift operation. Rows containing missing values resulting from rolling computations or target shifting were removed. The categorical location variable was encoded numerically as `location_id`. Since the selected algorithm is tree-based, no feature normalisation or scaling was required.

### 1.6 Ethical Considerations

The dataset consists entirely of publicly available meteorological data retrieved from the Open-Meteo API. No personal, demographic, or sensitive information was used in this study. The data was used strictly for academic and research purposes. Therefore, there are no privacy concerns or issues related to individual-level bias. It is important to note that the model predicts weather-derived flood risk — not actual flood or landslide occurrences — and should not be used as a sole decision-making tool in emergency management without further validation.

---

## 2. Selection of a New Machine Learning Algorithm

### 2.1 Selected Algorithm: XGBoost

The selected algorithm for this project is Extreme Gradient Boosting (**XGBoost**), implemented using the `XGBClassifier` from the `xgboost` library. This algorithm was chosen because it was not covered in the lecture materials and satisfies the assignment requirement of using a new machine learning algorithm while avoiding deep learning models.

### 2.2 Justification for Selection

XGBoost is particularly well-suited for structured tabular data such as the daily meteorological records used in this project. It is an ensemble method based on gradient boosting, where multiple decision trees are trained sequentially to correct the residual errors of previous trees. This approach enables the model to capture nonlinear relationships and feature interactions without requiring manual feature engineering.

Additionally, XGBoost incorporates L1 and L2 regularisation mechanisms that reduce overfitting, making it more robust than a single decision tree. It provides built-in handling for imbalanced datasets through the `scale_pos_weight` parameter — important here because extreme rainfall events (precipitation > 50 mm) are relatively rare compared to non-extreme days. XGBoost also offers native support for an evaluation metric (`logloss`) to monitor validation performance during training.

### 2.3 Differences from Standard Models

Unlike logistic regression, which assumes a linear decision boundary, XGBoost can model complex nonlinear relationships between meteorological variables and rainfall events. Compared to a single decision tree, which may suffer from high variance and overfitting, XGBoost aggregates multiple trees to improve generalisation. Unlike k-nearest neighbours, which relies on storing all training samples and computing distances during inference, XGBoost learns a compact predictive model that is computationally efficient at prediction time.

---

## 3. Model Training and Evaluation

### 3.1 Training Procedure

The model was trained using the chronological training set (`src/train.py`). Hyperparameters were selected based on validation set performance. The `scale_pos_weight` parameter was calculated as the ratio of negative to positive samples in the training set to compensate for class imbalance.

**Hyperparameters:**

| Parameter            | Value                        |
|----------------------|------------------------------|
| `n_estimators`       | 200                          |
| `max_depth`          | 5                            |
| `learning_rate`      | 0.05                         |
| `scale_pos_weight`   | negatives / positives        |
| `eval_metric`        | logloss                      |
| `random_state`       | 42                           |

Training used the validation set as an evaluation set via `eval_set`, enabling monitoring of generalisation during training.

### 3.2 Performance Metrics

Because this is a binary classification problem with severely imbalanced classes (extreme rainfall events represent approximately 0.3% of training records and 1.2% of test records — the higher test prevalence likely reflects temporal variation in rainfall patterns across the five-year period), multiple evaluation metrics were used:

- **Accuracy** — overall correctness, though misleading in highly imbalanced settings.
- **Precision** — fraction of predicted positives that are truly positive.
- **Recall** — fraction of actual positives that the model correctly identifies.
- **F1-score** — harmonic mean of precision and recall.
- **ROC AUC** — measures the model's ability to rank positive instances higher than negative ones across different probability thresholds.

### 3.3 Results and Interpretation

On the test dataset, the model achieved the following results (`outputs/metrics.json`):

| Metric       | Value  |
|--------------|--------|
| Accuracy     | 98.18% |
| Precision    | 0.00   |
| Recall       | 0.00   |
| F1-score     | 0.00   |
| ROC AUC      | 0.8206 |

The high overall accuracy of **98.18%** is largely driven by the dominance of non-extreme rainfall days. The ROC AUC score of approximately **0.82** indicates good discriminatory ability, meaning the model can meaningfully differentiate between extreme and non-extreme rainfall days when assessed across probability thresholds.

Precision, recall, and F1-score for the positive class are 0.0 when using the default classification threshold of 0.5. This reflects the rarity of the positive class (approximately 0.3% in training and 1.2% in test). The model defaults to predicting all instances as non-extreme at this threshold. For practical early-warning systems, a significantly lower probability threshold should be selected to improve recall at an acceptable precision trade-off.

The confusion matrix (see `outputs/figures/confusion_matrix.png`) confirms that nearly all predictions fall into the non-extreme (negative) category, consistent with class imbalance. The ROC curve (`outputs/figures/roc_curve.png`) demonstrates that the model's discriminative performance improves substantially when the classification threshold is adjusted below 0.5.

---

## 4. Explainability & Interpretation

### 4.1 Explainability Method

To interpret the trained model, **SHAP** (SHapley Additive exPlanations) was applied using the `TreeExplainer` method from the `shap` library (`src/explain.py`). SHAP provides additive feature contribution values for each individual prediction, enabling insight into how each feature pushes the model's output above or below the base rate.

### 4.2 What the Model Learned

The SHAP analysis revealed that recent precipitation variables — particularly today's precipitation sum and the seven-day rolling precipitation — were the most influential features in driving predictions. The Antecedent Precipitation Index and the three-day rolling precipitation also contributed significantly. The `heavy_rain_day` indicator was informative for identifying days with a current extreme event. Location-specific differences were observed, indicating the model captures regional climatic exposure.

Higher values of recent and accumulated precipitation increased the predicted probability of extreme rainfall on the following day. The wind speed feature provided secondary signal, consistent with the role of atmospheric disturbances in extreme rainfall events.

### 4.3 Most Influential Features

Based on the SHAP summary plot (`outputs/figures/shap_summary.png`) and the mean absolute SHAP importance plot (`outputs/figures/shap_importance.png`):

1. `precipitation_sum` — Today's precipitation is the strongest predictor
2. `precipitation_rolling_7d` — Seven-day accumulated rainfall (antecedent wetness)
3. `precipitation_rolling_3d` — Three-day accumulated rainfall
4. `antecedent_precip_index` — Exponentially weighted antecedent moisture index
5. `heavy_rain_day` — Binary flag for today's extreme rainfall
6. `location_id` — Regional climate and exposure differences
7. `wind_speed_10m_max` — Wind intensity as secondary signal
8. `temperature_mean` / `temperature_2m_max` / `temperature_2m_min` — Temperature context

Higher precipitation values (daily and rolling) increase predicted extreme rain probability. Longer recent dry spells (low rolling precipitation, low API) decrease predicted risk.

### 4.4 Alignment with Domain Knowledge

The model's behaviour aligns with established hydrological principles. Flood risk increases when soil is already saturated due to prior rainfall, and accumulated precipitation contributes to surface runoff intensity. Therefore, the prominence of rolling rainfall features and the Antecedent Precipitation Index in the SHAP analysis is consistent with meteorological understanding. The inclusion of wind speed also reflects the atmospheric drivers of convective and cyclonic rainfall events, which are relevant for the eastern coastal location of Batticaloa.

---

## 5. Critical Discussion

### 5.1 Limitations

This model predicts weather-derived extreme rainfall risk rather than actual flood occurrences or crop damage. The fixed 50 mm threshold may not capture all meaningful risk levels across different agricultural contexts, and different thresholds could produce different results. The study is limited to three locations (Colombo, Kandy, Batticaloa) and a five-year period (2020–2024), which may restrict generalisability to other regions or longer timescales.

The severe class imbalance (positive class prevalence of ~0.3–1.2%) means that precision, recall, and F1-score at the default 0.5 threshold are all zero. Operational deployment would require careful threshold calibration and potentially additional oversampling or cost-sensitive training strategies.

### 5.2 Data Quality Issues

The dataset is derived from reanalysis-based weather estimates from the Open-Meteo API rather than direct ground station measurements. Such data may involve spatial interpolation and potential estimation errors, particularly for localised extreme events. Missing values were removed rather than imputed, which slightly reduces dataset size but simplifies preprocessing and avoids introducing synthetic values into a physically constrained domain.

### 5.3 Bias and Fairness

No personal or demographic data was used, eliminating concerns related to individual-level bias. However, geographic representation is limited to three locations, which may introduce regional bias if the model were applied nationally without further data collection across Sri Lanka's diverse climatic zones (e.g., the dry zone, the wet zone, and the intermediate zone).

### 5.4 Real-World Impact and Ethics

The model offers potential positive impact by supporting early agricultural planning and disaster preparedness through a transparent and explainable approach. The SHAP-based explainability layer makes the model's reasoning interpretable to domain experts. However, there are risks associated with over-reliance on this system without human verification. The model predicts weather-derived risk, not confirmed flood events, and operational deployment requires thorough validation, threshold calibration, and integration with expert hydrological knowledge to ensure reliability and avoid harm from false alarms or missed events.

---

## Conclusion

This project demonstrated the application of XGBoost for predicting extreme rainfall events and weather-derived flood risk in Sri Lanka. The model achieved high overall accuracy (98.18%) and good discriminative ability (ROC AUC ≈ 0.82), indicating meaningful differentiation between extreme and non-extreme rainfall days across probability thresholds. SHAP-based explainability confirmed that the model's decision-making aligns with meteorological domain knowledge, with precipitation accumulation features being the most influential predictors.

While the model serves as a useful prototype for agricultural flood-risk early warning, its operational use requires threshold calibration to improve recall for rare extreme events. Further improvements could include expanding geographic coverage to additional locations across Sri Lanka's climatic zones, incorporating additional meteorological variables (e.g., humidity, atmospheric pressure), and applying calibrated threshold selection or cost-sensitive learning to better handle the severe class imbalance.
