# Leakage-Safe-Spatiotemporal-Graph-Neural-Network-for-AQI-Forecasting

This project develops and evaluates leakage-safe machine learning, temporal, and spatiotemporal graph neural network models for next-day air quality forecasting across Indian cities.

Given information available for a city on or before date \(t\), the task is to predict the AQI of the same city on date \(t+1\).

## Project Highlights

- Audited 29,531 city-day observations across 26 Indian cities.
- Constructed next-day AQI targets without using future information.
- Applied chronological training, validation, and test splits based on target dates.
- Estimated all imputation and scaling parameters exclusively from training data.
- Added missing-value indicators to preserve information about data availability.
- Evaluated persistence, Ridge regression, MLP, GRU, and spatiotemporal GNN models.
- Constructed a distance-weighted k-nearest-neighbor graph for 20 in-domain cities.
- Used masked loss to train the graph model only on available city-date targets.
- Separated in-domain evaluation from unseen-city generalization.

## Dataset

The project uses `city_day.csv` from the Kaggle dataset:

**Air Quality Data in India (2015–2020)**  
Kaggle handle: `rohanrao/air-quality-data-in-india`

Dataset summary:

| Property | Value |
|---|---:|
| Raw observations | 29,531 |
| Cities | 26 |
| Original columns | 16 |
| Date range | 2015-01-01 to 2020-07-01 |
| Missing AQI observations | 4,681 |
| AQI missing rate | 15.85% |

The raw dataset is not included in this repository. It can be obtained directly from Kaggle.

## Forecasting Task

For each city and date \(t\):

- Input: information available on or before date \(t\)
- Target date: \(t+1\)
- Target: AQI for the same city on date \(t+1\)

The following fields are constructed:

- `TargetDate`: the calendar date being predicted
- `AQI_next`: the observed AQI on `TargetDate`

Rows without an observed target are excluded from supervised learning. This leaves 24,849 labeled observations.

## Leakage-Safe Data Split

The data is divided chronologically according to `TargetDate`.

| Split | Target-date period | Observations | Cities |
|---|---|---:|---:|
| Training | 2015-01-02 to 2019-06-30 | 16,644 | 20 |
| Validation | 2019-07-01 to 2019-12-31 | 3,784 | 23 |
| Test | 2020-01-01 to 2020-07-01 | 4,421 | 26 |

The validation and test sets are further divided into:

- **In-domain cities:** cities observed during training
- **Unseen cities:** cities completely absent from training

The six unseen cities are:

- Aizawl
- Bhopal
- Chandigarh
- Ernakulam
- Kochi
- Shillong

Coimbatore is retained as an in-domain city but has only 17 labeled training observations. Sensitivity to minimum-history requirements is left for future analysis.

## Preprocessing

All preprocessing parameters are estimated using training data only.

Missing numeric values are filled using:

1. The corresponding city's training-period median
2. The global training-period median when a city-specific value is unavailable
3. The global training median for cities absent from training

A binary missing-value indicator is added for each numeric feature. Numeric features are then standardized using means and standard deviations estimated exclusively from the training split.

## Models

The project evaluates the following approaches:

1. Training global mean
2. Training city mean
3. Persistence baseline
4. Ridge regression
5. Multilayer perceptron
6. Seven-day GRU
7. Spatiotemporal graph neural network

### Persistence Baseline

The persistence model predicts that tomorrow's AQI will equal today's AQI. It is a particularly strong baseline for next-day forecasting because AQI is temporally autocorrelated.

### Temporal GRU

The GRU uses seven consecutive days of features from one city to predict its AQI on the following day.

### Spatiotemporal GNN

The spatiotemporal model combines:

1. Distance-weighted graph propagation across cities
2. A graph feature projection layer
3. A GRU for seven-day temporal modeling
4. A regression head for city-level AQI prediction
5. Masked loss for partially observed city-date targets

## Spatial Graph

A geographic k-nearest-neighbor graph is constructed for the 20 in-domain cities.

| Property | Value |
|---|---:|
| Nodes | 20 |
| Undirected edges | 39 |
| Connected components | 1 |
| Minimum node degree | 3 |
| Maximum node degree | 5 |
| Distance-kernel scale | 424.96 km |

Nearby cities receive larger edge weights, while distant connected cities receive smaller weights. Self-loops and symmetric normalization are applied before graph propagation.

## Results

Results from different evaluation scopes are reported separately.

### Complete In-Domain Test Set

These row-based models are evaluated on all 3,502 in-domain test observations.

| Model | Test samples | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Persistence | 3,502 | 21.9636 | 46.0259 |
| Ridge Regression (`alpha=1000`) | 3,502 | 23.3031 | 40.1599 |
| MLP (`64x32`) | 3,502 | 27.9761 | 49.3417 |

Persistence achieves the lowest MAE, while Ridge regression achieves the lowest RMSE among the row-based models.

### Common Sequence-Eligible Test Subset

The GRU requires seven consecutive input days. After applying this requirement, 3,259 test targets remain eligible.

For a fair comparison, persistence is recalculated on exactly the same cities, target dates, true AQI values, and metric definitions.

| Model | Test samples | Test MAE | Test RMSE |
|---|---:|---:|---:|
| GRU (7-day window) | 3,259 | 20.8166 | 37.4286 |
| Persistence | 3,259 | 21.3191 | 45.3317 |

On this common subset, the GRU improves over persistence by approximately:

- **2.4% in MAE**
- **17.4% in RMSE**

The full-test and sequence-subset metrics should not be compared directly because they are calculated on different observations.

### Spatiotemporal GNN

The initial STGNN reached its best validation result at epoch 42:

| Metric | Value |
|---|---:|
| Validation MAE | 33.0225 |
| Validation RMSE | 56.7861 |

This initial graph model did not outperform the temporal GRU. Its result is retained as an honest baseline for future architectural and graph-construction improvements.

Because the no-graph identity-adjacency ablation has not yet been completed, the current experiments do not establish that spatial message passing independently improves forecasting performance.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_aqi_data_audit.ipynb
│   ├── 02_preprocessing_and_baselines.ipynb
│   └── 03_spatiotemporal_gnn.ipynb
├── results/
│   ├── baseline_results.csv
│   ├── temporal_comparison_results.csv
│   └── model_results.csv
├── figures/
│   └── spatial_graph.png
└── graph/
    ├── graph_nodes.csv
    ├── graph_edges.csv
    └── normalized_adjacency.npy
