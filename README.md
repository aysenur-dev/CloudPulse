# CloudPulse

## Regime-Aware Multi-Horizon CPU Workload Forecasting in Dynamic Cloud Environments

CloudPulse is an academic CPU workload forecasting and capacity
decision-support project developed using historical OpenStack
cloud resource utilization data.

## Project Team

- Ayşenur Kara
- Gül Orhan

Karabük University
Vocational School of Information Technologies
Cloud Computing Operations Program — Second Year

Instructor: Mesut Özdağ

## Web Application

https://cloudpulse-aysenur.streamlit.app/

The CloudPulse web application provides interactive CPU workload
analysis, multi-horizon forecasting, model comparisons, capacity
warnings, and CSV export.

## Research Objectives

- Forecast CPU utilization in dynamic cloud environments.
- Compare statistical, machine learning and deep learning models.
- Evaluate normal, rapid increase and rapid decrease regimes.
- Investigate regime-aware forecast combination.
- Evaluate forecasting performance at multiple horizons.
- Develop a web-based CPU capacity decision-support application.

## Dataset

The final scientific experiments use historical OpenStack data
from 35 selected virtual machines.

- Raw CPU records: 14,739,325
- Raw server population: 1,193
- Selected servers: 35
- Regular time slots: 3,610,950
- Observed CPU measurement slots: 3,498,637
- Observed data coverage: 96.89%
- Sampling interval: 5 minutes
- Observation period: May 2024 – May 2025

### Google Drive Dataset

https://drive.google.com/drive/folders/1eKcmaCEH9Q-Jht8TCnzjgCyiZLP0VwLf?usp=sharing

### Original Dataset

Dataset on Resource Allocation and Usage for a Private Cloud

DOI: https://doi.org/10.17632/trvb5k4x5m.2

Dataset attribution and license information are documented in
DATA_ATTRIBUTION.md.

## Exploratory Data Analysis

The project includes advanced time-series analyses:

- Autocorrelation Function (ACF)
- Partial Autocorrelation Function (PACF)
- Augmented Dickey-Fuller Test (ADF)
- STL Decomposition
- Change Point Detection
- Missing Data Analysis
- Workload Regime Analysis

## Forecasting Models

### Base Models

1. Naive Forecast
2. ARIMA
3. LightGBM
4. LSTM
5. PatchTST

### Ensemble Models

6. Simple Average Ensemble
7. Weighted Ensemble
8. Horizon-Aware Ensemble
9. Regime-Aware Ensemble

## Forecasting Horizons

- 5 minutes
- 15 minutes
- 30 minutes
- 60 minutes

## Proposed Method

The Regime-Aware Ensemble combines predictions from five base
forecasting models using weights associated with the forecast
horizon and historically observed CPU workload regime.

The workload regimes are:

- Normal
- Rapid Increase
- Rapid Decrease

The ensemble uses historical information available at forecast
time. The estimated weights are fixed before independent testing.

## Experimental Design

- Chronological Train / Validation / Test partition
- 60% Training
- 20% Validation
- 20% Independent Testing
- Rolling-origin validation
- Causal missing-value handling
- Independent test evaluation
- Ablation Study
- Statistical significance analysis

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Scaled Error (MASE)
- Inference Time
- Regime-Specific Performance

## Independent Test Results

### MAE Comparison

Lower values indicate better performance.

| Model | 5 min | 15 min | 30 min | 60 min |
|---|---:|---:|---:|---:|
| Naive Forecast | 0.916464 | 0.971085 | 0.990012 | 1.043693 |
| ARIMA | 0.981584 | 1.263274 | 1.585883 | 2.050187 |
| LightGBM | 0.739589 | 0.770386 | 0.803933 | 0.843276 |
| LSTM | 0.924555 | 0.976493 | 0.998945 | 1.055637 |
| PatchTST | 0.929297 | 1.003768 | 1.027519 | 1.076410 |
| Simple Average Ensemble | 0.831337 | 0.896208 | 0.952182 | 1.051110 |
| Weighted Ensemble | 0.819962 | 0.877670 | 0.924434 | 1.008318 |
| Horizon-Aware Ensemble | 0.821102 | 0.879653 | 0.923079 | 0.990569 |
| Regime-Aware Ensemble | 0.803353 | 0.854885 | 0.892857 | 0.954627 |

## Scientific Findings

- Best overall forecasting model: LightGBM.
- Best ensemble method: Regime-Aware Ensemble.
- Regime-Aware Ensemble achieved lower aggregate errors than
  the other three ensemble methods in 36 of 36 descriptive
  metric comparisons.
- Regime awareness provided an average relative MAE improvement
  of 2.97% compared with Horizon-Aware Ensemble.
- Primary statistical comparisons showed 8 significant
  improvements and 4 significant losses.
- The proposed method did not outperform LightGBM in aggregate
  independent test performance.

## Web Application Features

- 35 selectable OpenStack servers
- Historical CPU visualization
- Train, Validation and Test data modes
- Nine forecasting models
- Four forecasting horizons
- Interactive charts
- CPU capacity warnings
- Prediction quality control
- Independent test performance summaries
- CSV prediction export

## Installation

Python 3.13 was used for web application deployment testing.

Clone the repository using an authorized GitHub account:

```bash
git clone https://github.com/aysenur-dev/CloudPulse.git
cd CloudPulse
```

Install the application dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Repository Structure

- app.py: Streamlit application entry point
- requirements.txt: Python dependencies
- packages.txt: System dependencies
- .streamlit/: Streamlit configuration
- bundle_sources/: Application source artifacts
- tests/: Automated test suite
- ARCHITECTURE.md: Application architecture
- DATA_ATTRIBUTION.md: Dataset attribution and licensing

## Testing and Integrity

The web deployment preparation environment previously
completed 77 automated tests successfully.

SHA256 integrity checks are used to verify archived models,
data files and historical evaluation artifacts.

The academic manuscripts were prepared in English and Turkish
and include 22 references, 11 numbered tables and 4 figures.

## Limitations

- Evaluation is based on one OpenStack cloud dataset.
- The experimental population consists of 35 selected servers.
- Initial dataset acquisition required manual downloading.
- Ensemble weights are not continuously updated online.
- The web application uses historical data rather than live
  cloud telemetry.
- Full-text access was limited for some literature sources.
- Complete independent reproduction of the research notebook
  requires a separate environment and verification.

## Future Work

- Evaluation on additional cloud platforms
- Online adaptive ensemble weighting
- Alternative workload regime definitions
- Automated dataset acquisition
- Live CPU telemetry integration
- Forecast uncertainty estimation

## Academic Purpose

CloudPulse was developed as an academic course project.

The results demonstrate the empirical contribution of
regime-aware forecast combination within the evaluated
experimental setting without claiming universal superiority
or absolute methodological novelty.
