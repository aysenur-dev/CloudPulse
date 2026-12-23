# CloudPulse

Intelligent CPU Forecasting and Regime-Aware
Ensemble Analysis System for Cloud Computing.

## Overview

- 35 OpenStack servers
- 9 forecasting models
- 4 forecasting horizons
- 5, 15, 30 and 60 minutes
- Interactive Streamlit interface
- CPU capacity alerts
- CSV export

## Scientific models

Selected model: LightGBM

Research model: Regime-Aware Ensemble

Reference model: Naive Forecast

## Run

Python 3.13 is the tested Python series.

Install the dependencies and run:

    pip install -r requirements.txt

    streamlit run app.py

## Data

The application uses verified historical OpenStack
CPU measurements.

See DATA_ATTRIBUTION.md for the original dataset
citation and license.

The application is not a live server monitoring
service.

## Integrity

Frozen models and historical evaluation outputs
are verified using SHA256 checksums.

The 77 automated tests passed in the local
Colab deployment preparation environment.

Cloud hosting validation is pending.
