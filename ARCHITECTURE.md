# CloudPulse Application Architecture

CloudPulse uses frozen forecasting models and verified
historical CPU workload data.

## Runtime mode

Historical replay. This application is not connected
to a live cloud monitoring service.

## Components

- src/settings.py: configuration and source paths.
- src/integrity.py: SHA256 verification.
- src/data_loader.py: historical workload data.
- src/features.py: original causal model features.
- src/models.py: frozen model loading.
- src/regime.py: observed workload regime detection.
- src/forecast.py: multi-horizon prediction engine.
- app.py: Streamlit user interface.

The data, features, model and forecast components will
be implemented in the subsequent development steps.

## External data

Set CLOUDPULSE_DATA_ROOT to the CloudPulse_Final folder
when moving the application outside Google Colab.

Model and data files are kept separately from the code.

The tested PyTorch environment uses a CPU build.
A compatible CPU wheel must be installed for the target
operating system before deployment.

## Scientific safeguards

- No model retraining.
- No ensemble weight updates.
- No test-driven model selection.
- No prediction clipping.
- No future observations used as forecasting inputs.
