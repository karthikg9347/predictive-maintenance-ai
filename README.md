# deep-pdm

Deep Predictive Maintenance (deep-pdm)

**Author:** Gadasandula Karthik

Short project implementing an LSTM-based pipeline for Remaining Useful Life (RUL) prediction
using multivariate time-series (example: NASA C-MAPSS dataset).

## Files
- `predictive_maintenance_lstm.py` — example pipeline and model code
- `requirements.txt` — python dependencies
- `project_description.pdf` — short PDF overview for interviews

## How to run
1. Install dependencies:
```
pip install -r requirements.txt
```
2. Place C-MAPSS `train_FD001.txt` under `./data/` and run:
```
python predictive_maintenance_lstm.py
```

## Notes
This repository is a starting point — adapt sensors, features, and models to your robotics data.
