# GAIL Compressor Station: Reliability-Centered Maintenance (RCM) & Spare Parts Optimization

End-to-end Predictive Maintenance & Spare Parts Inventory Optimization application built for **Natural Gas Compressor Stations** (HVJ Pipeline operations).

## Quickstart
```bash
pip install -r requirements.txt
python verify_pipeline.py
streamlit run app.py
```

## Project Architecture
- `app.py`: Interactive 3-tab Streamlit dashboard (Weibull survival plots, Random Forest RUL trajectories & sensor importance, ABC-VED 3×3 matrix & CSV procurement export).
- `src/data_loader.py`: Loads **NASA C-MAPSS (`FD001`)** run-to-failure rotary datasets mapped to centrifugal gas compressor telemetry (with built-in physics-calibrated fallback) and a domain-calibrated Compressor Spare Parts BOM.
- `src/weibull_engine.py`: 2-Parameter Maximum Likelihood Estimation (MLE) Weibull survival analysis supporting right-censored active units (`lifelines` + automatic SciPy L-BFGS-B fallback), computing $\beta$, $\eta$, $B_{10}$/$B_{50}$ life, and RCM policy regimes.
- `src/rul_predictor.py`: Rolling-window sensor feature engineering + leak-free `GroupShuffleSplit` Random Forest Regressor for Remaining Useful Life (RUL) prediction.
- `src/rcm_inventory.py`: 3×3 ABC-VED criticality matrix (anchored to FMEA RPN scores) coupled with dynamic RUL-driven Reorder Point (ROP) procurement triggers.
- `verify_pipeline.py`: Automated CLI sanity check for all analytics modules.

## Swapping in Real NASA C-MAPSS FD001 Data
1. Download `CMAPSSData.zip` from the NASA Prognostics Data Repository or Kaggle (*NASA Turbofan Jet Engine Data Set*).
2. Extract `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` into the `data/` folder.
3. Refresh the Streamlit app — it automatically detects the files and switches to **`NASA C-MAPSS FD001 (Real Dataset)`**.
