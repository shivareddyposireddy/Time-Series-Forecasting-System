# Forecasting Case Study (Notebook + API)

## Project structure
- `notebooks/forecasting_case_study_solution.ipynb`: end-to-end notebook
  - Loads Excel/CSV
  - Converts to **weekly** per-state series + fills missing weeks
  - Feature engineering: lag (t-1/t-7/t-30), rolling mean/std, calendar features, holiday flag
  - Trains & compares: **SARIMA**, **Prophet**, **XGBoost**, **LSTM**
  - Selects the best model **per state** using time-based validation (no leakage)
  - Saves artifacts to `./artifacts/<state>/`
- `app.py`: FastAPI service that loads artifacts and serves predictions
- `requirements.txt`
- `run_api.ps1` / `run_api.bat`: scripts to create a venv, install deps, and start the API
- `run_train.ps1`: script to train models and generate `artifacts/`

## Expected dataset schema
Minimum required columns:
- a **date** column (daily or weekly)
- a **state** column
- a numeric **sales/target** column

The notebook auto-detects these columns by name. If detection is wrong, override `date_col/state_col/target_col` in the notebook.

## How to run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Open the notebook and set:
   - `DATA_PATH` to your Excel/CSV file path

3. Run all cells (this trains models and writes artifacts into `./artifacts/`).

4. Start the API:
   ```bash
   uvicorn app:app --reload
   ```

   Or (Windows scripts):
   - PowerShell: `powershell -ExecutionPolicy Bypass -File .\\run_api.ps1`
   - CMD: `run_api.bat`

These scripts create the environment in a short path (`C:\\venv_forecasting_cs`) to avoid Windows long-path issues (Prophet).

5. Use the interactive docs:
   - http://127.0.0.1:8000/docs

Example request:
```
GET /predict?state=California&horizon_weeks=8
```

## If http://127.0.0.1:8000/docs shows an error
Most common causes:
1. **The server is not running** (you must see logs like: `Uvicorn running on http://127.0.0.1:8000`).
2. **Missing packages** → run `pip install -r requirements.txt` (or use `run_api.ps1` / `run_api.bat`).
3. **Wrong folder** → start uvicorn from *this* project folder (where `app.py` exists).

Note: `/docs` should work even before training. But `/predict` requires `./artifacts/<state>/meta.json` etc. created by running the notebook.

## Notes / knobs
- `HORIZON_WEEKS = 8` and `VAL_WEEKS = 8` are set to match the assignment.
- `MAX_STATES` can be set to a small integer while debugging.
- Prophet/tensorflow can be heavy; install may take time depending on your environment.

## Video
If you need to submit a short walkthrough video, record:
- running the notebook end-to-end
- showing `artifacts/` created per state
- starting `uvicorn app:app --reload`
- calling `/predict` in `/docs`
