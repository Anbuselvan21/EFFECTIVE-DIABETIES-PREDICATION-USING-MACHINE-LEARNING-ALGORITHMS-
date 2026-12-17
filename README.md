
# Diabetes Prediction Streamlit App (Sample)

This is a minimal Streamlit app for diabetes prediction (frontend + sample model).
Files included:
- app.py : Streamlit app
- models/diabetes_model.pkl : Trained Logistic Regression model (synthetic data)
- sample_input.csv : Sample CSV (no Outcome column)
- requirements.txt : Python dependencies
- start.bat : Convenience script for Windows

How to run (Windows):
1. Extract this folder to a location (e.g., D:\diabetes_app).
2. Open PowerShell, `cd` to the folder.
3. Run `start.bat` (double-click works too) — it will create a venv and install packages then launch the app.

Or run manually:
```powershell
python -m venv venv
.env\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```
