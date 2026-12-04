# Motorbike Accident Severity - Streamlit app

Four-page app (data exploration, preprocessing, model training / inference, evaluation) for ML coursework CW1.
The code shown on each page is the real notebook code in the `code/` folder. `build_outputs.py` runs it once
and saves the outputs (text, tables, figures) in `outputs/`; the app only displays them, so it opens instantly.

## Run locally
```bash
pip install -r requirements.txt
python build_outputs.py      # optional: regenerates outputs/ (takes about 2 minutes)
streamlit run app.py
```

## Files
- `app.py` - the Streamlit app (4 pages, menu on the left)
- `code/` - notebook code, one file per page
- `build_outputs.py` - runs the code and saves the outputs
- `outputs/` - saved outputs shown by the app
- `MotorBike_Accident_Severity_Analysis.csv` - dataset (Mendeley Data, https://data.mendeley.com/datasets/rm8t8kmhpj/3)
- `requirements.txt` - dependencies
