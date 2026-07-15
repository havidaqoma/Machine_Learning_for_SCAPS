# SCAPS-ML-SHAP

A simple, one-file Python tool that trains a machine learning model on your
SCAPS solar cell simulation results, checks how good the model is, and shows
you which input parameters affect your output the most (and how).

No coding experience needed — you only edit a few settings at the top of the
file.

---

## What you get

Run the script on your SCAPS data (as a CSV file) and it will create:

| File | What it shows |
|---|---|
| `1_parity_plot.png` | Predicted vs. actual values, so you can see how accurate the model is |
| `2_residual_plot.png` | The distribution of prediction errors (should look like a bell curve) |
| `3_shap_summary_global.png` | Which input parameters matter most, and whether they push your target up or down |
| `3_shap_summary_<device>.png` | The same SHAP plot, but split by device type (only made if you set `DEVICE_COL`) |

All plots are saved automatically inside an `output/` folder.

---

## Installation

You need Python 3.9 or newer. Then install the required packages:

```bash
pip install -r requirements.txt
```

---

## Quick start

1. Put your SCAPS CSV file in the same folder as `scaps_ml_shap.py`
   (or a sample file is included: `scaps_data.csv`).

2. Run the script once with no settings filled in:

   ```bash
   python scaps_ml_shap.py
   ```

   It will print out the exact column names found in your file, plus a
   preview of your data. This step just helps you know what to type in the
   next step — nothing is trained yet.

3. Open `scaps_ml_shap.py` in any text editor, find the **USER SETTINGS**
   section near the top, and fill in:

   ```python
   CSV_PATH = "sample_scaps_data.csv"
   TARGET_COL = "PCE (%)"
   FEATURE_COLS = []          # leave empty to use every other column
   CATEGORICAL_COLS = None    # leave as None to auto-detect text columns
   DEVICE_COL = "Device_Type" # optional, remove or set to None to skip
   ```

4. Run it again:

   ```bash
   python scaps_ml_shap.py
   ```

5. Open the `output/` folder to see your plots.

---

## Trying it with the included sample data

`scaps_data.csv` is our real SCAPS simulation data for you to try.

---

## Settings reference

| Setting | What it does |
|---|---|
| `CSV_PATH` | Path to your CSV file |
| `TARGET_COL` | The column you want to predict (e.g. PCE, Voc, Jsc, FF) |
| `FEATURE_COLS` | List of input columns to train on. Leave `[]` to use all columns except the target |
| `CATEGORICAL_COLS` | List of columns that hold text/categories (e.g. device structure name). Leave `None` to auto-detect |
| `DEVICE_COL` | Optional column name to create a separate SHAP plot per device type |
| `TEST_SIZE` | Fraction of data held out to test the model (default 0.2 = 20%) |
| `USE_GPU` | Tries GPU training first, automatically falls back to CPU if unavailable |
| `OUTPUT_DIR` | Folder where plots are saved |

---

## Notes

- The script auto-detects your CSV delimiter (comma, semicolon, or tab) and
  cleans up extra spaces in column names, so it should work with most
  export formats out of the box.
- If a feature or target column name doesn't match what's in your file, the
  script will tell you and print the correct list of column names again.
- This tool does not do any physics-specific preprocessing (e.g. unit
  conversions or log-transforms) — it trains directly on whatever numeric
  and categorical columns you give it. Do any such preprocessing in your
  CSV beforehand if needed.

---

## License

MIT — free to use, modify, and share.
