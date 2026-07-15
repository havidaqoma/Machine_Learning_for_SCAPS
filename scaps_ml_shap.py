"""
================================================================================
 SCAPS-ML-SHAP: A Simple Tool to Predict Solar Cell Performance with Machine
 Learning, and See Which Inputs Matter Most (SHAP Analysis)
================================================================================

WHAT THIS SCRIPT DOES
----------------------
1. Reads your SCAPS simulation results from a CSV file.
2. Trains a CatBoost model to predict a target value (e.g. PCE, Voc, Jsc, FF)
   from your input parameters (e.g. thickness, mobility, doping, etc).
3. Makes two check plots so you can see how good the model is:
   - Parity Plot   : predicted vs actual values
   - Residual Plot : the error distribution (should look like a bell curve)
4. Makes SHAP plots to show which input parameters affect your target the
   most, and in which direction (increase or decrease).
5. Saves everything as PNG images in an "output" folder.

HOW TO USE THIS SCRIPT (step by step)
--------------------------------------
STEP 1 - Install the needed packages (only once). Open a terminal and run:

    pip install pandas numpy scikit-learn catboost shap matplotlib scipy

STEP 2 - Put your CSV file in the same folder as this script (or write the
full path to it).

STEP 3 - Open this file in any text editor and scroll down to the section
called "USER SETTINGS" below. Change the values there to match your data.

STEP 4 - The FIRST time you run this script, leave TARGET_COL = None.
The script will just print out the column names it found in your CSV, so you
can copy-paste the exact names into the settings. Run it like this:

    python scaps_ml_shap.py

STEP 5 - Fill in TARGET_COL and FEATURE_COLS (and DEVICE_COL if you have
one) using the names printed in Step 4. Run the script again. This time it
will train the model and create all the plots inside the "output" folder.

That's it. No need to touch any code below the settings section.
================================================================================
"""

import os
import csv
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ==============================================================================
# USER SETTINGS  -- CHANGE THESE VALUES FOR YOUR OWN DATA
# ==============================================================================

# Path to your CSV file (just the file name if it's in the same folder)
CSV_PATH = "scaps_data.csv"

# The column you want to predict, e.g. "PCE (%)", "Voc (V)", "Jsc (mA/cm2)"
# Leave this as None the first time you run the script - it will just show you the list of column names found in your file so you can pick one.
TARGET_COL = "PCE (Target)"

# The input columns (features) the model should learn from.
# Example: ["Absorber_Thickness_nm", "Defect_Density", "Doping_Concentration"]
# Leave this as an empty list [] to automatically use every column in the file except the target column.
FEATURE_COLS = ["NC_Position", "NC_Thickness_nm", "Electron_Mobility", "Hole_Mobility", "Temp_K"]

# Columns that hold text/category values instead of numbers, e.g. a device structure name like "Device_Type" or "HTL_Material".
# You can put a single name as text ("NC_Position") or a list of names (["NC_Position", "HTL_Material"]) if you have more than one.
# Leave this as None to let the script auto-detect them (any text column).
CATEGORICAL_COLS = ["NC_Position"]

# OPTIONAL: if you simulated more than one device structure and want a separate SHAP plot for each one, put that column name here.
# Example: "Device_Type". Leave as None to skip this and only make one combined SHAP plot for all data.
DEVICE_COL = "Device_Type"

# Fraction of data held out for testing the model (0.2 = 20%)
TEST_SIZE = 0.2

# Try to train on GPU first (much faster). If it fails, falls back to CPU.
USE_GPU = True

# Folder where all plots will be saved
OUTPUT_DIR = "output"

# ==============================================================================
# NOTHING BELOW THIS LINE NEEDS TO BE CHANGED
# ==============================================================================


def load_csv_auto(path):
    """Read a CSV file and auto-detect the delimiter (comma, semicolon, tab).
    Also cleans up column names (removes extra spaces)."""
    if not os.path.exists(path):
        sys.exit(f"ERROR: Could not find the file '{path}'. Check CSV_PATH.")

    with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
        sample = f.read(4096)
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        sep = ","  # fall back to comma if detection fails

    df = pd.read_csv(path, sep=sep, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def show_columns_and_exit(df):
    print("\n" + "=" * 70)
    print("Here are the column names found in your CSV file:")
    print("=" * 70)
    for c in df.columns:
        print(f"  - {c}")
    print("\nA preview of your data:")
    print(df.head())
    print("\nNext step: open this script, go to 'USER SETTINGS', and set")
    print("TARGET_COL (and FEATURE_COLS if you want to pick specific ones)")
    print("using the exact names printed above. Then run the script again.")
    sys.exit(0)


def prepare_data(df):
    if TARGET_COL not in df.columns:
        print(f"\nCould not find target column '{TARGET_COL}' in your file.")
        show_columns_and_exit(df)

    feature_cols = FEATURE_COLS if FEATURE_COLS else [c for c in df.columns if c != TARGET_COL]

    # If a DEVICE_COL is set but the user forgot to include it in
    # FEATURE_COLS, add it automatically so per-device SHAP plots work.
    if DEVICE_COL is not None and DEVICE_COL in df.columns and DEVICE_COL not in feature_cols:
        print(f"Note: adding '{DEVICE_COL}' to FEATURE_COLS automatically so per-device SHAP plots can be made.")
        feature_cols = feature_cols + [DEVICE_COL]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"\nThese feature columns were not found: {missing}")
        show_columns_and_exit(df)

    df = df[feature_cols + [TARGET_COL]].dropna()

    X = df[feature_cols].copy()
    y = df[TARGET_COL]

    if CATEGORICAL_COLS is None:
        cat_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(X[c])]
    else:
        cols_to_check = [CATEGORICAL_COLS] if isinstance(CATEGORICAL_COLS, str) else list(CATEGORICAL_COLS)
        cat_cols = []
        for c in cols_to_check:
            if c in feature_cols:
                cat_cols.append(c)
            else:
                print(f"Note: categorical column '{c}' is not in feature_cols, so it will be ignored.")

    # If DEVICE_COL holds text and wasn't already marked as categorical
    # (e.g. it was auto-added to features above), mark it as one now so
    # CatBoost doesn't try to treat it as a number.
    if (
        DEVICE_COL is not None
        and DEVICE_COL in feature_cols
        and DEVICE_COL not in cat_cols
        and not pd.api.types.is_numeric_dtype(X[DEVICE_COL])
    ):
        cat_cols = cat_cols + [DEVICE_COL]

    # CatBoost needs plain python strings for category columns, not pandas'
    # newer "str" extension dtype, so we cast them here to be safe.
    for c in cat_cols:
        X[c] = X[c].astype("object").astype(str)

    return X, y, cat_cols


def train_model(X_train, y_train, X_test, y_test, cat_cols):
    from catboost import CatBoostRegressor

    common_args = dict(
        iterations=1500,
        learning_rate=0.05,
        depth=8,
        cat_features=cat_cols,
        loss_function="RMSE",
        verbose=200,
    )

    if USE_GPU:
        try:
            print("Trying to train on GPU...")
            model = CatBoostRegressor(task_type="GPU", devices="0", **common_args)
            model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)
            return model
        except Exception as e:
            print(f"GPU training failed ({e}). Falling back to CPU...")

    print("Training on CPU...")
    model = CatBoostRegressor(**common_args)
    model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)
    return model


def make_parity_plot(y_test, y_pred, r2, rmse, out_dir):
    plt.figure(figsize=(7, 6), dpi=300)
    plt.scatter(y_test, y_pred, color="#008080", alpha=0.4, edgecolors="none", label="Test Data Points")

    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    plt.plot([lo, hi], [lo, hi], color="#D32F2F", linestyle="--", linewidth=2, label="Perfect Fit (y = x)")

    stats_text = f"$R^2$ = {r2:.4f}\nRMSE = {rmse:.4f}"
    plt.gca().text(0.05, 0.82, stats_text, transform=plt.gca().transAxes, fontsize=11,
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8, edgecolor="gray"))

    plt.xlabel(f"Actual {TARGET_COL}", fontsize=12, fontweight="bold")
    plt.ylabel(f"Predicted {TARGET_COL}", fontsize=12, fontweight="bold")
    plt.title("Parity Plot: Actual vs Predicted", fontsize=13, fontweight="bold", pad=15)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()

    path = os.path.join(out_dir, "1_parity_plot.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def make_residual_plot(y_test, y_pred, out_dir):
    from scipy.stats import norm

    residuals = y_test - y_pred

    plt.figure(figsize=(7, 6), dpi=300)
    plt.hist(residuals, bins=100, color="#1E88E5", edgecolor="black", alpha=0.7, density=True, label="Residuals")

    mu, std = norm.fit(residuals)
    xmin, xmax = residuals.min(), residuals.max()
    x_axis = np.linspace(xmin, xmax, 200)
    p = norm.pdf(x_axis, mu, std)
    plt.plot(x_axis, p, color="#D32F2F", linewidth=2.5,
              label=f"Gaussian Fit\n($\\mu$={mu:.3f}, $\\sigma$={std:.3f})")

    plt.xlabel(f"Prediction Error (Actual - Predicted {TARGET_COL})", fontsize=12, fontweight="bold")
    plt.ylabel("Density", fontsize=12, fontweight="bold")
    plt.title("Residual Error Distribution", fontsize=13, fontweight="bold", pad=15)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", fontsize=10)
    plt.tight_layout()

    path = os.path.join(out_dir, "2_residual_plot.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def make_shap_plots(model, X, cat_cols, out_dir):
    import shap

    print("\nCalculating SHAP values (this explains what drives the model)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    # --- Global plot: all data together ---
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, show=False)
    plt.title("Global SHAP Feature Importance (All Data)", fontsize=14, pad=20)
    plt.tight_layout()
    path = os.path.join(out_dir, "3_shap_summary_global.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

    # --- Optional: one plot per device type ---
    if DEVICE_COL is None:
        return
    if DEVICE_COL not in X.columns:
        print(f"DEVICE_COL '{DEVICE_COL}' not found in feature columns, skipping per-device plots.")
        return

    device_types = X[DEVICE_COL].unique()
    col_idx = X.columns.get_loc(DEVICE_COL)
    keep_cols = [i for i in range(X.shape[1]) if i != col_idx]

    for device in device_types:
        idx = (X[DEVICE_COL] == device).values
        X_device = X.iloc[idx].drop(columns=[DEVICE_COL])
        shap_device = shap_values[idx][:, keep_cols]

        plt.figure(figsize=(9, 5))
        shap.summary_plot(shap_device, X_device, show=False, max_display=10)
        plt.title(f"SHAP Feature Importance: {device}", fontsize=14, pad=20)
        plt.tight_layout()

        safe_name = str(device).replace(" ", "_").replace("/", "-")
        path = os.path.join(out_dir, f"3_shap_summary_{safe_name}.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {path}")


def main():
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_squared_error

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Reading data from: {CSV_PATH}")
    df = load_csv_auto(CSV_PATH)

    if TARGET_COL is None:
        show_columns_and_exit(df)

    X, y, cat_cols = prepare_data(df)
    print(f"\nTarget column   : {TARGET_COL}")
    print(f"Feature columns : {list(X.columns)}")
    print(f"Categorical     : {cat_cols}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=42)

    model = train_model(X_train, y_train, X_test, y_test, cat_cols)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\n--- Model Performance ---")
    print(f"R-squared: {r2:.4f} (closer to 1.0 is better)")
    print(f"RMSE     : {rmse:.4f}")

    make_parity_plot(y_test, y_pred, r2, rmse, OUTPUT_DIR)
    make_residual_plot(y_test, y_pred, OUTPUT_DIR)
    make_shap_plots(model, X, cat_cols, OUTPUT_DIR)

    print(f"\nAll done! Check the '{OUTPUT_DIR}' folder for your plots.")


if __name__ == "__main__":
    main()