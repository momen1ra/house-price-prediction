# -*- coding: utf-8 -*-
import json
import os
import shutil

PROJ = r"C:\Users\Momen\Documents\Default Project\house_price_project"
NB = r"C:\Users\Momen\Desktop\House_Price_Project.ipynb"
DATA = os.path.join(
    PROJ, "king-county-house-sales-analysis", "data", "housing.csv"
)

import pandas as pd
import joblib

artifacts = joblib.load(os.path.join(PROJ, "house_price_models.pkl"))
feature_columns = artifacts["feature_columns"]

df = pd.read_csv(DATA)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["sale_year"] = df["date"].dt.year
df["sale_month"] = df["date"].dt.month
df.drop(columns=["id", "date"], inplace=True)
df["house_age"] = df["sale_year"] - df["yr_built"]
df["is_renovated"] = (df["yr_renovated"] > 0).astype(int)
df["total_area"] = df["sqft_living"] + df["sqft_basement"]
df["price_per_sqft"] = df["price"] / df["sqft_living"].replace(0, pd.NA)

excluded = ["price", "price_per_sqft", "sqft_living15", "sqft_lot15"]
X = df.drop(columns=excluded)
X["zipcode"] = X["zipcode"].astype(str)

sample = X[feature_columns].head(20)
sample.to_csv(os.path.join(PROJ, "sample_input.csv"), index=False)

dirty = X[feature_columns].head(10).copy()
dirty = dirty[list(reversed(feature_columns))]
dirty["sqft_living"] = dirty["sqft_living"].astype(object)
dirty["bedrooms"] = dirty["bedrooms"].astype(object)
dirty.iloc[0, dirty.columns.get_loc("sqft_living")] = None
dirty.iloc[1, dirty.columns.get_loc("bedrooms")] = "abc"
dirty.iloc[2, dirty.columns.get_loc("zipcode")] = "99999"
dirty.iloc[3, dirty.columns.get_loc("grade")] = 9999
dirty.iloc[4, dirty.columns.get_loc("sqft_living")] = 999999
dirty.to_csv(os.path.join(PROJ, "sample_input_issues.csv"), index=False)

missing_col = X[feature_columns].head(10).drop(columns=["waterfront"])
missing_col.to_csv(
    os.path.join(PROJ, "sample_input_missing_column.csv"), index=False
)

print("sample CSVs written")

keep_tools = {"build_final.py", "verify_final.py"}
tools_dir = os.path.join(PROJ, "tools")
os.makedirs(tools_dir, exist_ok=True)

dev_scripts = [
    "add_bonus.py",
    "check_names.py",
    "check_names2.py",
    "check_names3.py",
    "check_names4.py",
    "check_names5.py",
    "complete_project.py",
    "fix_cell65.py",
    "fix_robustness.py",
    "gap_analysis.py",
    "harden.py",
    "patch_file.py",
    "patch_notebook.py",
    "scan_plots.py",
    "strip_comments.py",
    "summarize.py",
]

for name in dev_scripts:
    path = os.path.join(PROJ, name)
    if os.path.exists(path):
        os.remove(path)

for name in keep_tools:
    path = os.path.join(PROJ, name)
    if os.path.exists(path):
        shutil.move(path, os.path.join(tools_dir, name))

for name in ("streamlit.log", "st_err.log", "st_out.log"):
    path = os.path.join(PROJ, name)
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        print("kept (locked):", name)

print("project folder cleaned")

copies = [
    r"C:\Users\Momen\Desktop\House_Price_Project.ipynb",
    r"C:\Users\Momen\Desktop\House_Price_Project 3.ipynb",
    r"C:\Users\Momen\Desktop\House_Price_Project 2.ipynb",
    r"C:\Users\Momen\Downloads\House_Price_Project_fixed.ipynb",
    r"C:\Users\Momen\Downloads\Untitled44 (1).ipynb",
    os.path.join(PROJ, "House_Price_Project.ipynb"),
]

with open(NB, "rb") as f:
    payload = f.read()

for target in copies:
    if os.path.abspath(target) == os.path.abspath(NB):
        continue
    with open(target, "wb") as f:
        f.write(payload)
    print("synced ->", target)

print("done")
