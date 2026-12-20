# -*- coding: utf-8 -*-
import json
import re

NB = r"C:\Users\Momen\Desktop\House_Price_Project.ipynb"

nb = json.load(open(NB, encoding="utf-8"))
cells = nb["cells"]

errors = []
comments = 0
not_exec = []
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    for o in c.get("outputs", []):
        if o.get("output_type") == "error":
            errors.append((i, o.get("ename"), o.get("evalue", "")[:120]))
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("#") and not s.startswith("%") and not s.startswith("!"):
            comments += 1
    if c.get("execution_count") is None:
        not_exec.append(i)

all_src = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
all_out = ""
for c in cells:
    if c["cell_type"] != "code":
        continue
    for o in c.get("outputs", []):
        if o.get("output_type") == "stream":
            all_out += "".join(o.get("text", []))
        elif o.get("output_type") in ("execute_result", "display_data"):
            all_out += "".join(o.get("data", {}).get("text/plain", []))

md_count = sum(1 for c in cells if c["cell_type"] == "markdown")

checks = [
    ("no errors", not errors),
    ("no comments", comments == 0),
    ("all executed", not not_exec),
    ("markdown >= 10", md_count >= 10),
    ("line plot", "plt.plot(" in all_src),
    ("area plot", "fill_between" in all_src),
    ("histogram", "histplot" in all_src or "plt.hist(" in all_src),
    ("bar plot", "barplot(" in all_src or "plt.bar(" in all_src),
    ("pie plot", "plt.pie(" in all_src),
    ("box plot", "boxplot" in all_src),
    ("scatter", "plt.scatter(" in all_src),
    ("bubble s=", bool(re.search(r"plt\.scatter\([^)]*\bs\s*=", all_src, re.S))),
    ("questions >= 10", all_src.count("Q") >= 10 and "questions_results" in all_src),
    ("insights >= 5", all_out.count("\n- ") >= 5 or all_out.count("- Living") >= 1),
    ("E01 missing", "E01_results" in all_src and "Best missing-value strategy" in all_out),
    ("E02 outliers", "E02_results" in all_src and "Best outlier treatment" in all_out),
    ("E03 scaling", "E03_results" in all_src and "Best scaling option" in all_out),
    ("Encoding compare", "ENC_results" in all_src and "Best encoding" in all_out),
    ("E04 features", "E04_results" in all_src and "Best feature set" in all_out),
    ("E05 PCA", "E05_results" in all_src and "Best option" in all_out),
    ("E06 tuning", "RandomizedSearchCV" in all_src and "tuned_cv_rmse" in all_src),
    ("E07 adaboost", "ada_df" in all_src and "ada_compare_df" in all_src),
    ("E08 init", "initialization_results" in all_src),
    ("E09 cluster compare", "e09_df" in all_src),
    ("plot_tree", "plot_tree(" in all_src),
    ("export_text", "export_text(" in all_src),
    ("specificity", "Specificity (High class)" in all_src),
    ("roc_auc per model", "ROC-AUC (weighted)" in all_src),
    ("CV RMSE selection", 'sort_values(\n    "CV RMSE"' in all_src or '"CV RMSE"' in all_src),
    ("CV F1 selection", '"CV F1"' in all_src),
    ("validation not test", "validation CV RMSE" in all_out and "validation CV F1" in all_out),
    ("size/time", "size_time_df" in all_src and "Model Size (KB)" in all_src),
    ("convergence note", "iterations:" in all_out),
    ("proba aligned", "Probability columns aligned" in all_out),
    ("robustness bonus", "robustness_df" in all_src and "RMSE Degradation" in all_out),
    ("threshold bonus", "threshold_df" in all_src and "Best Threshold" in all_out),
    ("sqlite bonus", "CREATE TABLE IF NOT EXISTS predictions" in all_src),
    ("db records", "Database Records:" in all_out),
    ("insights printed", "clear pricing driver" in all_out),
    ("minmax scaling", "MinMaxScaler" in all_src),
    ("feature selection", "SelectKBest" in all_src),
    ("z-score outlier", "Z-score" in all_src),
    ("5-fold cv", "n_splits=5" in all_src),
    ("app written", '%%writefile' in all_src),
    ("app pages", all(k in all_src for k in [
        "Prediction History", "Batch Prediction", "Clustering",
        "Model Comparison", "Dynamic Decision Threshold",
    ])),
]

print("=" * 70)
for name, ok in checks:
    print(("PASS" if ok else "FAIL"), "|", name)

print()
print("cells:", len(cells), "| markdown:", md_count,
      "| errors:", errors, "| comments:", comments,
      "| not executed:", not_exec)
print()
if errors:
    for e in errors:
        print("ERR", e)
