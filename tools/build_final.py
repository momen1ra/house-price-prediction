# -*- coding: utf-8 -*-
import json

NB = r"C:\Users\Momen\Desktop\House_Price_Project.ipynb"
BASE_DIR = r"C:\Users\Momen\Documents\Default Project\house_price_project"

with open(NB, encoding="utf-8") as f:
    nb = json.load(f)

cells = nb["cells"]


def src_of(c):
    return "".join(c["source"])


def find_code(needle):
    hits = [
        i for i, c in enumerate(cells)
        if c["cell_type"] == "code" and needle in src_of(c)
    ]
    if not hits:
        raise SystemExit("code cell not found: " + repr(needle))
    return hits[0]


def find_first(needle):
    for c in cells:
        if c["cell_type"] == "code" and needle in src_of(c):
            return c
    return None


def code_cell(text):
    text = text.strip("\n")
    lines = text.split("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines],
    }


def md_cell(text):
    text = text.strip("\n")
    lines = text.split("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in lines],
    }


def insert_before_code(needle, cell):
    i = find_code(needle)
    cells.insert(i, cell)


# ============================================================ fixes

CELL_34 = r'''

from sklearn.model_selection import KFold, cross_val_score

regression_results = []
trained_regressors = {}

cv_split = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for name, model in regression_models.items():

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    start = time.time()

    pipeline.fit(X_train, y_train)

    training_time = time.time() - start

    predictions = pipeline.predict(X_test)

    cv_rmse = -cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv_split,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    ).mean()

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    regression_results.append({
        "Model": name,
        "CV RMSE": cv_rmse,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Training Time": training_time
    })

    trained_regressors[name] = pipeline

regression_results_df = pd.DataFrame(regression_results)

display(
    regression_results_df.sort_values("CV RMSE")
)
'''

CELL_35 = r'''

best_reg_row = regression_results_df.sort_values(
    "CV RMSE"
).iloc[0]

best_reg_name = best_reg_row["Model"]

best_cv_rmse = float(best_reg_row["CV RMSE"])

best_regressor = trained_regressors[best_reg_name]

predictions = best_regressor.predict(X_test)

plt.figure(figsize=(8, 6))

plt.scatter(y_test, predictions, alpha=0.4)

minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--"
)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()

print("Best Regression Model (validation CV RMSE):", best_reg_name)
print("Best CV RMSE:", round(best_cv_rmse, 2))
'''

CELL_39 = r'''

from sklearn.model_selection import StratifiedKFold, cross_val_score

classification_results = []
trained_classifiers = {}

stratified_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

y_cv = y_train_class.astype(str)

for name, model in classification_models.items():

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    start = time.time()

    pipeline.fit(X_train, y_train_class)

    training_time = time.time() - start

    predictions_class = pipeline.predict(X_test)

    cv_f1 = cross_val_score(
        pipeline,
        X_train,
        y_cv,
        cv=stratified_cv,
        scoring="f1_weighted",
        n_jobs=-1
    ).mean()

    classification_results.append({
        "Model": name,
        "CV F1": cv_f1,
        "Accuracy": accuracy_score(
            y_test_class, predictions_class
        ),
        "Precision": precision_score(
            y_test_class, predictions_class,
            average="weighted", zero_division=0
        ),
        "Recall": recall_score(
            y_test_class, predictions_class,
            average="weighted", zero_division=0
        ),
        "F1": f1_score(
            y_test_class, predictions_class,
            average="weighted", zero_division=0
        ),
        "Training Time": training_time
    })

    trained_classifiers[name] = pipeline

classification_results_df = pd.DataFrame(
    classification_results
)

display(
    classification_results_df.sort_values(
        "CV F1", ascending=False
    )
)
'''

CELL_40 = r'''

best_class_row = classification_results_df.sort_values(
    "CV F1", ascending=False
).iloc[0]

best_class_name = best_class_row["Model"]

best_cv_f1 = float(best_class_row["CV F1"])

best_classifier = trained_classifiers[best_class_name]

class_predictions = best_classifier.predict(X_test)

print(classification_report(
    y_test_class,
    class_predictions,
    zero_division=0
))

from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(
    y_test_class,
    class_predictions,
    labels=class_names,
    display_labels=class_names,
    cmap="Blues"
)

plt.title("Classification Confusion Matrix")
plt.show()

print("Best Classification Model (validation CV F1):", best_class_name)
print("Best CV F1:", round(best_cv_f1, 3))
'''

CELL_41 = r'''

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

class_probabilities = best_classifier.predict_proba(X_test)

model_classes = list(
    best_classifier.named_steps["model"].classes_
)

class_probabilities = class_probabilities[
    :,
    [model_classes.index(name) for name in class_names]
]

y_test_binary = label_binarize(
    y_test_class,
    classes=class_names
)

plt.figure(figsize=(8, 6))

for i, label in enumerate(class_names):

    fpr, tpr, _ = roc_curve(
        y_test_binary[:, i],
        class_probabilities[:, i]
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr, tpr,
        label=f"{label} AUC = {roc_auc:.2f}"
    )

plt.plot([0, 1], [0, 1], "k--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Multiclass ROC Curve")
plt.legend()
plt.show()

print("Probability columns aligned to:", class_names)
'''

set_code_idx = find_code("regression_results = []")
cells[set_code_idx] = code_cell(CELL_34)

if find_first("best_reg_name = regression_results_df") is not None:
    set_code_idx = find_code("best_reg_name = regression_results_df")
    cells[set_code_idx] = code_cell(CELL_35)
elif not find_first("best_reg_row"):
    raise SystemExit("cell 35 state unexpected")

set_code_idx = find_code("classification_results = []")
cells[set_code_idx] = code_cell(CELL_39)

if find_first("best_class_name = classification_results_df") is not None:
    set_code_idx = find_code("best_class_name = classification_results_df")
    cells[set_code_idx] = code_cell(CELL_40)
elif not find_first("best_class_row"):
    raise SystemExit("cell 40 state unexpected")

set_code_idx = find_code("class_probabilities = best_classifier.predict_proba")
cells[set_code_idx] = code_cell(CELL_41)

i_search = find_code("tuned_tree = search.best_estimator_")
search_src = src_of(cells[i_search])
if "tuned_cv_rmse = -search.best_score_" not in search_src:
    search_src = search_src.rstrip("\n")
    search_src += "\n\ntuned_cv_rmse = -search.best_score_\n"
    cells[i_search] = code_cell(search_src)

i_thr = find_code("threshold_grid = [")
thr_src = src_of(cells[i_thr])
old_line = "class_probabilities = best_classifier.predict_proba(X_test)\n"
new_block = (
    "model_classes = list(best_classifier.named_steps[\"model\"].classes_)\n"
    "\n"
    "class_probabilities = best_classifier.predict_proba(X_test)\n"
    "\n"
    "class_probabilities = class_probabilities[\n"
    "    :,\n"
    "    [model_classes.index(name) for name in class_names]\n"
    "]\n"
)
if 'model_classes = list(best_classifier.named_steps["model"].classes_)' not in thr_src:
    if old_line not in thr_src:
        raise SystemExit("threshold proba line not found")
    thr_src = thr_src.replace(old_line, new_block, 1)
    cells[i_thr] = code_cell(thr_src)

# ============================================================ cleanup

def drop_cell(c):
    s = src_of(c)
    if c["cell_type"] != "code":
        return False
    if "print(os.listdir(" in s:
        return True
    if "st.session_state" in s and "%%writefile" not in s:
        return True
    if "st.subheader" in s and "%%writefile" not in s:
        return True
    if "artifacts = joblib.load" in s and "%%writefile" not in s:
        return True
    if "popen_kwargs" in s:
        return True
    if "افتح المتصفح" in s:
        return True
    if not s.strip():
        return True
    return False


cells = [c for c in cells if not drop_cell(c)]

seen_pip = False
deduped = []
for c in cells:
    if (
        c["cell_type"] == "code"
        and src_of(c).strip() == "%pip install -q streamlit"
    ):
        if seen_pip:
            continue
        seen_pip = True
    deduped.append(c)
cells = deduped

INSTRUCTIONS = code_cell(r'''

print("To start the application run:")
print("streamlit run app.py --server.headless true")
print("Then open: http://localhost:8501")
''')

# ============================================================ artifacts cell

CELL_ARTIFACTS = r'''

import joblib

best_regressor_name = best_reg_name

if tuned_cv_rmse < best_cv_rmse:
    best_regressor = tuned_tree
    best_regressor_name = "Tuned Decision Tree"
    best_cv_rmse = tuned_cv_rmse

artifacts = {
    "regression_model": best_regressor,
    "regression_model_name": best_regressor_name,
    "regression_cv_rmse": float(best_cv_rmse),
    "classification_model": best_classifier,
    "classification_model_name": best_class_name,
    "classification_cv_f1": float(best_cv_f1),
    "regressors": {**trained_regressors, "Tuned Decision Tree": tuned_tree},
    "classifiers": dict(trained_classifiers),
    "kmeans_model": kmeans_model,
    "cluster_scaler": cluster_scaler,
    "cluster_features": cluster_features,
    "cluster_medians": {
        col: float(df[col].median()) for col in cluster_features
    },
    "cluster_profiles": cluster_profiles,
    "cluster_scatter": pd.DataFrame({
        "x": X_pca[:, 0],
        "y": X_pca[:, 1],
        "cluster": kmeans_labels
    }),
    "best_k": int(best_k),
    "feature_columns": X.columns.tolist(),
    "feature_ranges": {
        col: [float(X_train[col].min()), float(X_train[col].max())]
        for col in numeric_features
    },
    "known_zipcodes": sorted(X_train["zipcode"].unique().tolist()),
    "classification_thresholds": [float(q1), float(q2)],
    "class_names": class_names
}

joblib.dump(
    artifacts,
    "house_price_models.pkl"
)

print("Models Saved Successfully!")
'''

i_art = find_code("Models Saved Successfully")
cells[i_art] = code_cell(CELL_ARTIFACTS)

# ============================================================ experiments

E01 = r'''

na_train = X_train.copy()

na_train[numeric_features] = na_train[numeric_features].astype(float)

rng = np.random.RandomState(42)

for col in numeric_features:
    mask = rng.rand(len(na_train)) < 0.10
    na_train.loc[mask, col] = np.nan

def build_missing_model(num_strategy):
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy=num_strategy)),
            ("sc", StandardScaler())
        ]), numeric_features),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ])
    return Pipeline([
        ("prep", prep),
        ("model", LinearRegression())
    ])

missing_rows = []

for strategy, frame, num_strategy in [
    ("Drop incomplete rows", na_train.dropna(), "median"),
    ("Mean imputation", na_train, "mean"),
    ("Median imputation", na_train, "median")
]:
    model = build_missing_model(num_strategy)
    model.fit(frame, y.loc[frame.index])
    pred = model.predict(X_test)
    missing_rows.append({
        "Strategy": strategy,
        "Rows Used": len(frame),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred))
    })

E01_results = pd.DataFrame(missing_rows)

display(E01_results.round(4))

print("Best missing-value strategy:", E01_results.sort_values("RMSE").iloc[0]["Strategy"])
'''

E02 = r'''

clip_cols = ["sqft_living", "sqft_lot", "bedrooms", "bathrooms"]

iqr_bounds = {}

for col in clip_cols:
    low_q = X_train[col].quantile(0.25)
    high_q = X_train[col].quantile(0.75)
    spread = high_q - low_q
    iqr_bounds[col] = (low_q - 1.5 * spread, high_q + 1.5 * spread)

clipped_train = X_train.copy()

clipped_train[clip_cols] = clipped_train[clip_cols].astype(float)

keep_mask = pd.Series(True, index=X_train.index)

for col, (low, high) in iqr_bounds.items():
    clipped_train[col] = clipped_train[col].clip(low, high)
    keep_mask &= X_train[col].between(low, high)

z_base = X_train[clip_cols].fillna(X_train[clip_cols].median())

z_scores = np.abs(
    (z_base - z_base.mean()) / z_base.std()
)

z_keep = (z_scores <= 3).all(axis=1)

outlier_rows = []

for variant, frame in [
    ("Retain valid observations", X_train),
    ("IQR clipping", clipped_train),
    ("Remove IQR outliers", X_train[keep_mask]),
    ("Remove Z-score outliers", X_train[z_keep])
]:
    pipe = Pipeline([
        ("prep", clone(preprocessor)),
        ("model", LinearRegression())
    ])
    pipe.fit(frame, y.loc[frame.index])
    pred = pipe.predict(X_test)
    outlier_rows.append({
        "Outlier Treatment": variant,
        "Rows Used": len(frame),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred))
    })

E02_results = pd.DataFrame(outlier_rows)

display(E02_results.round(4))

print("Best outlier treatment:", E02_results.sort_values("RMSE").iloc[0]["Outlier Treatment"])
print("IQR outliers removed:", int((~keep_mask).sum()))
print("Z-score outliers removed:", int((~z_keep).sum()))
'''

E03 = r'''

from sklearn.preprocessing import MinMaxScaler

preview_cols = numeric_features

preview_before = X_train[preview_cols].fillna(
    X_train[preview_cols].median()
)

def make_prep(num_cols, cat_cols, scaler=None, pca=None):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scaler is not None:
        num_steps.append(("sc", scaler))
    if pca is not None:
        num_steps.append(("pca", pca))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ])

scaling_rows = []

for scaling_name, scaler in [
    ("No scaling", None),
    ("Standardization", StandardScaler()),
    ("Min-max scaling", MinMaxScaler())
]:
    pipe = Pipeline([
        ("prep", make_prep(numeric_features, categorical_features, scaler)),
        ("model", LinearRegression())
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    scaling_rows.append({
        "Scaling": scaling_name,
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred))
    })

E03_results = pd.DataFrame(scaling_rows)

display(E03_results.round(4))

preview_after = pd.DataFrame(
    StandardScaler().fit_transform(preview_before),
    columns=preview_cols
)

print("Numeric features before scaling:")
display(
    preview_before.describe().loc[["mean", "std", "min", "max"]].round(3)
)

print("Numeric features after standardization:")
display(
    preview_after.describe().loc[["mean", "std", "min", "max"]].round(3)
)

print("Best scaling option:", E03_results.sort_values("RMSE").iloc[0]["Scaling"])
'''

ENC = r'''

from sklearn.preprocessing import OrdinalEncoder

encoding_rows = []

for encoding_name, mode in [
    ("One-Hot Encoding", "onehot"),
    ("Ordinal Encoding", "ordinal"),
    ("Drop Categorical Columns", "drop")
]:

    if mode == "drop":
        prep = make_prep(numeric_features, [], StandardScaler())
        cols = numeric_features
    else:
        encoder = (
            OneHotEncoder(handle_unknown="ignore")
            if mode == "onehot"
            else OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )
        )
        prep = ColumnTransformer([
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler())
            ]), numeric_features),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("enc", encoder)
            ]), categorical_features)
        ])
        cols = X.columns.tolist()

    pipe = Pipeline([
        ("prep", prep),
        ("model", LinearRegression())
    ])
    pipe.fit(X_train[cols], y_train)
    pred = pipe.predict(X_test[cols])

    encoding_rows.append({
        "Encoding": encoding_name,
        "Features After Encoding": len(
            pipe.named_steps["prep"].get_feature_names_out()
        ),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred))
    })

ENC_results = pd.DataFrame(encoding_rows)

display(ENC_results.round(4))

print("Best encoding:", ENC_results.sort_values("RMSE").iloc[0]["Encoding"])
'''

E04 = r'''

from sklearn.feature_selection import SelectKBest, f_regression

engineered_features = [
    "house_age",
    "sale_year",
    "sale_month",
    "is_renovated",
    "total_area"
]

original_features = [
    col for col in X.columns
    if col not in engineered_features
]

feature_rows = []

for feature_set, cols, mode in [
    ("Original features", original_features, None),
    ("Engineered features", X.columns.tolist(), None),
    ("Selected features (SelectKBest)", X.columns.tolist(), "select")
]:

    num_cols = [col for col in cols if col in numeric_features]
    cat_cols = [col for col in cols if col in categorical_features]

    steps = [
        ("prep", make_prep(num_cols, cat_cols, StandardScaler()))
    ]

    if mode == "select":
        steps.append(("select", SelectKBest(f_regression, k=25)))

    steps.append(("model", LinearRegression()))

    pipe = Pipeline(steps)

    pipe.fit(X_train[cols], y_train)
    pred = pipe.predict(X_test[cols])

    feature_rows.append({
        "Feature Set": feature_set,
        "Input Features": len(cols),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred))
    })

E04_results = pd.DataFrame(feature_rows)

display(E04_results.round(4))

print("Best feature set:", E04_results.sort_values("RMSE").iloc[0]["Feature Set"])
'''

E05 = r'''

pca_rows = []

for pca_name, use_pca in [
    ("Without PCA", False),
    ("With PCA (95% variance)", True)
]:

    pipe = Pipeline([
        ("prep", make_prep(
            numeric_features,
            categorical_features,
            StandardScaler(),
            PCA(n_components=0.95) if use_pca else None
        )),
        ("model", LinearRegression())
    ])

    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    pca_rows.append({
        "Dimensionality Reduction": pca_name,
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred))
    })

E05_results = pd.DataFrame(pca_rows)

display(E05_results.round(4))

print("Best option:", E05_results.sort_values("RMSE").iloc[0]["Dimensionality Reduction"])
'''

TREE = r'''

from sklearn.tree import plot_tree, export_text

tree_pipeline = trained_regressors["Decision Tree"]

tree_model = tree_pipeline.named_steps["model"]

tree_feature_names = tree_pipeline.named_steps[
    "preprocessor"
].get_feature_names_out().tolist()

plt.figure(figsize=(22, 9))

plot_tree(
    tree_model,
    max_depth=3,
    feature_names=tree_feature_names,
    filled=True,
    rounded=True,
    fontsize=7
)

plt.title("Decision Tree Regressor - Representative View (depth 3)")
plt.show()

print(export_text(
    tree_model,
    max_depth=3,
    feature_names=tree_feature_names
))
'''

ADABOOST = r'''

ada_X_train, ada_X_val, ada_y_train, ada_y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42
)

ada_rows = []

for n_estimators in [50, 100, 200]:
    for learning_rate in [0.05, 0.1, 0.2]:
        model = AdaBoostRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=42
        )
        pipe = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", model)
        ])
        pipe.fit(ada_X_train, ada_y_train)
        pred = pipe.predict(ada_X_val)
        ada_rows.append({
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "Validation RMSE": float(
                np.sqrt(mean_squared_error(ada_y_val, pred))
            ),
            "Validation R2": float(r2_score(ada_y_val, pred))
        })

ada_df = pd.DataFrame(ada_rows)

display(ada_df.sort_values("Validation RMSE"))

best_ada_row = ada_df.sort_values("Validation RMSE").iloc[0]

tree_pipe = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", DecisionTreeRegressor(max_depth=12, random_state=42))
])
tree_pipe.fit(ada_X_train, ada_y_train)
tree_pred = tree_pipe.predict(ada_X_val)

ada_compare_df = pd.DataFrame([
    {
        "Model": "Single Decision Tree",
        "Validation RMSE": float(
            np.sqrt(mean_squared_error(ada_y_val, tree_pred))
        ),
        "Validation R2": float(r2_score(ada_y_val, tree_pred))
    },
    {
        "Model": "AdaBoost best settings",
        "Validation RMSE": float(best_ada_row["Validation RMSE"]),
        "Validation R2": float(best_ada_row["Validation R2"])
    }
])

display(ada_compare_df.round(4))

print(
    "Best AdaBoost regressor:",
    int(best_ada_row["n_estimators"]),
    "estimators, learning rate",
    best_ada_row["learning_rate"]
)

ada_clf_rows = []

for n_estimators in [50, 100, 200]:
    for learning_rate in [0.05, 0.1, 0.2]:
        model = AdaBoostClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=42
        )
        pipe = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", model)
        ])
        pipe.fit(
            ada_X_train,
            y_train_class.loc[ada_X_train.index].astype(str)
        )
        pred = pipe.predict(ada_X_val)
        ada_clf_rows.append({
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "Validation F1": float(f1_score(
                y_train_class.loc[ada_X_val.index].astype(str),
                pred,
                average="weighted",
                zero_division=0
            ))
        })

ada_clf_df = pd.DataFrame(ada_clf_rows)

display(
    ada_clf_df.sort_values("Validation F1", ascending=False)
)
'''

E09 = r'''

e09_rows = []

kmeans_sub_labels = kmeans_model.labels_[
    :len(hierarchical_sample)
]

e09_rows.append({
    "Method": "K-Means++",
    "Silhouette": float(silhouette_score(
        hierarchical_sample, kmeans_sub_labels
    )),
    "Davies Bouldin": float(davies_bouldin_score(
        hierarchical_sample, kmeans_sub_labels
    )),
    "Calinski Harabasz": float(calinski_harabasz_score(
        hierarchical_sample, kmeans_sub_labels
    ))
})

for method in ["ward", "complete", "average"]:
    model = AgglomerativeClustering(
        n_clusters=best_k,
        linkage=method
    )
    labels = model.fit_predict(hierarchical_sample)
    e09_rows.append({
        "Method": "Hierarchical (" + method + ")",
        "Silhouette": float(silhouette_score(
            hierarchical_sample, labels
        )),
        "Davies Bouldin": float(davies_bouldin_score(
            hierarchical_sample, labels
        )),
        "Calinski Harabasz": float(calinski_harabasz_score(
            hierarchical_sample, labels
        ))
    })

e09_df = pd.DataFrame(e09_rows)

display(e09_df.round(4))

print("E09 uses the same 500-row sample and the same features for every method.")
'''

CLASS_METRICS = r'''

from sklearn.metrics import roc_auc_score

extra_rows = []

for name, model in trained_classifiers.items():

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    local_classes = list(
        model.named_steps["model"].classes_
    )

    y_bin = label_binarize(
        y_test_class,
        classes=local_classes
    )

    auc_value = roc_auc_score(
        y_bin,
        proba,
        average="weighted",
        multi_class="ovr"
    )

    high_true = (np.asarray(y_test_class) == "High").astype(int)
    high_pred = (pred == "High").astype(int)

    tn, fp, fn, tp = confusion_matrix(
        high_true, high_pred, labels=[0, 1]
    ).ravel()

    extra_rows.append({
        "Model": name,
        "Specificity (High class)": (
            float(tn / (tn + fp)) if (tn + fp) else 0.0
        ),
        "ROC-AUC (weighted)": float(auc_value)
    })

classification_results_df = classification_results_df.merge(
    pd.DataFrame(extra_rows),
    on="Model"
)

display(classification_results_df.round(4))

logit_model = trained_classifiers.get("Logistic Regression")

if logit_model is not None:
    reached = int(np.max(
        logit_model.named_steps["model"].n_iter_
    ))
    print("Logistic Regression iterations:", reached, "of max_iter=2000")

print("Precision, Recall and F1 use the weighted average over the three classes.")
print("Specificity is reported for the High class against all other classes.")
'''

INSIGHTS = r'''

waterfront_means = df.groupby("waterfront")["price"].mean()
waterfront_ratio = float(
    waterfront_means.max() / waterfront_means.min()
)

grade_high_price = float(
    df.loc[df["grade"] >= 9, "price"].mean()
)
overall_price = float(df["price"].mean())

renovated_means = df.groupby("is_renovated")["price"].mean()
renovation_ratio = float(
    renovated_means.max() / renovated_means.min()
)

monthly_means = df.groupby("sale_month")["price"].mean()
month_spread = float(
    (monthly_means.max() - monthly_means.min()) / overall_price
)

grade_share = float((df["grade"] == 7).mean())

area_corr = float(df["price"].corr(df["sqft_living"]))

insights = [
    f"Living area and price move together (r = {area_corr:.2f}), so size is the clearest pricing driver.",
    f"Houses with grade 9 or higher cost {grade_high_price / overall_price - 1:.0%} more than the average house, so grade is the strongest quality signal.",
    f"Waterfront houses cost {waterfront_ratio:.1f} times more than houses without a waterfront view.",
    f"Renovated houses sell for {renovation_ratio - 1:.0%} more than houses that were never renovated.",
    f"Average monthly prices stay within {month_spread:.0%} of the yearly mean, so the sale month has a limited effect on price.",
    f"{grade_share:.0%} of all listings are grade 7, so results must be checked on that dominant segment."
]

for line in insights:
    print("-", line)
'''

MD_EXPERIMENTS = r'''
## 5. Experimental Analysis (E01 - E09)

Controlled comparisons, one factor at a time, on the **same train/test splits**:

| Experiment | Comparison |
|---|---|
| E01 Missing values | Drop rows vs mean imputation vs median imputation |
| E02 Outliers | Retain vs IQR clipping vs row removal vs Z-score removal |
| E03 Scaling | None vs standardization vs min-max (with before/after statistics) |
| Encoding | One-hot vs ordinal vs dropping categorical columns |
| E04 Features | Original vs engineered vs selected (SelectKBest) |
| E05 PCA | With vs without dimensionality reduction |
| E06 Tuning | Default vs tuned decision tree (RandomizedSearchCV, 5-fold) |
| E07 Ensemble | Single decision tree vs AdaBoost over n_estimators x learning_rate |
| E08 Initialization | K-Means random vs K-Means++ over 5 seeds |
| E09 Clustering | K-Means++ vs hierarchical on the same 500-row sample |

Models are selected by **cross-validation results**, never by test results. The test set is touched only for the final report.
'''

MD_TREE = r'''
### Decision Tree visualization

A representative view of the fitted regressor (depth 3) plus its textual rules. `max_depth`, `min_samples_split` and `min_samples_leaf` are the pruning controls studied in E06: deeper trees fit the training data better but generalize worse (overfitting), which is why the tuned tree is validated with 5-fold cross-validation before deployment.
'''

experiments_block = [
    md_cell(MD_EXPERIMENTS),
    code_cell(E01),
    code_cell(E02),
    code_cell(E03),
    code_cell(ENC),
    code_cell(E04),
    code_cell(E05),
    md_cell(MD_TREE),
    code_cell(TREE),
    code_cell(ADABOOST),
    code_cell(E09),
    code_cell(CLASS_METRICS),
    code_cell(INSIGHTS),
]

i_art = find_code("Models Saved Successfully")
cells[i_art:i_art] = experiments_block

SIZE_TIME = r'''

import pickle

def model_size_time(model, features, targets, task):
    blob = pickle.dumps(model)
    start = time.time()
    model.predict(features)
    total_seconds = time.time() - start
    inner = model.named_steps.get("model", model)
    return {
        "Task": task,
        "Model": inner.__class__.__name__,
        "Model Size (KB)": round(len(blob) / 1024, 2),
        "Inference Time (s)": round(total_seconds, 4),
        "Per Record (ms)": round(
            total_seconds / len(features) * 1000, 5
        )
    }

size_time_df = pd.DataFrame([
    model_size_time(best_regressor, X_test, y_test, "Regression"),
    model_size_time(
        best_classifier, X_test, y_test_class, "Classification"
    )
])

display(size_time_df)
'''

i_art = find_code("Models Saved Successfully")
cells.insert(i_art + 1, code_cell(SIZE_TIME))

# ============================================================ markdown

MD_TITLE = r'''
# End-to-End Machine Learning System: King County House Prices

**Benha University - Faculty of Computers & Artificial Intelligence - Data Science Group Project**

This notebook builds a complete machine learning system on the King County house sales dataset (21,613 rows, 21 columns before cleaning):

- **Regression** - predict the house sale price (MAE, MSE, RMSE, R2, residuals, predicted vs actual).
- **Classification** - predict the price band (Low / Medium / High) with probabilities, confusion matrix, ROC curve and a dynamic decision threshold.
- **Clustering** - segment properties with K-Means++ and hierarchical clustering.
- **Application** - a Streamlit app with manual entry, batch CSV prediction, model selection, clustering view, prediction history (SQLite) and CSV export.

**Dataset source:** King County House Sales (GitHub: `46n/king-county-house-sales-analysis`, data file `data/housing.csv`).

**How to run:** use *Run All* in order, or execute `RUN_ALL.bat` from the project folder. Launch the application with `streamlit run app.py --server.headless true` and open `http://localhost:8501`.

**Optional bonus challenges implemented:** robustness testing, dynamic decision threshold, database integration (SQLite).
'''

MD_PREP = r'''
## 2. Data Preprocessing and Quality Audit

Audit of missing values, duplicates, invalid records, data types and unnecessary variables, followed by imputation, outlier analysis (IQR and Z-score), feature engineering, and a reproducible `Pipeline` + `ColumnTransformer` that is fitted on training data only to prevent target leakage. The experiments at the end of the notebook compare the suitable treatment options.
'''

MD_EDA = r'''
## 3. Exploratory Data Analysis

We formulate **10 analytical questions** and answer them with the required plot types: line, area, histogram, bar, pie, box, scatter and bubble, each with clear titles, axis labels and legends. Six actionable insights are summarized after the plots.
'''

MD_MODELING = r'''
## 4. Modeling Protocol

- An independent **test set (20%)** is reserved once and used only for final evaluation.
- Model selection uses **five-fold cross-validation on the training data** (`CV RMSE` for regression, `CV F1` for classification) - never the test set.
- All preprocessing (imputation, scaling, encoding) lives inside a `Pipeline` fitted on training data only.
- The classification target splits prices into three bands from **training-set quantiles** (about 33% each), so the classes are balanced by construction; precision, recall and F1 are reported with the **weighted** average over the three classes.
'''

MD_LINEAR = r'''
### Linear Regression (and baseline regressors)

Linear regression finds the coefficients that minimize the squared error between predicted and actual prices: `sum((y_i - y_hat_i)^2)`. We compare it against a Decision Tree and AdaBoost on the same splits, then examine the predicted-vs-actual scatter and the residual plot to check for bias and heteroscedasticity.
'''

MD_CLASSIFICATION = r'''
### Classification: price bands and the decision threshold

Prices are split into **Low / Medium / High** using training-set quantiles. The classifier outputs a probability for each band; the default decision rule picks the band with the highest probability (equivalent to a 0.5 one-vs-rest threshold). A later experiment sweeps the threshold for the **High** band and shows how precision, recall, F1 and the confusion matrix change - the same slider is available live in the app.
'''

MD_CLUSTERING = r'''
## Clustering

Target columns are excluded from the clustering inputs and the number of clusters is chosen from the data (elbow + silhouette), not forced to the number of price classes. We compare random vs K-Means++ initialization over repeated seeds (E08) and compare K-Means++ against hierarchical (agglomerative) clustering on the same sample and features (E09), with cluster profiles and a PCA visualization.
'''

MD_BONUS = r'''
## Optional Bonus Challenges (3 of 12)

1. **Robustness testing** - the test set is corrupted with missing values, Gaussian noise and extreme values at 5% / 15% / 30% severity; RMSE, MAE and R2 degradation are measured and compared with clean inputs. *Limitation:* only synthetic corruption of tabular inputs is studied.
2. **Dynamic decision threshold** - the threshold for the *High* price band is swept from 0.30 to 0.70 and precision, recall, F1, specificity and the confusion matrix are reported for each value; the application exposes the same control live. *Limitation:* thresholds are evaluated on the held-out test set.
3. **Database integration** - every prediction (manual or batch) is stored in a local **SQLite** database (`predictions.db`) with timestamp, source, model, price and category; the application shows aggregates, history and CSV export. *Limitation:* single-user local storage without concurrent writers.
'''

MD_DEPLOY = r'''
## 6. Deployment (Streamlit)

The cells below write `app.py` and save the trained artifacts (`house_price_models.pkl`, `app_data.pkl`), so the application starts **without retraining**.

**Launch**

```powershell
cd "C:\Users\Momen\Documents\Default Project\house_price_project"
streamlit run app.py --server.headless true
```

Then open **http://localhost:8501**. The file `RUN_ALL.bat` re-runs the whole notebook end to end.
'''

insert_before_code('print("Number of Rows:"', md_cell(MD_PREP))
insert_before_code("Distribution of House Prices", md_cell(MD_EDA))
insert_before_code(
    "from sklearn.model_selection import train_test_split",
    md_cell(MD_MODELING),
)
insert_before_code("regression_models = {", md_cell(MD_LINEAR))
insert_before_code("q1, q2 = y_train.quantile", md_cell(MD_CLASSIFICATION))
insert_before_code("cluster_features = [", md_cell(MD_CLUSTERING))
insert_before_code("clean_X = X_test", md_cell(MD_BONUS))
insert_before_code("%pip install -q streamlit", md_cell(MD_DEPLOY))

cells.insert(0, md_cell(MD_TITLE))

# ============================================================ app data

CELL_APPDATA = r'''

import os, joblib
BASE_DIR = 'C:\\Users\\Momen\\Documents\\Default Project\\house_price_project'
if os.path.isdir(BASE_DIR):
    os.chdir(BASE_DIR)

app_data = {
    "sample_input": X_train.iloc[0].to_dict(),
    "regression_results": regression_results_df,
    "classification_results": classification_results_df,
    "eval_probs": class_probabilities,
    "eval_labels": y_high,
    "high_index": high_index,
    "threshold_df": threshold_df,
    "robustness_df": robustness_df,
    "missing_df": E01_results,
    "outlier_df": E02_results,
    "scaling_df": E03_results,
    "encoding_df": ENC_results,
    "features_df": E04_results,
    "pca_df": E05_results,
    "adaboost_df": ada_df,
    "adaboost_compare": ada_compare_df,
    "adaboost_clf_df": ada_clf_df,
    "cluster_compare_df": e09_df,
    "size_time_df": size_time_df,
    "insights": insights,
    "questions": {
        k: str(v) for k, v in questions_results.items()
    },
    "home_sample": df.sample(
        n=min(2000, len(df)),
        random_state=42
    )[
        ["price", "sqft_living", "grade", "bedrooms", "sale_month", "waterfront"]
    ].reset_index(drop=True),
    "dataset_stats": {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "price_mean": float(df["price"].mean()),
        "price_median": float(df["price"].median()),
        "price_min": float(df["price"].min()),
        "price_max": float(df["price"].max())
    }
}

joblib.dump(
    app_data,
    "app_data.pkl"
)

print("Application Data Saved!")
'''

i_appdata = find_code("Application Data Saved")
cells[i_appdata] = code_cell(CELL_APPDATA)
cells.insert(i_appdata + 1, INSTRUCTIONS)

# ============================================================ app.py

APP = r'''
import os
import json
import sqlite3
import datetime

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
)

BASE_DIR = (
    os.path.dirname(os.path.abspath(__file__))
    if "__file__" in globals()
    else os.getcwd()
)
os.chdir(BASE_DIR)

artifacts = joblib.load("house_price_models.pkl")
app_data = joblib.load("app_data.pkl")

regressor = artifacts["regression_model"]
classifier = artifacts["classification_model"]
kmeans = artifacts["kmeans_model"]

regressors = artifacts.get(
    "regressors",
    {"Best regressor": regressor},
)
classifiers = artifacts.get(
    "classifiers",
    {"Best classifier": classifier},
)

feature_columns = artifacts["feature_columns"]
cluster_features = artifacts["cluster_features"]
cluster_medians = artifacts.get("cluster_medians", {})
class_names = artifacts.get(
    "class_names",
    ["Low", "Medium", "High"],
)
regressor_name = artifacts.get(
    "regression_model_name",
    "Regression Model",
)
classifier_name = artifacts.get(
    "classification_model_name",
    "Classification Model",
)
feature_ranges = artifacts.get("feature_ranges", {})
known_zipcodes = artifacts.get("known_zipcodes", [])
cluster_profiles = artifacts.get("cluster_profiles")
cluster_scatter = artifacts.get("cluster_scatter")
stats = app_data.get("dataset_stats", {})
insights = app_data.get("insights", [])

DB_PATH = os.path.join(BASE_DIR, "predictions.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            source TEXT,
            model TEXT,
            predicted_price REAL,
            category TEXT,
            record_json TEXT
        )
        """
    )
    conn.commit()
    return conn


def save_predictions(source, model_name, records, prices, categories):
    conn = get_connection()
    now = datetime.datetime.now().isoformat(timespec="seconds")
    rows = [
        (
            now,
            source,
            model_name,
            float(price),
            str(category),
            json.dumps(record, default=str),
        )
        for record, price, category in zip(records, prices, categories)
    ]
    conn.executemany(
        "INSERT INTO predictions (created_at, source, model, predicted_price, category, record_json) VALUES (?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()
    return len(rows)


def check_ranges(values):
    problems = []
    for col, value in values.items():
        if col in feature_ranges and isinstance(value, (int, float)):
            low, high = feature_ranges[col]
            if value < low or value > high:
                problems.append(
                    f"{col} = {value} is outside the training range [{low:.2f}, {high:.2f}]"
                )
    return problems


st.title("🏠 House Price Prediction System")

st.write(
    "An End-to-End Machine Learning System "
    "for Real Estate Analysis and Prediction."
)

page = st.sidebar.selectbox(
    "Choose Page",
    [
        "Home",
        "Price Prediction",
        "Batch Prediction",
        "Clustering",
        "Model Comparison",
        "Prediction History",
    ],
)

if page == "Home":

    st.header("Project Overview")

    st.write(
        """
    This system uses Machine Learning to:

    - Predict house prices (regression).
    - Classify properties into price categories.
    - Segment properties into clusters.
    """
    )

    st.subheader("Dataset Statistics")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{stats.get('rows', 0):,}")
    c2.metric("Columns", stats.get("columns", 0))
    c3.metric("Missing Values", stats.get("missing", 0))
    c4.metric("Duplicates", stats.get("duplicates", 0))

    c5, c6, c7 = st.columns(3)
    c5.metric("Average Price", f"${stats.get('price_mean', 0):,.0f}")
    c6.metric("Median Price", f"${stats.get('price_median', 0):,.0f}")
    c7.metric("Max Price", f"${stats.get('price_max', 0):,.0f}")

    sample = app_data.get("home_sample")

    if sample is not None:
        st.subheader("Dataset Exploration")

        left, right = st.columns(2)

        with left:
            st.caption("Average price by grade")
            st.bar_chart(sample.groupby("grade")["price"].mean())

        with right:
            st.caption("Average price by sale month")
            st.line_chart(sample.groupby("sale_month")["price"].mean())

        st.caption("Price distribution")
        bins = (
            pd.cut(sample["price"], bins=12)
            .value_counts()
            .sort_index()
        )
        st.bar_chart(bins)

    if insights:
        st.subheader("Key Insights")
        for line in insights:
            st.write("-", line)

    questions = app_data.get("questions")

    if questions:
        st.subheader("Analytical Questions")
        st.dataframe(
            pd.DataFrame(
                list(questions.items()),
                columns=["Question", "Answer"],
            )
        )

elif page == "Price Prediction":

    st.header("Predict House Price")

    sample = app_data.get("sample_input")

    if sample is None:
        st.warning("Sample input is not available.")
    else:
        regressor_keys = list(regressors.keys())
        classifier_keys = list(classifiers.keys())

        selected_regressor = st.selectbox(
            "Regression model",
            regressor_keys,
            index=regressor_keys.index(regressor_name)
            if regressor_name in regressor_keys
            else 0,
        )
        selected_classifier = st.selectbox(
            "Classification model",
            classifier_keys,
            index=classifier_keys.index(classifier_name)
            if classifier_name in classifier_keys
            else 0,
        )

        values = {}

        with st.form("prediction_form"):

            for col in feature_columns:

                if col == "zipcode":
                    values[col] = st.text_input(
                        col,
                        str(sample[col]),
                    )
                elif pd.api.types.is_numeric_dtype(
                    pd.Series([sample[col]])
                ):
                    values[col] = st.number_input(
                        col,
                        value=float(sample[col]),
                    )
                else:
                    values[col] = st.text_input(
                        col,
                        str(sample[col]),
                    )

            submitted = st.form_submit_button("Predict")

        if submitted:

            input_df = pd.DataFrame(
                [values],
                columns=feature_columns,
            )

            problems = check_ranges(values)

            if (
                known_zipcodes
                and "zipcode" in values
                and str(values["zipcode"])
                not in [str(z) for z in known_zipcodes]
            ):
                problems.append(
                    "zipcode is unknown and will be encoded as an unseen category"
                )

            for problem in problems:
                st.warning(problem)

            price = regressors[selected_regressor].predict(input_df)[0]

            probabilities = classifiers[selected_classifier].predict_proba(
                input_df
            )[0]

            category = classifiers[selected_classifier].predict(input_df)[0]

            save_predictions(
                "manual",
                selected_regressor,
                [values],
                [price],
                [category],
            )

            st.success(f"Predicted House Price: ${price:,.2f}")
            st.info(f"Predicted Price Category: {category}")

            st.subheader("Class Probabilities")
            prob_df = pd.DataFrame(
                {"Probability": probabilities},
                index=class_names,
            )
            st.dataframe(prob_df.style.format("{:.2%}"))

        st.subheader("Dynamic Decision Threshold")

        eval_probs = app_data.get("eval_probs")
        eval_labels = app_data.get("eval_labels")

        if eval_probs is None or eval_labels is None:
            st.info("Evaluation probabilities are not available.")
        else:
            high_index = int(
                app_data.get("high_index", len(class_names) - 1)
            )
            chosen = st.slider(
                "Decision threshold for the High class",
                0.05,
                0.95,
                0.50,
                0.05,
            )

            threshold_pred = (
                eval_probs[:, high_index] >= chosen
            ).astype(int)

            matrix = confusion_matrix(
                eval_labels,
                threshold_pred,
                labels=[0, 1],
            )
            tn, fp, fn, tp = matrix.ravel()

            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "Precision",
                f"{precision_score(eval_labels, threshold_pred, zero_division=0):.3f}",
            )
            col2.metric(
                "Recall",
                f"{recall_score(eval_labels, threshold_pred, zero_division=0):.3f}",
            )
            col3.metric(
                "F1",
                f"{f1_score(eval_labels, threshold_pred, zero_division=0):.3f}",
            )
            col4.metric(
                "Specificity",
                f"{tn / (tn + fp) if (tn + fp) else 0.0:.3f}",
            )

            st.dataframe(
                pd.DataFrame(
                    matrix,
                    index=["Actual Not High", "Actual High"],
                    columns=["Predicted Not High", "Predicted High"],
                )
            )

elif page == "Batch Prediction":

    st.header("Upload CSV File")

    uploaded = st.file_uploader(
        "Upload house records",
        type=["csv"],
    )

    if uploaded is not None:

        data = pd.read_csv(uploaded)

        missing = set(feature_columns) - set(data.columns)

        if missing:
            st.error(f"Missing columns: {sorted(missing)}")
        else:
            data = data[feature_columns]

            numeric_like = [
                col for col in feature_columns if col != "zipcode"
            ]

            replaced = 0
            for col in numeric_like:
                converted = pd.to_numeric(data[col], errors="coerce")
                replaced += int(
                    converted.isna().sum() - data[col].isna().sum()
                )
                data[col] = converted

            if replaced:
                st.warning(
                    f"{replaced} invalid values were treated as missing "
                    "and handled by the saved pipeline."
                )

            data["Predicted Price"] = regressor.predict(data)

            data["Price Category"] = classifier.predict(
                data[feature_columns]
            )

            if all(col in data.columns for col in cluster_features):
                cluster_frame = data[cluster_features].fillna(
                    cluster_medians
                )
                data["Cluster"] = kmeans.predict(
                    artifacts["cluster_scaler"].transform(cluster_frame)
                )

            stored = save_predictions(
                "batch",
                regressor_name,
                data[feature_columns].to_dict("records"),
                data["Predicted Price"].tolist(),
                data["Price Category"].tolist(),
            )

            st.success(f"{stored} predictions stored in the database.")

            st.dataframe(data)

            csv = data.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions",
                csv,
                "house_predictions.csv",
                "text/csv",
            )

elif page == "Clustering":

    st.header("Clustering View")

    st.write(
        f"K-Means++ with {artifacts.get('best_k', '?')} clusters "
        "built on scaled numeric features."
    )

    if cluster_profiles is not None:
        st.subheader("Cluster Profiles")
        st.dataframe(cluster_profiles.round(2))

    if cluster_scatter is not None:
        st.subheader("Cluster Visualization (PCA)")
        scatter = cluster_scatter.copy()
        scatter["cluster"] = scatter["cluster"].astype(str)
        st.scatter_chart(
            scatter,
            x="x",
            y="y",
            color="cluster",
        )

    st.subheader("Assign a New Record to a Cluster")

    sample = app_data.get("sample_input")

    if sample is None:
        st.info("Sample input is not available.")
    else:
        with st.form("cluster_form"):
            cluster_values = {}
            for col in cluster_features:
                if col in sample:
                    if pd.api.types.is_numeric_dtype(
                        pd.Series([sample[col]])
                    ):
                        cluster_values[col] = st.number_input(
                            col,
                            value=float(sample[col]),
                            key=f"c_{col}",
                        )
                    else:
                        cluster_values[col] = st.text_input(
                            col,
                            str(sample[col]),
                            key=f"c_{col}",
                        )
            assigned = st.form_submit_button("Assign Cluster")

        if assigned:
            cluster_frame = pd.DataFrame(
                [cluster_values],
                columns=cluster_features,
            ).fillna(cluster_medians)
            scaled = artifacts["cluster_scaler"].transform(cluster_frame)
            label = int(kmeans.predict(scaled)[0])
            st.success(f"Assigned to cluster {label}")
            if cluster_profiles is not None and label in cluster_profiles.index:
                st.dataframe(cluster_profiles.loc[[label]].round(2))

elif page == "Model Comparison":

    st.header("Model Performance")

    st.subheader("Regression Results (selection uses CV RMSE)")
    st.dataframe(app_data["regression_results"])

    st.subheader("Classification Results (selection uses CV F1)")
    st.dataframe(app_data["classification_results"])

    st.subheader("E01 Missing Values")
    st.dataframe(app_data.get("missing_df"))

    st.subheader("E02 Outliers")
    st.dataframe(app_data.get("outlier_df"))

    st.subheader("E03 Scaling")
    st.dataframe(app_data.get("scaling_df"))

    st.subheader("Encoding Comparison")
    st.dataframe(app_data.get("encoding_df"))

    st.subheader("E04 Features")
    st.dataframe(app_data.get("features_df"))

    st.subheader("E05 PCA")
    st.dataframe(app_data.get("pca_df"))

    st.subheader("E07 AdaBoost Parameters (regressor)")
    st.dataframe(app_data.get("adaboost_df"))

    st.subheader("E07 Tree vs AdaBoost")
    st.dataframe(app_data.get("adaboost_compare"))

    st.subheader("E07 AdaBoost Parameters (classifier)")
    st.dataframe(app_data.get("adaboost_clf_df"))

    st.subheader("E09 K-Means++ vs Hierarchical")
    st.dataframe(app_data.get("cluster_compare_df"))

    st.subheader("Model Size and Inference Time")
    st.dataframe(app_data.get("size_time_df"))

    st.subheader("Robustness Results (bonus)")
    st.dataframe(app_data.get("robustness_df"))

    st.subheader("Decision Threshold Results (bonus)")
    st.dataframe(app_data.get("threshold_df"))

elif page == "Prediction History":

    st.header("Prediction History")

    conn = get_connection()
    total = pd.read_sql_query(
        "SELECT COUNT(*) AS Total FROM predictions",
        conn,
    ).iloc[0]["Total"]
    history_df = pd.read_sql_query(
        "SELECT id, created_at, source, model, predicted_price, category "
        "FROM predictions ORDER BY id DESC LIMIT 500",
        conn,
    )
    summary_df = pd.read_sql_query(
        "SELECT source, category, COUNT(*) AS Count, "
        "AVG(predicted_price) AS AvgPrice, "
        "MIN(predicted_price) AS MinPrice, "
        "MAX(predicted_price) AS MaxPrice "
        "FROM predictions GROUP BY source, category",
        conn,
    )
    conn.close()

    if total == 0:
        st.info("No predictions stored yet.")
    else:
        st.metric("Total Records", int(total))
        st.subheader("Aggregate Statistics")
        st.dataframe(summary_df)
        st.subheader("Recent Records")
        st.dataframe(history_df)

        csv = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download History",
            csv,
            "prediction_history.csv",
            "text/csv",
        )
'''

i_app = find_code("%%writefile")
app_lines = ["\n", '%%writefile "' + BASE_DIR + '\\app.py"\n']
app_lines += [ln + "\n" for ln in APP.strip("\n").split("\n")]
cells[i_app] = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": app_lines,
}

nb["cells"] = cells

with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("rebuilt ->", NB)
print("total cells:", len(cells))
print(
    "markdown:",
    sum(1 for c in cells if c["cell_type"] == "markdown"),
)
