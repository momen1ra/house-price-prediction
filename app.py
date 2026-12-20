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
        bins.index = [str(interval) for interval in bins.index]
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
