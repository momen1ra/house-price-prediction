"""
End-to-End Machine Learning System: King County House Prices
Benha University - Faculty of Computers & Artificial Intelligence
Data Science Group Project

Complete code extracted from House_Price_Project.ipynb (87 cells, 0 errors).
Run from top to bottom. The dataset housing.csv must be in this folder
(the code downloads it automatically on first run).
"""

import subprocess
import sys

from IPython.display import display



subprocess.run([sys.executable, '-m', 'pip', 'install', "-q", "pandas", "numpy", "matplotlib", "seaborn", "plotly", "scikit-learn", "scipy", "joblib", "streamlit"], check=True)


import os
import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = r"C:\Users\Momen\Documents\Default Project\house_price_project"
if os.path.isdir(BASE_DIR):
    os.chdir(BASE_DIR)

file_path = os.path.join("king-county-house-sales-analysis", "data", "housing.csv")

if not os.path.isfile(file_path):
    try:
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "https://github.com/46n/king-county-house-sales-analysis.git",
            ],
            check=True,
        )
    except Exception:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        import urllib.request
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/46n/king-county-house-sales-analysis/main/data/housing.csv",
            file_path,
        )

df = pd.read_csv(file_path)

df_raw = df.copy()

print("Dataset Loaded Successfully!")


display(df.head())

display(df.tail())


print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])
print("Dataset Shape:", df.shape)


df.info()


display(df.describe().T)


print("Column Names:")
for col in df.columns:
    print(col)


numerical_cols = df.select_dtypes(include=np.number).columns.tolist()

categorical_cols = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("Numerical Columns:")
print(numerical_cols)

print("\nCategorical Columns:")
print(categorical_cols)


display(df.describe(include="all").T)


missing = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Percentage": (df.isnull().mean() * 100).round(2)
})

display(missing[missing["Missing Values"] > 0])


print("Duplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)


df["date"] = pd.to_datetime(df["date"], errors="coerce")

df["sale_year"] = df["date"].dt.year
df["sale_month"] = df["date"].dt.month

df.drop(columns=["id", "date"], inplace=True)

print(df.shape)
display(df.head())


print("Invalid Prices:", (df["price"] <= 0).sum())
print("Invalid Bedrooms:", (df["bedrooms"] < 0).sum())
print("Invalid Bathrooms:", (df["bathrooms"] < 0).sum())

display(df.describe().T)


from sklearn.impute import SimpleImputer

numeric_data = df.select_dtypes(include=np.number)

mean_imputer = SimpleImputer(strategy="mean")
median_imputer = SimpleImputer(strategy="median")

mean_result = mean_imputer.fit_transform(numeric_data)
median_result = median_imputer.fit_transform(numeric_data)

print("Mean Imputation Shape:", mean_result.shape)
print("Median Imputation Shape:", median_result.shape)


plt.figure(figsize=(10, 5))
sns.boxplot(x=df["price"])
plt.title("House Price Outliers")
plt.xlabel("Price")
plt.show()


Q1 = df["price"].quantile(0.25)
Q3 = df["price"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[
    (df["price"] < lower) |
    (df["price"] > upper)
]

print("Lower Bound:", lower)
print("Upper Bound:", upper)
print("Number of Outliers:", len(outliers))


df["house_age"] = df["sale_year"] - df["yr_built"]

df["is_renovated"] = (
    df["yr_renovated"] > 0
).astype(int)

df["total_area"] = (
    df["sqft_living"] + df["sqft_basement"]
)

df["price_per_sqft"] = (
    df["price"] / df["sqft_living"].replace(0, np.nan)
)

display(df.head())


plt.figure(figsize=(10, 5))

sns.histplot(
    df["price"],
    bins=50,
    kde=True
)

plt.title("Distribution of House Prices")
plt.xlabel("House Price ($)")
plt.ylabel("Frequency")
plt.show()


plt.figure(figsize=(10, 5))

sns.histplot(
    df["sqft_living"],
    bins=40,
    kde=True
)

plt.title("Distribution of Living Area")
plt.show()


plt.figure(figsize=(15, 10))

corr = df.select_dtypes(include=np.number).corr()

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix")
plt.show()


plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="sqft_living",
    y="price",
    alpha=0.4
)

plt.title("Price vs Living Area")
plt.show()


plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="bedrooms",
    y="price",
    errorbar=None
)

plt.title("Average Price by Bedrooms")
plt.show()


plt.figure(figsize=(7, 5))

sns.boxplot(
    data=df,
    x="waterfront",
    y="price"
)

plt.title("Waterfront vs House Price")
plt.show()


waterfront_counts = df["waterfront"].value_counts()

plt.figure(figsize=(7, 7))

plt.pie(
    waterfront_counts,
    labels=["No Waterfront", "Waterfront"],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Waterfront Property Distribution")
plt.show()


monthly_prices = df.groupby("sale_month")["price"].mean()

plt.figure(figsize=(10, 5))

plt.plot(
    monthly_prices.index,
    monthly_prices.values,
    marker="o"
)

plt.title("Average House Price by Sale Month")
plt.xlabel("Month")
plt.ylabel("Average Price")
plt.grid()
plt.show()


monthly_sales = df.groupby("sale_month").size()

plt.figure(figsize=(10, 5))

plt.fill_between(
    monthly_sales.index,
    monthly_sales.values,
    alpha=0.4
)

plt.plot(monthly_sales.index, monthly_sales.values)

plt.title("Number of Sales by Month")
plt.xlabel("Month")
plt.ylabel("Number of Sales")
plt.show()


sample = df.sample(500, random_state=42)

plt.figure(figsize=(10, 6))

plt.scatter(
    sample["sqft_living"],
    sample["price"],
    s=sample["bedrooms"] * 15,
    alpha=0.4
)

plt.title("House Price Bubble Plot")
plt.xlabel("Living Area")
plt.ylabel("Price")
plt.show()


plt.figure(figsize=(10, 5))

sns.barplot(
    data=df,
    x="grade",
    y="price",
    errorbar=None
)

plt.title("Average House Price by Grade")
plt.show()


plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="condition",
    y="price"
)

plt.title("House Condition vs Price")
plt.show()


plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="is_renovated",
    y="price",
    errorbar=None
)

plt.title("Renovation Status vs Average Price")
plt.xticks([0, 1], ["Not Renovated", "Renovated"])
plt.show()


questions_results = {
    "Q1 - Average House Price": df["price"].mean(),
    "Q2 - Median House Price": df["price"].median(),
    "Q3 - Average Living Area": df["sqft_living"].mean(),
    "Q4 - Price and Living Area Correlation":
        df["price"].corr(df["sqft_living"]),
    "Q5 - Average Bedrooms": df["bedrooms"].mean(),
    "Q6 - Waterfront Average Price":
        df.groupby("waterfront")["price"].mean().to_dict(),
    "Q7 - Monthly Average Prices":
        df.groupby("sale_month")["price"].mean().to_dict(),
    "Q8 - Grade Average Prices":
        df.groupby("grade")["price"].mean().to_dict(),
    "Q9 - Condition Average Prices":
        df.groupby("condition")["price"].mean().to_dict(),
    "Q10 - Renovation Average Prices":
        df.groupby("is_renovated")["price"].mean().to_dict()
}

for question, answer in questions_results.items():
    print(question, ":", answer)


from sklearn.model_selection import train_test_split

excluded_columns = [
    "price",
    "price_per_sqft",
    "sqft_living15",
    "sqft_lot15"
]

X = df.drop(columns=excluded_columns)
y = df["price"]

X["zipcode"] = X["zipcode"].astype(str)

valid = y.notna() & (y > 0)

X = X.loc[valid].copy()
y = y.loc[valid].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

print("Numerical Features:", numeric_features)
print("Categorical Features:", categorical_features)


from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.base import clone
import time

regression_models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=12,
        random_state=42
    ),

    "AdaBoost": AdaBoostRegressor(
        n_estimators=100,
        learning_rate=0.05,
        random_state=42
    )
}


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


residuals = y_test - predictions

plt.figure(figsize=(9, 5))

sns.scatterplot(
    x=predictions,
    y=residuals,
    alpha=0.4
)

plt.axhline(0, color="red", linestyle="--")

plt.xlabel("Predicted Prices")
plt.ylabel("Residuals")
plt.title("Residual Analysis")
plt.show()


q1, q2 = y_train.quantile([0.33, 0.66])

class_names = ["Low", "Medium", "High"]

y_train_class = pd.cut(
    y_train,
    bins=[-np.inf, q1, q2, np.inf],
    labels=class_names
)

y_test_class = pd.cut(
    y_test,
    bins=[-np.inf, q1, q2, np.inf],
    labels=class_names
)

print("Price Thresholds:", q1, q2)

print("\nTraining Distribution:")
print(y_train_class.value_counts())

print("\nTesting Distribution:")
print(y_test_class.value_counts())


from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

classification_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        random_state=42
    ),

    "AdaBoost": AdaBoostClassifier(
        n_estimators=100,
        learning_rate=0.5,
        random_state=42
    )
}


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


from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

cluster_features = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
    "house_age",
    "total_area"
]

cluster_data = df[cluster_features].copy()

cluster_data = SimpleImputer(
    strategy="median"
).fit_transform(cluster_data)

cluster_scaler = StandardScaler()

X_cluster = cluster_scaler.fit_transform(
    cluster_data
)

rng = np.random.RandomState(42)

sample_indices = rng.choice(
    len(X_cluster),
    size=min(3000, len(X_cluster)),
    replace=False
)

X_cluster_sample = X_cluster[sample_indices]

print("Clustering Data Shape:", X_cluster_sample.shape)


inertias = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    model.fit(X_cluster_sample)

    inertias.append(model.inertia_)

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 11),
    inertias,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.show()


silhouette_scores = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_cluster_sample)

    score = silhouette_score(
        X_cluster_sample,
        labels
    )

    silhouette_scores.append(score)

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 11),
    silhouette_scores,
    marker="o"
)

plt.title("Silhouette Analysis")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.show()

best_k = range(2, 11)[
    np.argmax(silhouette_scores)
]

print("Best K:", best_k)


kmeans_model = KMeans(
    n_clusters=best_k,
    init="k-means++",
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans_model.fit_predict(
    X_cluster_sample
)

print("Silhouette:",
      silhouette_score(X_cluster_sample, kmeans_labels))

print("Davies Bouldin:",
      davies_bouldin_score(X_cluster_sample, kmeans_labels))

print("Calinski Harabasz:",
      calinski_harabasz_score(X_cluster_sample, kmeans_labels))


initialization_results = []

for initialization in ["random", "k-means++"]:

    for seed in range(5):

        model = KMeans(
            n_clusters=best_k,
            init=initialization,
            n_init=10,
            random_state=seed
        )

        labels = model.fit_predict(X_cluster_sample)

        initialization_results.append({
            "Initialization": initialization,
            "Seed": seed,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(
                X_cluster_sample, labels
            )
        })

initialization_df = pd.DataFrame(
    initialization_results
)

display(initialization_df)

display(
    initialization_df.groupby(
        "Initialization"
    )[["Inertia", "Silhouette"]].mean()
)


from scipy.cluster.hierarchy import (
    linkage,
    dendrogram
)

hierarchical_sample = X_cluster_sample[:500]

linked = linkage(
    hierarchical_sample,
    method="ward"
)

plt.figure(figsize=(15, 6))

dendrogram(
    linked,
    truncate_mode="lastp",
    p=30
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Clusters")
plt.ylabel("Distance")
plt.show()


hierarchical_results = []

for method in ["ward", "complete", "average"]:

    model = AgglomerativeClustering(
        n_clusters=best_k,
        linkage=method
    )

    labels = model.fit_predict(
        hierarchical_sample
    )

    hierarchical_results.append({
        "Linkage": method,
        "Silhouette": silhouette_score(
            hierarchical_sample, labels
        ),
        "Davies Bouldin": davies_bouldin_score(
            hierarchical_sample, labels
        ),
        "Calinski Harabasz": calinski_harabasz_score(
            hierarchical_sample, labels
        )
    })

hierarchical_df = pd.DataFrame(
    hierarchical_results
)

display(hierarchical_df)


from sklearn.decomposition import PCA

pca = PCA(n_components=2)

X_pca = pca.fit_transform(
    X_cluster_sample
)

plt.figure(figsize=(10, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    alpha=0.6
)

plt.title("House Clusters Using PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Cluster")
plt.show()

print(
    "Explained Variance:",
    pca.explained_variance_ratio_.sum()
)


cluster_profile_data = df.iloc[
    sample_indices
][cluster_features].copy()

cluster_profile_data["Cluster"] = kmeans_labels

cluster_profiles = cluster_profile_data.groupby(
    "Cluster"
).mean()

display(cluster_profiles)


from sklearn.model_selection import cross_validate, KFold

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", LinearRegression())
])

cv_results = cross_validate(
    cv_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=["r2", "neg_mean_absolute_error"],
    return_train_score=True,
    n_jobs=-1
)

print("Mean CV R2:",
      cv_results["test_r2"].mean())

print("Mean CV MAE:",
      -cv_results["test_neg_mean_absolute_error"].mean())


from sklearn.model_selection import RandomizedSearchCV

tree_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", DecisionTreeRegressor(random_state=42))
])

parameters = {
    "model__max_depth": [5, 8, 10, 12, 15, 20, None],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 5, 10]
}

search = RandomizedSearchCV(
    tree_pipeline,
    parameters,
    n_iter=12,
    cv=5,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1
)

search.fit(X_train, y_train)

print("Best Parameters:")
print(search.best_params_)

print("Best CV RMSE:", -search.best_score_)

tuned_tree = search.best_estimator_

tuned_predictions = tuned_tree.predict(X_test)

print("Test RMSE:",
      np.sqrt(mean_squared_error(y_test, tuned_predictions)))

tuned_cv_rmse = -search.best_score_


comparison = pd.DataFrame({
    "Model": regression_results_df["Model"],
    "RMSE": regression_results_df["RMSE"],
    "R2": regression_results_df["R2"]
})

display(comparison)


plt.figure(figsize=(10, 5))

sns.barplot(
    data=regression_results_df,
    x="Model",
    y="R2"
)

plt.title("Regression Models Comparison")
plt.xticks(rotation=20)
plt.show()

display(regression_results_df)


plt.figure(figsize=(10, 5))

sns.barplot(
    data=classification_results_df,
    x="Model",
    y="F1"
)

plt.title("Classification Models Comparison")
plt.xticks(rotation=20)
plt.show()

display(classification_results_df)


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


clean_X = X_test.copy()

base_pred = best_regressor.predict(clean_X)
base_rmse = float(np.sqrt(mean_squared_error(y_test, base_pred)))
base_mae = float(mean_absolute_error(y_test, base_pred))
base_r2 = float(r2_score(y_test, base_pred))

def corrupt_data(frame, severity, kind):
    out = frame.copy()
    rng = np.random.RandomState(42)
    n = max(1, int(len(out) * severity))
    idx = rng.choice(out.index, n, replace=False)
    numeric_cols = out.select_dtypes(include=np.number).columns.tolist()
    for col in numeric_cols:
        out[col] = out[col].astype(float)
    if kind == "Missing values":
        for col in out.columns:
            out.loc[idx, col] = np.nan
    elif kind == "Noise":
        scale = out[numeric_cols].std().fillna(0.0)
        noise = pd.DataFrame(
            rng.normal(0, 1, size=(n, len(numeric_cols))),
            index=idx,
            columns=numeric_cols,
        )
        out.loc[idx, numeric_cols] = out.loc[idx, numeric_cols] + noise * scale
    elif kind == "Extreme values":
        out.loc[idx, numeric_cols] = out.loc[idx, numeric_cols] * 25
    return out

severities = [0.05, 0.15, 0.30]
attack_kinds = ["Missing values", "Noise", "Extreme values"]

robust_rows = [{
    "Attack": "Clean",
    "Severity": "0%",
    "RMSE": base_rmse,
    "RMSE Degradation %": 0.0,
    "MAE": base_mae,
    "R2": base_r2,
}]

for kind in attack_kinds:
    for severity in severities:
        corrupted = corrupt_data(clean_X, severity, kind)
        corrupted_pred = best_regressor.predict(corrupted)
        corrupted_rmse = float(np.sqrt(mean_squared_error(y_test, corrupted_pred)))
        robust_rows.append({
            "Attack": kind,
            "Severity": f"{int(severity * 100)}%",
            "RMSE": corrupted_rmse,
            "RMSE Degradation %": (corrupted_rmse - base_rmse) / base_rmse * 100,
            "MAE": float(mean_absolute_error(y_test, corrupted_pred)),
            "R2": float(r2_score(y_test, corrupted_pred)),
        })

robustness_df = pd.DataFrame(robust_rows)
display(robustness_df.round(3))

plt.figure(figsize=(10, 5))
for kind in attack_kinds:
    subset = robustness_df[robustness_df["Attack"] == kind]
    plt.plot(subset["Severity"], subset["RMSE Degradation %"], marker="o", label=kind)
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.xlabel("Severity Level")
plt.ylabel("RMSE Degradation (%)")
plt.title("Robustness Under Controlled Input Corruption")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print("Clean RMSE:", round(base_rmse, 2))
print("Worst degradation per attack:")
print(robustness_df.groupby("Attack")["RMSE Degradation %"].max().round(2))


from sklearn.metrics import ConfusionMatrixDisplay

model_classes = list(best_classifier.named_steps["model"].classes_)

class_probabilities = best_classifier.predict_proba(X_test)

class_probabilities = class_probabilities[
    :,
    [model_classes.index(name) for name in class_names]
]
class_labels = np.array(y_test_class)
high_index = list(class_names).index("High")
y_high = (class_labels == "High").astype(int)

threshold_grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

threshold_rows = []
for threshold in threshold_grid:
    threshold_pred = (class_probabilities[:, high_index] >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_high, threshold_pred, labels=[0, 1]).ravel()
    threshold_rows.append({
        "Threshold": threshold,
        "Precision": precision_score(y_high, threshold_pred, zero_division=0),
        "Recall": recall_score(y_high, threshold_pred, zero_division=0),
        "F1": f1_score(y_high, threshold_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    })

threshold_df = pd.DataFrame(threshold_rows)
display(threshold_df.round(3))

plt.figure(figsize=(9, 5))
plt.plot(threshold_df["Threshold"], threshold_df["Precision"], marker="o", label="Precision")
plt.plot(threshold_df["Threshold"], threshold_df["Recall"], marker="o", label="Recall")
plt.plot(threshold_df["Threshold"], threshold_df["F1"], marker="o", label="F1")
plt.xlabel("Decision Threshold (High class)")
plt.ylabel("Score")
plt.title("Dynamic Decision Threshold Analysis")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

best_threshold_row = threshold_df.sort_values("F1", ascending=False).iloc[0]
print("Best Threshold:", best_threshold_row["Threshold"], "| F1:", round(best_threshold_row["F1"], 3))

matrix_pred = (class_probabilities[:, high_index] >= 0.5).astype(int)
ConfusionMatrixDisplay.from_predictions(
    y_high,
    matrix_pred,
    display_labels=["Not High", "High"],
    cmap="Oranges",
)
plt.title("Confusion Matrix at Threshold 0.5")
plt.show()


import sqlite3
import json
import datetime

DB_PATH = "predictions.db"
conn = sqlite3.connect(DB_PATH)
conn.execute(
    "CREATE TABLE IF NOT EXISTS predictions ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT,"
    "created_at TEXT,"
    "source TEXT,"
    "model TEXT,"
    "predicted_price REAL,"
    "category TEXT,"
    "record_json TEXT)"
)
conn.commit()

stored_rows = []
for _, row in X_test.head(5).iterrows():
    record = row.to_dict()
    frame = pd.DataFrame([record])
    stored_rows.append(
        (
            datetime.datetime.now().isoformat(timespec="seconds"),
            "notebook",
            best_regressor_name,
            float(best_regressor.predict(frame)[0]),
            str(best_classifier.predict(frame)[0]),
            json.dumps(record, default=str),
        )
    )

conn.executemany(
    "INSERT INTO predictions (created_at, source, model, predicted_price, category, record_json) VALUES (?,?,?,?,?,?)",
    stored_rows,
)
conn.commit()

history_df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
summary_df = pd.read_sql_query(
    "SELECT category, COUNT(*) AS Count, AVG(predicted_price) AS AvgPrice, "
    "MIN(predicted_price) AS MinPrice, MAX(predicted_price) AS MaxPrice "
    "FROM predictions GROUP BY category",
    conn,
)
conn.close()

display(history_df.head(10))
display(summary_df)
print("Database Records:", len(history_df))


subprocess.run([sys.executable, '-m', 'pip', 'install', "-q", "streamlit"], check=True)


APP_SOURCE = r'''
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
with open("app.py", "w", encoding="utf-8") as f:
    f.write(APP_SOURCE)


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


print("To start the application run:")
print("streamlit run app.py --server.headless true")
print("Then open: http://localhost:8501")
