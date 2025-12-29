import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings('ignore')


# ======================================================
# CLEANING FUNCTIONS
# ======================================================
def clean_data(data):

    data_clean = data.copy()

    # Drop columns with too many missing values
    cols_to_drop = ["PoolQC", "MiscFeature", "Alley", "Fence"]
    data_clean.drop(columns=cols_to_drop, inplace=True, errors='ignore')

    # Categorical variables: NaN = actual absence → "None"
    none_cols = [
        "MasVnrType", "FireplaceQu",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "BsmtQual", "BsmtCond"
    ]
    for col in none_cols:
        if col in data_clean.columns:
            data_clean[col] = data_clean[col].fillna("None")

    # Numeric variables
    if "LotFrontage" in data_clean.columns:
        data_clean["LotFrontage"] = data_clean["LotFrontage"].fillna(data_clean["LotFrontage"].median())
    if "MasVnrArea" in data_clean.columns:
        data_clean["MasVnrArea"] = data_clean["MasVnrArea"].fillna(0)
    if "GarageYrBlt" in data_clean.columns:
        data_clean["GarageYrBlt"] = data_clean["GarageYrBlt"].fillna(0)
    if "Electrical" in data_clean.columns:
        data_clean["Electrical"] = data_clean["Electrical"].fillna(data_clean["Electrical"].mode()[0])

    print("✓ Cleaning completed: no missing values remaining")
    return data_clean


def analyze_missing_values(data):

    missing_count = data.isnull().sum()
    missing_count = missing_count[missing_count > 0].sort_values(ascending=False)

    if len(missing_count) == 0:
        print("\n✓ No missing values detected")
        return

    missing_percent = (missing_count / len(data)) * 100
    missing_table = pd.DataFrame({
        "Missing Count": missing_count,
        "Percentage (%)": missing_percent
    })

    print("\n" + "=" * 80)
    print("MISSING VALUES".center(80))
    print("=" * 80)
    print(missing_table)

    # Visualization
    plt.figure(figsize=(12, 5))
    missing_percent.sort_values(ascending=False).plot(kind="bar", color='coral')
    plt.title("Percentage of Missing Values by Variable", fontsize=14, fontweight='bold')
    plt.ylabel("Percentage (%)")
    plt.xlabel("Variables")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


def analyze_correlations(data):

    num_data = data.select_dtypes(include=np.number)
    corr_matrix = num_data.corr()
    corr_target = corr_matrix["SalePrice"].sort_values(ascending=False)

    print("\n" + "=" * 80)
    print("TOP 10 CORRELATIONS WITH SALEPRICE".center(80))
    print("=" * 80)
    print(corr_target.head(10))

    return corr_target


# ======================================================
# ITERATION 1 - ALL VARIABLES
# ======================================================
def iteration_1_full_features(data_clean):

    print("\n" + "=" * 80)
    print("ITERATION 1 - FULL SET OF VARIABLES".center(80))
    print("=" * 80)

    X = data_clean.drop("SalePrice", axis=1)
    y = data_clean["SalePrice"]

    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.001, max_iter=10000),
        "KNN Regression": KNeighborsRegressor(n_neighbors=5),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    }

    results = []

    for model_name, model in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        results.append({"Model": model_name, "RMSE": rmse})
        print(f"✓ {model_name:25s} RMSE: {rmse:>10,.2f}")

    return pd.DataFrame(results)


# ======================================================
# ITERATION 2 - FEATURE SELECTION
# ======================================================
def select_important_features(data, corr_target, top_n=15):

    top_numeric = corr_target.head(top_n + 1).index.tolist()

    important_cat_cols = [
        "Neighborhood", "ExterQual", "KitchenQual",
        "BsmtQual", "GarageType", "GarageFinish"
    ]

    selected_cols = list(set(top_numeric) | set(important_cat_cols))
    selected_cols = [col for col in selected_cols if col in data.columns]

    if "SalePrice" not in selected_cols:
        selected_cols.append("SalePrice")

    data_selected = data[selected_cols].copy()

    print(f"\n✓ Number of selected features: {len(selected_cols) - 1}")

    return data_selected, selected_cols


def iteration_2_selected_features(data_clean, corr_target):


    print("\n" + "=" * 80)
    print("ITERATION 2 - SELECTION OF IMPORTANT FEATURES".center(80))
    print("=" * 80)

    data_selected, selected_cols = select_important_features(data_clean, corr_target)

    X = data_selected.drop("SalePrice", axis=1)
    y = data_selected["SalePrice"]

    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.001, max_iter=10000),
        "KNN Regression": KNeighborsRegressor(n_neighbors=5),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    }

    results = []

    for model_name, model in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        results.append({"Model": model_name, "RMSE": rmse})
        print(f"✓ {model_name:25s} RMSE: {rmse:>10,.2f}")

    return pd.DataFrame(results)


# ======================================================
# ITERATION 3 - PCA
# ======================================================
def plot_pca_variance(pca):

    variance_cumsum = np.cumsum(pca.explained_variance_ratio_)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(range(1, len(pca.explained_variance_ratio_) + 1),
            pca.explained_variance_ratio_,
            color='steelblue', alpha=0.7)
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Explained Variance')
    ax1.set_title('Explained Variance by Component')
    ax1.grid(axis='y', alpha=0.3)

    ax2.plot(range(1, len(variance_cumsum) + 1),
             variance_cumsum,
             marker='o',
             color='coral',
             linewidth=2)
    ax2.axhline(y=0.95, color='red', linestyle='--', label='95% variance')
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Explained Variance')
    ax2.set_title('Cumulative Explained Variance')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    n_components_95 = np.argmax(variance_cumsum >= 0.95) + 1
    print(f"\n✓ Number of components for 95% variance: {n_components_95}")


def iteration_3_pca(data_clean):

    print("\n" + "=" * 80)
    print("ITERATION 3 - DIMENSIONALITY REDUCTION (PCA)".center(80))
    print("=" * 80)

    X = data_clean.drop("SalePrice", axis=1)
    y = data_clean["SalePrice"]

    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    n_components = 50
    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train_transformed)
    X_test_pca = pca.transform(X_test_transformed)

    print(f"\n✓ Original dimension: {X_train_transformed.shape[1]}")
    print(f"✓ Dimension after PCA: {X_train_pca.shape[1]}")

    plot_pca_variance(pca)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.001, max_iter=10000),
        "KNN Regression": KNeighborsRegressor(n_neighbors=5),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    }

    results = []

    for model_name, model in models.items():
        model.fit(X_train_pca, y_train)
        y_pred = model.predict(X_test_pca)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        results.append({"Model": model_name, "RMSE": rmse})
        print(f"✓ {model_name:25s} RMSE: {rmse:>10,.2f}")

    return pd.DataFrame(results)


# ======================================================
# ITERATION COMPARISON
# ======================================================
def compare_iterations(results_iter1, results_iter2, results_iter3):

    print("\n" + "=" * 80)
    print("GLOBAL COMPARISON OF THE 3 ITERATIONS".center(80))
    print("=" * 80)

    comparison = results_iter1.copy()
    comparison.rename(columns={"RMSE": "Iteration 1 (All)"}, inplace=True)
    comparison["Iteration 2 (Selection)"] = results_iter2["RMSE"].values
    comparison["Iteration 3 (PCA)"] = results_iter3["RMSE"].values

    comparison["Δ Iter2 vs Iter1"] = comparison["Iteration 2 (Selection)"] - comparison["Iteration 1 (All)"]
    comparison["Δ Iter3 vs Iter1"] = comparison["Iteration 3 (PCA)"] - comparison["Iteration 1 (All)"]

    print("\n" + comparison.to_string(index=False))

    print("\n" + "-" * 80)
    print("🏆 BEST MODELS BY ITERATION:")
    print("-" * 80)

    best_iter1_idx = comparison["Iteration 1 (All)"].idxmin()
    best_iter2_idx = comparison["Iteration 2 (Selection)"].idxmin()
    best_iter3_idx = comparison["Iteration 3 (PCA)"].idxmin()

    print(
        f"Iteration 1: {comparison.loc[best_iter1_idx, 'Model']:25s} → RMSE: {comparison.loc[best_iter1_idx, 'Iteration 1 (All)']:,.2f}")
    print(
        f"Iteration 2: {comparison.loc[best_iter2_idx, 'Model']:25s} → RMSE: {comparison.loc[best_iter2_idx, 'Iteration 2 (Selection)']:,.2f}")
    print(
        f"Iteration 3: {comparison.loc[best_iter3_idx, 'Model']:25s} → RMSE: {comparison.loc[best_iter3_idx, 'Iteration 3 (PCA)']:,.2f}")

    plot_comparison(comparison)

    return comparison


def plot_comparison(comparison):

    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(comparison))
    width = 0.25

    ax.bar(x - width, comparison["Iteration 1 (All)"], width, label='Iteration 1 (All)', color='steelblue',
           alpha=0.8)
    ax.bar(x, comparison["Iteration 2 (Selection)"], width, label='Iteration 2 (Selection)', color='coral', alpha=0.8)
    ax.bar(x + width, comparison["Iteration 3 (PCA)"], width, label='Iteration 3 (PCA)', color='lightgreen', alpha=0.8)

    ax.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax.set_ylabel('RMSE', fontsize=12, fontweight='bold')
    ax.set_title('Performance Comparison (RMSE) - 3 Iterations', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(comparison["Model"], rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()


# ======================================================
# TRAINING AND SAVING FINAL MODEL
# ======================================================
def train_and_save_final_model(data_clean, corr_target):

    print("\n" + "=" * 80)
    print("🚀 TRAINING FINAL MODEL (RANDOM FOREST - ITERATION 2)".center(80))
    print("=" * 80)

    # Feature selection
    data_selected, selected_features = select_important_features(data_clean, corr_target)

    X = data_selected.drop("SalePrice", axis=1)
    y = data_selected["SalePrice"]

    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Final pipeline
    final_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("\n🌲 Training in progress...")
    final_pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred_train = final_pipeline.predict(X_train)
    y_pred_test = final_pipeline.predict(X_test)

    rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)

    print("\n" + "=" * 80)
    print("📊 FINAL MODEL PERFORMANCE".center(80))
    print("=" * 80)
    print(f"\n{'Metric':<20} {'Train':>15} {'Test':>15}")
    print("-" * 52)
    print(f"{'RMSE':<20} {rmse_train:>15,.2f} {rmse_test:>15,.2f}")
    print(f"{'R² Score':<20} {r2_train:>15.4f} {r2_test:>15.4f}")

    # Saving
    print("\n💾 Saving model...")
    joblib.dump(final_pipeline, "model_final_random_forest.pkl")

    metadata = {
        "selected_features": selected_features,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "rmse_test": rmse_test,
        "r2_test": r2_test
    }
    joblib.dump(metadata, "model_metadata.pkl")

    print("✅ Model saved: model_final_random_forest.pkl")
    print("✅ Metadata saved: model_metadata.pkl")

    return final_pipeline, metadata


# ======================================================
# PREDICTION FUNCTION
# ======================================================
def predict_house_price(model, metadata, house_data):

    input_df = pd.DataFrame([house_data])

    # Add missing columns
    for col in metadata['selected_features']:
        if col not in input_df.columns and col != 'SalePrice':
            if col in metadata['numeric_features']:
                input_df[col] = 0
            else:
                input_df[col] = "None"

    # Reorganize columns
    feature_order = [col for col in metadata['selected_features'] if col != 'SalePrice']
    input_df = input_df[feature_order]

    # Prediction
    prediction = model.predict(input_df)[0]

    return prediction