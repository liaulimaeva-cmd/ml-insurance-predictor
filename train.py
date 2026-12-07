import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


DATA_URL = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"


def load_and_prepare_data(url: str = DATA_URL):
    df = pd.read_csv(url)
    X = df.drop(columns=["charges"])
    y = df["charges"]

    categorical_cols = ["sex", "smoker", "region"]
    numeric_cols = ["age", "bmi", "children"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
        ]
    )
    return X, y, preprocessor


def train_best_model(X, y, preprocessor):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", GradientBoostingRegressor(random_state=42)),
        ]
    )

    param_grid = {
        "model__n_estimators": [100, 150],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [3, 4],
    }

    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"최적 하이퍼파라미터: {search.best_params_}")
    print(f"테스트 데이터 R2 점수(설명력/정확도 지표): {r2:.4f} ({r2 * 100:.2f}%)")
    print(f"테스트 데이터 MAE: {mae:.2f}")

    return best_model, r2


def main():
    X, y, preprocessor = load_and_prepare_data()
    model, r2 = train_best_model(X, y, preprocessor)
    joblib.dump(model, "insurance_model.joblib")
    print("모델이 'insurance_model.joblib' 파일로 저장되었습니다.")


if __name__ == "__main__":
    main()