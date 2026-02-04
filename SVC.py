import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, RocCurveDisplay
from sklearn.svm import SVC
import matplotlib.pyplot as plt


def load_data():
    # Загрузка обучающей, тестовой выборок и шаблона submission
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    submission = pd.read_csv("sample_submission.csv")
    return train, test, submission


def filling_gaps(X, test):
    # Заполнение пропусков медианами по обучающей выборке
    fill_values = {
        'pressure': X['pressure'].median(),
        'maxtemp': X['maxtemp'].median(),
        'temparature': X['temparature'].median(),
        'mintemp': X['mintemp'].median(),
        'dewpoint': X['dewpoint'].median(),
        'humidity': X['humidity'].median(),
        'cloud': X['cloud'].median(),
        'winddirection': X['winddirection'].median(),
        'windspeed': X['windspeed'].median()
    }

    X.fillna(fill_values, inplace=True)
    test.fillna(fill_values, inplace=True)

    return X, test


def get_preprocessor(numeric_features):
    # Масштабирование числовых признаков
    preprocess = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features)
        ]
    )
    # Генерация полиномиальных признаков второй степени
    poly = PolynomialFeatures(degree=2, include_bias=False)
    return preprocess, poly


def build_model():
    return SVC(
        probability=True,  # Для получения вероятностей
        random_state=42,
        kernel='rbf'  # Радиальная базисная функция
    )


def tune_model(pipe, X_train, y_train):

    param_grid = {
        "model__C": np.logspace(-2, 3, 6),  # Параметр регуляризации
        "model__gamma": ['scale', 'auto'],  # Параметр ядра
        "model__kernel": ['rbf', 'linear'],  # Тип ядра
        "model__class_weight": [None, 'balanced']
    }

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_grid,
        n_iter=10,
        scoring="roc_auc",
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )

    search.fit(X_train, y_train)
    return search


def evaluate_model(model, X_val, y_val):
    # Предсказания классов и вероятностей
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    print("Accuracy:", accuracy_score(y_val, y_pred))
    print("ROC AUC:", roc_auc_score(y_val, y_proba))
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))

    RocCurveDisplay.from_predictions(y_val, y_proba)
    plt.show()

    return y_pred, y_proba


def plot_feature_importance_simple(model, numeric_features):
    try:
        # Получение названий полиномиальных признаков
        poly = model.named_steps["poly"]
        feature_names = poly.get_feature_names_out(numeric_features)
        
        # Проверяем, есть ли линейное ядро и коэффициенты
        svm_model = model.named_steps["model"]
        if hasattr(svm_model, 'kernel') and svm_model.kernel == 'linear' and hasattr(svm_model, 'coef_'):
            coefs = svm_model.coef_[0]
            importances = np.abs(coefs)
            
            sorted_idx = np.argsort(importances)
            
            plt.barh(np.array(feature_names)[sorted_idx], importances[sorted_idx])
            plt.title("Feature importance")
            plt.show()
        else:
            print("\nNon-linear kernel")
            
    except Exception as e:
        print(f"\nError in feature importance calculation: {e}")


def make_submission(model, test, submission, numeric_features):
    # Вероятности положительного класса
    test_proba = model.predict_proba(test[numeric_features])[:, 1]

    submission["rainfall"] = (test_proba >= 0.5).astype(int)
    submission["prediction"] = test_proba
    submission.to_csv("submission.csv", index=False)


def main():
    train, test, submission = load_data()

    # Целевая переменная и признаки
    y = train["rainfall"]
    X = train.drop(["rainfall", "day", "sunshine"], axis=1)

    X, test = filling_gaps(X, test)

    numeric_features = [
        'pressure', 'maxtemp', 'temparature', 'mintemp',
        'dewpoint', 'humidity', 'cloud',
        'winddirection', 'windspeed'
    ]

    preprocess, poly = get_preprocessor(numeric_features)
    model = build_model()

    # Конвейер: масштабирование → полиномиальные признаки → модель
    pipe = Pipeline(steps=[
        ('preprocess', preprocess),
        ('poly', poly),
        ('model', model)
    ])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Подбор гиперпараметров и выбор лучшей модели
    search = tune_model(pipe, X_train, y_train)
    best_model = search.best_estimator_
    
    evaluate_model(best_model, X_val, y_val)
    plot_feature_importance_simple(best_model, numeric_features)
    make_submission(best_model, test, submission, numeric_features)


if __name__ == "__main__":
    main()