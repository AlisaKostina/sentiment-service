import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/reviews_clean.csv")
X_tr, X_te, y_tr, y_te = train_test_split(
    df["text"], df["label"], test_size=0.2,
    stratify=df["label"], random_state=42)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.1, 1, 10]
}

grid_search = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    cv=5,
    scoring="f1_weighted",
    n_jobs=-1,
    verbose=1
)

#подбираю лучшие параметры на обучающих данных
grid_search.fit(X_tr, y_tr)

#вывожу результаты подбора
print("Лучшие параметры:", grid_search.best_params_)
print("Лучший F1 на кросс-валидации:", grid_search.best_score_)

#получаю лучшую модель
best_model = grid_search.best_estimator_
