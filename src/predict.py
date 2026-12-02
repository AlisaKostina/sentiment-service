from pathlib import Path
import joblib


#определяю путь к корневой папке
BASE_DIR = Path(__file__).resolve().parent.parent

#единожды загружаю модель обучения
MODEL_PATH = BASE_DIR / "models" / "sentiment_v1.joblib"
model = joblib.load(MODEL_PATH)


def predict(text):
    """Определяет тональность отзыва и возвращает оценку модели"""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Текст отзыва не должен быть пустым")

    #получаю предсказаный класс
    label = model.predict([text])[0]

    #получаю оценку уверености
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        score = float(max(probabilities))

    else:
        decision = model.decision_function([text])
        score = float(abs(decision[0]))
        score = round(score, 2)

    return label, score
