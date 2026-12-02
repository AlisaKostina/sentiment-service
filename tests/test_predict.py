from src.predict import predict

review = "Отличный товар!"

label, score = predict(review)

print("Тональность:", label)
print("Оценка:",round(score, 2))