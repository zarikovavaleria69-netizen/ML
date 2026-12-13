import joblib

model = joblib.load("model/language_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

print("Модель успешно загружена")