import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix

import joblib
df = pd.read_csv("data/languages.csv")
#print(df.head())
#print(df.shape)
#print(df["language"].value_counts())
#print(df.head(10))
#print(df.isnull().sum())
#print(df.duplicated().sum())
#print(df.dtypes)

#print(df[df["language"].isnull()])

X = df["text"]
y = df["language"]

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 4)
)

X_vectorized = vectorizer.fit_transform(X)
#print("Размер исходных данных:", X.shape)
#print("Размер преобразованных данных:", X_vectorized.shape)

#print("\nНайденные признаки:")
#print(vectorizer.get_feature_names_out()[:30])


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)
joblib.dump(model, "model/language_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")
prediction = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, prediction)
print("Точность модели:", accuracy)
text = input("Введите текст: ")

text_tfidf = vectorizer.transform([text])
user_prediction = model.predict(text_tfidf)
print("Определённый язык:", user_prediction[0])
