import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle

df = pd.read_csv("heart.csv")
df = df.dropna()

features = ["age", "sex", "cp", "trestbps", "chol", "thalach", "exang"]
X = df[features]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)

print("Test Accuracy :", accuracy_score(y_test, model.predict(X_test)))
cv = cross_val_score(model, X, y, cv=5, scoring="accuracy")
print(f"CV Accuracy   : {cv.mean():.4f} ± {cv.std():.4f}")
print()
print(classification_report(y_test, model.predict(X_test)))

pickle.dump(model, open("model.pkl", "wb"))
print("Model saved → model.pkl")
