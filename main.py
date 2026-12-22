import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv("mandi_prices.csv")
print(data.head())

data["Price_Category"] = pd.cut(data["modal_price_rs_per_quintal"],
    bins=[0, 2000, 3500, float("inf")],
    labels=["Low", "Medium", "High"])

X = data[["min_price_rs_per_quintal", "max_price_rs_per_quintal", "arrival_quintals"]]
y = data["Price_Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

sns.histplot(y_test.astype(str), color="blue", label="Actual", alpha=0.5)
sns.histplot(y_pred.astype(str), color="orange", label="Predicted", alpha=0.5)
plt.title("Actual vs Predicted Price Categories")
plt.xlabel("Price Category")
plt.ylabel("Frequency")
plt.legend()
plt.show()

