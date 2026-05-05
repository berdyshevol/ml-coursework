from datasets import load_dataset

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

dataset = load_dataset("scikit-learn/auto-mpg")

train_data = dataset["train"]
df = pd.DataFrame(train_data.to_dict())
data_dict = train_data.to_dict()

# Weight vs MPG
X = df[["weight"]]
y = df["mpg"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print(f"Coefficient: {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")
print(f"R² Score: {model.score(X_test, y_test):.4f}")

plt.scatter(X, y, alpha=0.5, label="Data")
# plt.plot(X, model.predict(X), color="red", label="Regression Line")
plt.xlabel("Weight")
plt.ylabel("MPG")
plt.title("Weight vs MPG")
plt.legend()
plt.tight_layout()
plt.savefig("weight_vs_mpg.png", dpi=150)
# plt.show()

x = []
num_rows = len(df)
for i in range(num_rows):
    row = [
        data_dict['cylinders'][i],
        data_dict['displacement'][i],
        int(data_dict['horsepower'][i] if data_dict['horsepower'][i] != "?" else 0),
        data_dict['weight'][i],
        data_dict['acceleration'][i],
        data_dict['model year'][i],
    ]
    x.append(row)
    # print(f"Row {i}: {row}")

x_train, x_test, y_train, y_test = train_test_split(
    x, y, random_state=42)

model.fit(X=x_train, y=y_train)

predicted = model.predict(X=x_test)

plt.figure(figsize=(6, 6))
plt.scatter(y_test, predicted, alpha=0.4)
plt.title("Actual vs Predicted MPG")
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.tight_layout()
plt.show()

print("\nSample Predictions:")
for i in range(10):
    print(f"Actual: {y_test.iloc[i]:.2f}, Predicted: {predicted[i]:.2f}")