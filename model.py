import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("salary_data.csv")

print("Dataset Preview:")
print(df.head())

X = df[["Experience"]]   # input
y = df["Salary"]         # output

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

plt.scatter(X_test, y_test, color="blue", label="Actual")
plt.plot(X_test, y_pred, color="red", label="Predicted")

plt.title("Actual vs Predicted Salary")
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.legend()
plt.show()

experience = np.array([[5]])
predicted_salary = model.predict(experience)

print("\nPredicted Salary for 5 years experience:", predicted_salary[0])

