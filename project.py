import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("sales.csv", encoding='latin1')

# Show first 5 rows
print(df.head())

# Basic info
print(df.info())

# Missing values
print(df.isnull().sum())

# -----------------------------
# Convert Order Date
# -----------------------------
df['Order Date'] = pd.to_datetime(df['Order Date'])

# -----------------------------
# Sales over time
# -----------------------------
df.groupby('Order Date')['Sales'].sum().plot(figsize=(10,5))

plt.title("Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

# -----------------------------
# Region-wise sales
# -----------------------------
sns.barplot(x='Region', y='Sales', data=df)

plt.title("Sales by Region")
plt.show()

# -----------------------------
# Category-wise sales
# -----------------------------
sns.barplot(x='Category', y='Sales', data=df)

plt.title("Sales by Category")
plt.show()

# -----------------------------
# Profit by category
# -----------------------------
sns.barplot(x='Category', y='Profit', data=df)

plt.title("Profit by Category")
plt.show()

# -----------------------------
# Machine Learning Model
# -----------------------------
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df[['Quantity', 'Discount', 'Profit']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully")