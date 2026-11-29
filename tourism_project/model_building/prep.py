
# Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset from repository data folder
df=pd.read_csv('/content/drive/MyDrive/M10_Advanced Machine Learning and MLOps/Project/tourism.csv')

# Remove unnecessary columns
df.drop(["Unnamed: 0", "CustomerID"], axis=1, inplace=True)

# Separate features and target
X = df.drop("ProdTaken", axis=1)

# Target variable
y = df["ProdTaken"]

# Create train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Save train and test datasets
X_train.to_csv("Xtrain.csv", index=False)
X_test.to_csv("Xtest.csv", index=False)

y_train.to_csv("ytrain.csv", index=False)
y_test.to_csv("ytest.csv", index=False)

print("✅ Data preparation completed successfully")

print(f"X_train Shape: {X_train.shape}")
print(f"X_test Shape: {X_test.shape}")
print(f"y_train Shape: {y_train.shape}")
print(f"y_test Shape: {y_test.shape}")

print("\nTarget Distribution in Training Set:")
print(y_train.value_counts())

print("\nTarget Distribution in Testing Set:")
print(y_test.value_counts())
