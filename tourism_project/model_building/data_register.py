
# Import required library
import pandas as pd

# Define expected columns
EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
    "PitchSatisfactionScore",
    "ProductPitched",
    "NumberOfFollowups",
    "DurationOfPitch"
]


# Load dataset
df=pd.read_csv('/content/drive/MyDrive/M10_Advanced Machine Learning and MLOps/Project/tourism.csv')


# Check for missing columns
missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)

# Raise error if any expected column is missing
if len(missing_cols) > 0:
    raise ValueError(f"Missing columns: {missing_cols}")

# Print validation success message
print("✅ Dataset validation successful")

# Print dataset shape
print("\nDataset Shape:")
print(df.shape)

# Print column names
print("\nColumns:")
print(df.columns.tolist())

# Print missing values summary
print("\nMissing Values:")
print(df.isnull().sum())

# Print target variable distribution
print("\nTarget Distribution:")
print(df["ProdTaken"].value_counts())

# Print dataset information
print("\nDataset Info:")
print(df.info())
