import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = "tourism_project/data/tourism.csv"

df = pd.read_csv(DATASET_PATH)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ── 1. Drop identifier column (not useful for modelling) ──────────────────────
df.drop(columns=["CustomerID"], inplace=True)

# ── 2. Fix known data quality issue: "Fe Male" → "Female" ────────────────────
df["Gender"] = df["Gender"].replace("Fe Male", "Female")

# ── 3. Impute missing values ──────────────────────────────────────────────────
# Numeric columns: fill with median
numeric_cols_with_nulls = [
    "Age", "DurationOfPitch", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips",
    "NumberOfChildrenVisiting", "MonthlyIncome",
]
for col in numeric_cols_with_nulls:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

# Categorical columns: fill with mode
categorical_cols_with_nulls = ["TypeofContact", "Occupation", "Gender", "MaritalStatus"]
for col in categorical_cols_with_nulls:
    if col in df.columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

print(f"Missing values after imputation: {df.isnull().sum().sum()}")

# ── 4. NOTE: Categorical columns are kept as raw strings ─────────────────────
# TypeofContact, Occupation, Gender, ProductPitched, MaritalStatus, Designation
# are encoded inside train.py via OneHotEncoder (same approach as Session Notebook).
# Encoding here would cause train/serve mismatch.

# ── 5. Split features and target ─────────────────────────────────────────────
TARGET = "ProdTaken"
X = df.drop(columns=[TARGET])
y = df[TARGET]

# stratify=y ensures the class ratio is preserved in both splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 6. Save splits ────────────────────────────────────────────────────────────
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv",  index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv",  index=False)

print("Train/test splits saved.")
print(f"  Train: {Xtrain.shape[0]} rows | Test: {Xtest.shape[0]} rows")
print(f"  Target ratio (train): {ytrain.mean():.1%} purchased")
