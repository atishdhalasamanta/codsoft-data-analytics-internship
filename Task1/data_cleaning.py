# ================================
# Data Cleaning using Pandas
# ================================

# Import required library
import pandas as pd

# Step 1: Load Dataset
df = pd.read_csv("dataset.csv")

# Step 2: Inspect Dataset Structure
print("========== Dataset Information ==========")
df.info()

print("\n========== First 5 Rows ==========")
print(df.head())

print("\n========== Last 5 Rows ==========")
print(df.tail())

print("\n========== Dataset Shape ==========")
print(df.shape)

print("\n========== Column Names ==========")
print(df.columns)

print("\n========== Summary Statistics ==========")
print(df.describe(include="all"))

# Step 3: Identify Missing Values
print("\n========== Missing Values ==========")
print(df.isnull().sum())

# Step 4: Identify Duplicate Records
duplicates = df.duplicated().sum()
print("\n========== Duplicate Records ==========")
print("Number of duplicate rows:", duplicates)

# Step 5: Check Data Types
print("\n========== Data Types ==========")
print(df.dtypes)

# =====================================
# Step 6: Handle Missing Values
# =====================================

# Fill numeric columns with mean
numeric_cols = df.select_dtypes(include=["number"]).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

# Fill text columns with mode
categorical_cols = df.select_dtypes(include=["object", "string"]).columns

for col in categorical_cols:
    if not df[col].mode().empty:
        df[col] = df[col].fillna(df[col].mode()[0])

# =====================================
# Step 7: Remove Duplicate Records
# =====================================

df = df.drop_duplicates()

# =====================================
# Step 8: Remove Extra Spaces
# =====================================

for col in categorical_cols:
    df[col] = df[col].astype(str).str.strip()

# =====================================
# Step 9: Correct Data Types
# =====================================

# Convert date columns
for col in df.columns:
    if "date" in col.lower():
        df[col] = pd.to_datetime(df[col], errors="coerce")

# Convert numeric-looking text columns
for col in df.columns:
    if df[col].dtype == "object":
        try:
            converted = pd.to_numeric(df[col])
            if converted.notna().sum() > 0:
                df[col] = converted
        except:
            pass

# =====================================
# Step 10: Verify Cleaned Dataset
# =====================================

print("\n========== Cleaned Dataset Information ==========")
df.info()

print("\n========== Missing Values After Cleaning ==========")
print(df.isnull().sum())

print("\n========== Duplicate Rows After Cleaning ==========")
print(df.duplicated().sum())

print("\n========== Cleaned Dataset Shape ==========")
print(df.shape)

# =====================================
# Step 11: Save Cleaned Dataset
# =====================================

output_file = "cleaned_dataset.csv"
df.to_csv(output_file, index=False)

print(f"\nCleaned dataset has been saved as '{output_file}'")

# =====================================
# Step 12: Display Cleaned Dataset
# =====================================

print("\n========== Cleaned Dataset Preview ==========")
print(df.head(10))