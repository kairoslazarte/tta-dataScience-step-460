import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# ─────────────────────────────────────────────
# Load the dataset
# ─────────────────────────────────────────────
# Read the CSV file into a DataFrame so we can work with it
df = pd.read_csv("real_estate.csv")

print("=== Original Dataset ===")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")


# ─────────────────────────────────────────────
# 1. Normalize the houseAge column (Min-Max Normalization)
# ─────────────────────────────────────────────
# Min-Max normalization scales values to a 0–1 range.
# We use sklearn's MinMaxScaler which applies the formula:
# (x - min) / (max - min)
# The scaler expects a 2D array, so we reshape the column,
# then flatten the result back to 1D for storage.
scaler = MinMaxScaler()
normalized_values = scaler.fit_transform(df[["houseAge"]])
df["houseAge"] = normalized_values.flatten()

print("\n=== houseAge after normalization (first 5 rows) ===")
print(df["houseAge"].head())


# ─────────────────────────────────────────────
# 2. Create a new column: houseAgeStandardized
# ─────────────────────────────────────────────
# Copy the normalized houseAge values into a new labeled column
# so the original column name is preserved alongside the new one.
df["houseAgeStandardized"] = df["houseAge"]

print("\n=== houseAgeStandardized column (first 5 rows) ===")
print(df["houseAgeStandardized"].head())


# ─────────────────────────────────────────────
# 3. Drop the numberOfConvenientStores column
# ─────────────────────────────────────────────
# inplace=True makes the change directly on df without
# needing to reassign the variable.
df.drop(columns=["numberOfConvenientStores"], inplace=True)

print("\n=== Columns after dropping numberOfConvenientStores ===")
print(df.columns.tolist())


# ─────────────────────────────────────────────
# 4. Rename 'transaction' column to 'transactionDate'
# ─────────────────────────────────────────────
# rename() takes a dict mapping old name(s) to new name(s).
# inplace=True applies the change directly to df.
df.rename(columns={"transaction": "transactionDate"}, inplace=True)

print("\n=== Columns after renaming ===")
print(df.columns.tolist())


# ─────────────────────────────────────────────
# 5. Use .loc[] to display rows 0 through 10 (inclusive)
# ─────────────────────────────────────────────
# .loc[] is label-based — it includes both endpoints of the slice,
# so loc[0:10] returns rows with index labels 0, 1, 2 ... 10 (11 rows total).
print("\n=== .loc[] — rows 0 to 10 (label-based, inclusive) ===")
print(df.loc[0:10])


# ─────────────────────────────────────────────
# 6. Use .iloc[] to display the first 10 rows
# ─────────────────────────────────────────────
# .iloc[] is position-based and follows Python slicing conventions
# where the stop index is exclusive, so iloc[0:10] returns rows 0–9.
print("\n=== .iloc[] — first 10 rows (position-based, exclusive stop) ===")
print(df.iloc[0:10])


# ─────────────────────────────────────────────
# 7. Find and remove duplicate rows
# ─────────────────────────────────────────────
# duplicated() returns a boolean Series flagging all duplicate rows
# after the first occurrence. drop_duplicates() removes them.
# inplace=True modifies df directly; reset_index ensures
# the index is clean and sequential after removal.
duplicates_found = df.duplicated().sum()
print(f"\n=== Duplicates found: {duplicates_found} ===")

df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"Shape after removing duplicates: {df.shape}")


# ─────────────────────────────────────────────
# 8. Find missing values and fill them with the column mean
# ─────────────────────────────────────────────
# isnull().sum() counts NaN entries per column so we can see
# where gaps exist before filling them. fillna() with the column
# mean is a common imputation strategy that preserves the overall
# distribution without introducing bias from arbitrary values.
print("\n=== Missing values before filling ===")
print(df.isnull().sum())

df.fillna(df.mean(numeric_only=True), inplace=True)

print("\n=== Missing values after filling with mean ===")
print(df.isnull().sum())


# ─────────────────────────────────────────────
# Save the cleaned dataset back to CSV
# ─────────────────────────────────────────────
# index=False prevents pandas from writing the row index
# as an extra column in the output file.
df.to_csv("real_estate.csv", index=False)

print("\n=== Cleaned dataset saved to real_estate.csv ===")
print(f"Final shape: {df.shape}")
print(df.head())
