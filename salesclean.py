
import pandas as pd
import numpy as np

# 1. Create sample dataset (45 records)

data = {
    "invoice_id": range(1, 46),
    "date": ["2026-11-" + str((i % 15) + 1).zfill(2) for i in range(45)],
    "store": ["Store A", "Store B", "Store C"] * 15,
    "product": ["Rice", "Wheat", "Sugar", "Oil", "Milk"] * 9,
    "quantity": [2, 3, 4, 5, 6] * 9,
    "unit_price": [50, 40, 30, 100, 60] * 9
}

df = pd.DataFrame(data)

# Add some errors intentionally
df.loc[2, "unit_price"] = np.nan
df.loc[4, "product"] = " rice "
df.loc[5, "product"] = "RICE"
df.loc[7, "date"] = "invalid date"

# Add duplicate record
df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

print("Original Data:")
print(df)

# 2. Remove duplicate records
before = len(df)
df = df.drop_duplicates(subset="invoice_id")
print("Duplicates removed:", before - len(df))

# 3. Standardize product and store names
df["product"] = df["product"].str.strip().str.title()
df["store"] = df["store"].str.strip().str.title()

# 4. Convert date into proper date format
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# 5. Handle missing prices using median
df["unit_price"] = pd.to_numeric(
    df["unit_price"], errors="coerce"    #it converts invalid dates into NaT 
)

missing = df["unit_price"].isnull().sum()

df["unit_price"] = df.groupby("product")["unit_price"].transform(
    lambda x: x.fillna(x.median())
)

print("Missing prices filled:", missing)

# 6. Remove invalid dates
df = df.dropna(subset=["date"])

# 7. Calculate revenue
df["revenue"] = df["quantity"] * df["unit_price"]

# 8. Revenue by store
print("\nRevenue by Store:")
print(df.groupby("store")["revenue"].sum())

# 9. Top 3 products by quantity
print("\nTop 3 Products:")
print(df.groupby("product")["quantity"].sum().nlargest(3))

# 10. Best sales day
print("\nBest Sales Day:")
daily_sales = df.groupby("date")["revenue"].sum()
print(daily_sales.idxmax())

# 11. Final cleaned data
print("\nCleaned Dataset:")
print(df)

print("\nTotal Records:", len(df))
print("Total Revenue:", df["revenue"].sum())
