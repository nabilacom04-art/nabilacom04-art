
import pandas as pd
import numpy as np
import os


# ==========================================
# CASE STUDY 113: SALESCLEAN
# Cleaning Retail Sales Data with Pandas
# ==========================================


def create_sample_dataset():
    """Create a sample sales dataset containing 45+ records and defects."""

    data = []

    products = ["Rice", "Wheat", "Sugar", "Oil", "Milk"]
    stores = ["Store A", "Store B", "Store C"]

    for i in range(1, 46):
        data.append({
            "invoice_id": i,
            "date": f"{(i % 28) + 1:02d}-11-2026",
            "store": stores[i % 3],
            "product": products[i % 5],
            "quantity": (i % 10) + 1,
            "unit_price": [50, 40, 45, 120, 30][i % 5]
        })

    df = pd.DataFrame(data)

    # Introduce deliberate data-quality problems
    df.loc[2, "product"] = " rice "
    df.loc[5, "product"] = "RICE"
    df.loc[8, "unit_price"] = np.nan
    df.loc[12, "unit_price"] = np.nan
    df.loc[15, "date"] = "invalid date"
    df.loc[20, "quantity"] = np.nan

    # Add duplicate invoice rows
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

    return df


# ==========================================
# TASK 1: DATA CLEANING
# ==========================================

def clean_sales_data(df):
    """Clean sales data and record the number of affected rows."""

    df = df.copy()
    cleaning_report = []

    original_rows = len(df)

    # Step 1: Remove duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    cleaning_report.append(
        ("Duplicate rows removed", before - len(df))
    )

    # Step 2: Standardise product names
    df["product"] = (
        df["product"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    cleaning_report.append(
        ("Product names standardised", len(df))
    )

    # Step 3: Convert dates into datetime format
    before = len(df)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
        dayfirst=True
    )

    invalid_dates = df["date"].isna().sum()

    df = df.dropna(subset=["date"])

    cleaning_report.append(
        ("Invalid dates removed", invalid_dates)
    )

    # Step 4: Convert numerical columns
    df["quantity"] = pd.to_numeric(
        df["quantity"], errors="coerce"
    )

    df["unit_price"] = pd.to_numeric(
        df["unit_price"], errors="coerce"
    )

    # Step 5: Remove invalid quantities and prices
    before = len(df)

    df = df[
        (df["quantity"].notna()) &
        (df["quantity"] > 0) &
        (df["unit_price"].isna() | (df["unit_price"] > 0))
    ].copy()

    cleaning_report.append(
        ("Invalid quantity rows removed", before - len(df))
    )

    # Step 6: Fill missing prices using product median
    missing_before = df["unit_price"].isna().sum()

    if missing_before > 0:

        df["unit_price"] = df.groupby(
            "product"
        )["unit_price"].transform(
            lambda x: x.fillna(x.median())
        )

        # Fallback if a product has no available median
        global_median = df["unit_price"].median()

        df["unit_price"] = df["unit_price"].fillna(
            global_median
        )

    # Remove rows if no usable price exists
    before = len(df)
    df = df.dropna(subset=["unit_price"])

    cleaning_report.append(
        ("Missing prices filled", missing_before)
    )

    cleaning_report.append(
        ("Rows removed due to unavailable prices", before - len(df))
    )

    # Step 7: Calculate revenue
    df["revenue"] = df["quantity"] * df["unit_price"]

    print("\n========== CLEANING REPORT ==========")

    for step, count in cleaning_report:
        print(f"{step}: {count}")

    print("Original rows:", original_rows)
    print("Final rows:", len(df))
    print("Total rows removed:", original_rows - len(df))

    return df


# ==========================================
# TASK 2: GROUPING AND AGGREGATION
# ==========================================

def perform_analysis(df):
    """Answer business questions using groupby and aggregation."""

    print("\n========== REVENUE BY STORE ==========")

    revenue_by_store = (
        df.groupby("store")
        .agg(
            total_quantity=("quantity", "sum"),
            total_revenue=("revenue", "sum")
        )
        .sort_values("total_revenue", ascending=False)
    )

    print(revenue_by_store)

    print("\n========== TOP 3 PRODUCTS BY QUANTITY ==========")

    top_products = (
        df.groupby("product")
        .agg(
            total_quantity=("quantity", "sum")
        )
        .sort_values("total_quantity", ascending=False)
        .head(3)
    )

    print(top_products)

    print("\n========== BEST SALES DAY ==========")

    daily_sales = (
        df.groupby("date")
        .agg(
            total_revenue=("revenue", "sum"),
            total_quantity=("quantity", "sum")
        )
        .sort_values("total_revenue", ascending=False)
    )

    print(daily_sales.head(1))

    return revenue_by_store, top_products, daily_sales


# ==========================================
# TASK 3: TESTING
# ==========================================

def run_tests():

    print("\n========== TESTING ==========")

    # TEST 1: Typical input
    typical = pd.DataFrame({
        "invoice_id": [1, 2, 3],
        "date": ["01-11-2026", "02-11-2026", "03-11-2026"],
        "store": ["Store A", "Store B", "Store A"],
        "product": ["Rice", "Wheat", "Sugar"],
        "quantity": [5, 10, 3],
        "unit_price": [50, 40, 45]
    })

    result = clean_sales_data(typical)

    assert len(result) == 3
    assert result["revenue"].notna().all()

    print("Typical test: PASSED")

    # TEST 2: Boundary input
    boundary = pd.DataFrame({
        "invoice_id": [1],
        "date": ["01-11-2026"],
        "store": ["Store A"],
        "product": ["Rice"],
        "quantity": [1],
        "unit_price": [50]
    })

    result = clean_sales_data(boundary)

    assert len(result) == 1
    assert result.iloc[0]["revenue"] == 50

    print("Boundary test: PASSED")

    # TEST 3: Invalid input
    invalid = pd.DataFrame({
        "invoice_id": [1],
        "date": ["wrong-date"],
        "store": ["Store A"],
        "product": ["Rice"],
        "quantity": [5],
        "unit_price": [50]
    })

    result = clean_sales_data(invalid)

    assert len(result) == 0

    print("Invalid test: PASSED")


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("====================================")
    print("       SALESCLEAN PROJECT")
    print("====================================")

    # Create sample data if CSV does not exist
    if not os.path.exists("sales_data.csv"):

        raw_data = create_sample_dataset()
        raw_data.to_csv("sales_data.csv", index=False)

        print("\nSample dataset created successfully.")

    else:
        raw_data = pd.read_csv("sales_data.csv")

    print("\nOriginal Dataset:")
    print(raw_data.head())

    # Clean dataset
    cleaned_data = clean_sales_data(raw_data)

    # Save cleaned data
    cleaned_data.to_csv(
        "cleaned_sales_data.csv",
        index=False
    )

    print("\nCleaned Dataset:")
    print(cleaned_data.head())

    # Perform business analysis
    perform_analysis(cleaned_data)

    # Save tests
    run_tests()

    print("\n====================================")
    print("PROJECT EXECUTED SUCCESSFULLY")
    print("====================================")


if __name__ == "__main__":
    main()
