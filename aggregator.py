from clean_data import *

CATEGORY_COLS = [
    "Category_Ads & Marketing",
    "Category_Bank Fees",
    "Category_Cafes & Drinks",
    "Category_Entertainment",
    "Category_Fast Food",
    "Category_Food Delivery",
    "Category_Fuel",
    "Category_Gaming",
    "Category_Government & Services",
    "Category_Groceries",
    "Category_Healthcare",
    "Category_Miscellaneous",
    "Category_Online Services",
    "Category_Online Shopping",
    "Category_Restaurants",
    "Category_Retail & Shopping",
    "Category_Subscriptions & Software",
    "Category_Transport",
    "Category_Travel",
    "Category_University & Education",
]

def aggregate_weekly(df: pd.DataFrame) -> pd.DataFrame:
      
#- total_spend       : sum of all Funds Out that week
# - txn_count         : number of transactions
#  - week_start        : Monday of that week
#   - category_spend_*  : total spend per category

    # Tag each transaction with its week start (Monday)
    df["week_start"] = df["Date"] - pd.to_timedelta(df["Date"].dt.dayofweek, unit="D")
    df["week_start"] = df["week_start"].dt.normalize()
 
    # Build aggregation dict — sum spend columns, count transactions
    agg_dict = {"Funds Out": "sum", "Date": "count"}
    for col in CATEGORY_COLS:
        if col in df.columns:
            df[f"spend_{col}"] = df[col] * df["Funds Out"]
            agg_dict[f"spend_{col}"] = "sum"
 
    weekly = df.groupby("week_start").agg(agg_dict).reset_index()
    weekly = weekly.rename(columns={"Funds Out": "total_spend", "Date": "txn_count"})
    weekly = weekly.sort_values("week_start").reset_index(drop=True)
 
    # Add calendar features
    weekly["month"]       = weekly["week_start"].dt.month
    weekly["week_of_year"] = weekly["week_start"].dt.isocalendar().week.astype(int)
    weekly["quarter"]     = weekly["week_start"].dt.quarter
 
    print(f"Aggregated into {len(weekly)} weekly rows")
    return weekly