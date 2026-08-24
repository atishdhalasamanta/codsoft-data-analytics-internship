import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------------------------
# CUSTOMER ANALYSIS - CODSOFT TASK 4
# --------------------------------------------------

# Create output folder
OUTPUT_DIR = "visualization_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load customer data
df = pd.read_csv("CUSTOMER.csv")

print("\n========== CUSTOMER DATA ==========")
print(df.head())

print("\n========== DATASET INFO ==========")
print(df.info())

print("\n========== BASIC STATISTICS ==========")
print(df.describe())

# --------------------------------------------------
# 1. CUSTOMER SEGMENTATION BY AGE
# --------------------------------------------------

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 29, 49, 100],
    labels=["Young (Under 30)", "Middle Age (30-49)", "Senior (50+)"]
)

print("\n========== AGE GROUP ANALYSIS ==========")
print(df["AgeGroup"].value_counts())

# --------------------------------------------------
# 2. CUSTOMER VALUE SEGMENTATION
# --------------------------------------------------

df["CustomerSegment"] = pd.cut(
    df["TotalSpend"],
    bins=[-1, 999, 1999, float("inf")],
    labels=["Low Value", "Medium Value", "High Value"]
)

print("\n========== CUSTOMER VALUE SEGMENTS ==========")
print(df["CustomerSegment"].value_counts())

# --------------------------------------------------
# 3. MOST VALUABLE CUSTOMERS
# --------------------------------------------------

top_customers = df.sort_values(
    by="TotalSpend",
    ascending=False
).head(10)

print("\n========== TOP 10 MOST VALUABLE CUSTOMERS ==========")
print(
    top_customers[
        ["CustomerID", "Age", "Location", "Purchases", "TotalSpend"]
    ].to_string(index=False)
)

# --------------------------------------------------
# 4. SALES BY AGE GROUP
# --------------------------------------------------

age_spending = df.groupby(
    "AgeGroup",
    observed=True
)["TotalSpend"].sum()

plt.figure(figsize=(9, 6))
age_spending.plot(kind="bar")
plt.title("Total Spending by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Total Spending")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "spending_by_age_group.png"),
    dpi=300
)
plt.close()

# --------------------------------------------------
# 5. CUSTOMERS BY LOCATION
# --------------------------------------------------

location_counts = df["Location"].value_counts()

plt.figure(figsize=(9, 6))
sns.barplot(
    x=location_counts.index,
    y=location_counts.values
)
plt.title("Number of Customers by Location")
plt.xlabel("Location")
plt.ylabel("Number of Customers")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "customers_by_location.png"),
    dpi=300
)
plt.close()

# --------------------------------------------------
# 6. CUSTOMER SEGMENT PIE CHART
# --------------------------------------------------

segment_counts = df["CustomerSegment"].value_counts()

plt.figure(figsize=(8, 8))
plt.pie(
    segment_counts.values,
    labels=segment_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Customer Segment Distribution")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "customer_segments.png"),
    dpi=300
)
plt.close()

# --------------------------------------------------
# 7. SPENDING DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(9, 6))
sns.histplot(
    df["TotalSpend"],
    bins=10,
    kde=True
)
plt.title("Customer Spending Distribution")
plt.xlabel("Total Spending")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "spending_distribution.png"),
    dpi=300
)
plt.close()

# --------------------------------------------------
# 8. AGE VS SPENDING
# --------------------------------------------------

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Age",
    y="TotalSpend",
    hue="CustomerSegment",
    s=80
)
plt.title("Age vs Total Spending")
plt.xlabel("Age")
plt.ylabel("Total Spending")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "age_vs_spending.png"),
    dpi=300
)
plt.close()

# --------------------------------------------------
# 9. LOCATION SPENDING ANALYSIS
# --------------------------------------------------

location_spending = df.groupby("Location")["TotalSpend"].sum().sort_values(
    ascending=False
)

plt.figure(figsize=(9, 6))
location_spending.plot(kind="bar")
plt.title("Total Spending by Location")
plt.xlabel("Location")
plt.ylabel("Total Spending")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "spending_by_location.png"),
    dpi=300
)
plt.close()

# --------------------------------------------------
# 10. SAVE ANALYZED DATA
# --------------------------------------------------

df.to_csv(
    os.path.join(OUTPUT_DIR, "customer_analysis_results.csv"),
    index=False
)

# --------------------------------------------------
# 11. MARKETING INSIGHTS
# --------------------------------------------------

print("\n========== MARKETING INSIGHTS ==========")

highest_age_group = age_spending.idxmax()
highest_location = location_spending.idxmax()
high_value_count = (df["CustomerSegment"] == "High Value").sum()

print(f"1. Highest spending age group: {highest_age_group}")
print(f"2. Highest spending location: {highest_location}")
print(f"3. High-value customers identified: {high_value_count}")

print("\nRecommended Marketing Strategies:")
print("- Offer loyalty rewards to high-value customers.")
print("- Provide personalized discounts to frequent buyers.")
print("- Target high-performing locations with local campaigns.")
print("- Create age-specific product recommendations.")
print("- Re-engage low-value customers with special offers.")

print("\n========================================")
print("TASK 4 ANALYSIS COMPLETED SUCCESSFULLY!")
print(f"Charts and results saved in: {OUTPUT_DIR}")
print("========================================")