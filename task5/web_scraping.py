import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import os

# ============================================================
# TASK 5 - WEB DATA EXTRACTION & ANALYSIS
# CODSOFT DATA ANALYTICS INTERNSHIP
# ============================================================

BASE_URL = "https://books.toscrape.com/catalogue/page-{}.html"

OUTPUT_DIR = "scraping_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

books = []

print("=" * 60)
print("TASK 5 - WEB DATA EXTRACTION")
print("=" * 60)
print("\nStarting web scraping...\n")

# ============================================================
# 1. SCRAPE DATA FROM WEBSITE
# ============================================================

for page in range(1, 6):

    url = BASE_URL.format(page)

    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0"
            },
            timeout=15
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        page_books = soup.select("article.product_pod")

        for book in page_books:

            # ----------------------------
            # Book title
            # ----------------------------
            title_element = book.select_one("h3 a")

            title = (
                title_element.get("title", "").strip()
                if title_element
                else ""
            )

            # ----------------------------
            # Price
            # ----------------------------
            price_element = book.select_one(".price_color")

            price = (
                price_element.get_text(strip=True)
                if price_element
                else ""
            )

            # ----------------------------
            # Availability
            # ----------------------------
            availability_element = book.select_one(
                ".availability"
            )

            availability = (
                availability_element.get_text(
                    " ",
                    strip=True
                )
                if availability_element
                else ""
            )

            # ----------------------------
            # Rating
            # ----------------------------
            rating_element = book.select_one(
                "p.star-rating"
            )

            rating = None

            if rating_element:

                classes = rating_element.get(
                    "class",
                    []
                )

                rating_mapping = {
                    "One": 1,
                    "Two": 2,
                    "Three": 3,
                    "Four": 4,
                    "Five": 5
                }

                for rating_name, rating_value in rating_mapping.items():

                    if rating_name in classes:

                        rating = rating_value
                        break

            # ----------------------------
            # Save record
            # ----------------------------
            books.append({
                "Title": title,
                "Price": price,
                "Rating": rating,
                "Availability": availability
            })

        print(
            f"Page {page} scraped successfully - "
            f"{len(page_books)} books found"
        )

        time.sleep(1)

    except requests.RequestException as error:

        print(
            f"Error while scraping page {page}: {error}"
        )

# ============================================================
# 2. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(books)

print("\n" + "=" * 60)
print("RAW DATA COLLECTED")
print("=" * 60)

print(f"\nTotal records collected: {len(df)}")

if df.empty:

    print("\nNo data was collected.")
    print("Please check your internet connection.")
    raise SystemExit

# ============================================================
# 3. CLEAN DATA
# ============================================================

print("\nCleaning data...")

# ----------------------------
# Clean title
# ----------------------------

df["Title"] = (
    df["Title"]
    .astype(str)
    .str.strip()
)

# ----------------------------
# Clean price
# ----------------------------

df["Price"] = (
    df["Price"]
    .astype(str)

    # Remove common currency symbols
    .str.replace("£", "", regex=False)
    .str.replace("Â", "", regex=False)
    .str.replace("Ã‚", "", regex=False)

    # Remove extra spaces
    .str.strip()

    # Keep only numbers and decimal point
    .str.replace(
        r"[^0-9.]",
        "",
        regex=True
    )
)

df["Price"] = pd.to_numeric(
    df["Price"],
    errors="coerce"
)

# ----------------------------
# Clean rating
# ----------------------------

df["Rating"] = pd.to_numeric(
    df["Rating"],
    errors="coerce"
)

# ----------------------------
# Clean availability
# ----------------------------

df["Availability"] = (
    df["Availability"]
    .astype(str)
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
    .str.strip()
)

# ============================================================
# 4. HANDLE MISSING VALUES
# ============================================================

print("\nMissing values before cleaning:")

print(
    df.isnull().sum()
)

# Fill missing ratings with median
if df["Rating"].isnull().any():

    df["Rating"] = df["Rating"].fillna(
        df["Rating"].median()
    )

# Remove rows where price is missing
df = df.dropna(
    subset=["Price"]
)

# ============================================================
# 5. REMOVE DUPLICATES
# ============================================================

duplicates = df.duplicated().sum()

print(
    f"\nDuplicate records found: {duplicates}"
)

df = df.drop_duplicates()

# Reset index
df.reset_index(
    drop=True,
    inplace=True
)

# ============================================================
# 6. DATA TYPE CHECK
# ============================================================

df["Price"] = df["Price"].astype(float)
df["Rating"] = df["Rating"].astype(float)

# ============================================================
# 7. DISPLAY CLEAN DATA
# ============================================================

print("\n" + "=" * 60)
print("CLEAN DATA")
print("=" * 60)

print(
    df.head(10).to_string(index=False)
)

# ============================================================
# 8. BASIC STATISTICS
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)

print(
    df[["Price", "Rating"]].describe()
)

# ============================================================
# 9. TOP 10 MOST EXPENSIVE BOOKS
# ============================================================

top_expensive = (
    df.sort_values(
        "Price",
        ascending=False
    )
    .head(10)
)

print("\n" + "=" * 60)
print("TOP 10 MOST EXPENSIVE BOOKS")
print("=" * 60)

print(
    top_expensive[
        ["Title", "Price", "Rating"]
    ].to_string(index=False)
)

# ============================================================
# 10. TOP RATED BOOKS
# ============================================================

top_rated = (
    df.sort_values(
        ["Rating", "Price"],
        ascending=[False, False]
    )
    .head(10)
)

print("\n" + "=" * 60)
print("TOP RATED BOOKS")
print("=" * 60)

print(
    top_rated[
        ["Title", "Price", "Rating"]
    ].to_string(index=False)
)

# ============================================================
# 11. PRICE CATEGORIES
# ============================================================

df["PriceCategory"] = pd.cut(
    df["Price"],
    bins=[
        -1,
        20,
        40,
        60,
        float("inf")
    ],
    labels=[
        "Low Price",
        "Medium Price",
        "High Price",
        "Very High Price"
    ]
)

print("\n" + "=" * 60)
print("PRICE CATEGORY DISTRIBUTION")
print("=" * 60)

print(
    df["PriceCategory"].value_counts()
)

# ============================================================
# 12. EXPORT CLEAN DATA
# ============================================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "scraped_books_cleaned.csv"
)

excel_path = os.path.join(
    OUTPUT_DIR,
    "scraped_books_cleaned.xlsx"
)

df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)

df.to_excel(
    excel_path,
    index=False
)

print("\nCleaned dataset exported:")
print(csv_path)
print(excel_path)

# ============================================================
# 13. CREATE VISUALIZATIONS
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme()

# ============================================================
# CHART 1 - PRICE DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    df["Price"],
    bins=20,
    kde=True
)

plt.title(
    "Distribution of Book Prices",
    fontsize=16
)

plt.xlabel(
    "Price (£)",
    fontsize=12
)

plt.ylabel(
    "Number of Books",
    fontsize=12
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "price_distribution.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# CHART 2 - RATING DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 6))

rating_counts = (
    df["Rating"]
    .value_counts()
    .sort_index()
)

sns.barplot(
    x=rating_counts.index,
    y=rating_counts.values
)

plt.title(
    "Book Rating Distribution",
    fontsize=16
)

plt.xlabel(
    "Rating",
    fontsize=12
)

plt.ylabel(
    "Number of Books",
    fontsize=12
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "rating_distribution.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# CHART 3 - PRICE CATEGORY
# ============================================================

plt.figure(figsize=(9, 6))

price_categories = (
    df["PriceCategory"]
    .value_counts()
)

sns.barplot(
    x=price_categories.index,
    y=price_categories.values
)

plt.title(
    "Books by Price Category",
    fontsize=16
)

plt.xlabel(
    "Price Category",
    fontsize=12
)

plt.ylabel(
    "Number of Books",
    fontsize=12
)

plt.xticks(
    rotation=15
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "price_categories.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# CHART 4 - PRICE VS RATING
# ============================================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Rating",
    y="Price",
    s=80
)

plt.title(
    "Relationship Between Rating and Price",
    fontsize=16
)

plt.xlabel(
    "Rating",
    fontsize=12
)

plt.ylabel(
    "Price (£)",
    fontsize=12
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "price_vs_rating.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# CHART 5 - AVERAGE PRICE BY RATING
# ============================================================

average_price_rating = (
    df.groupby("Rating")["Price"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(9, 6))

sns.lineplot(
    data=average_price_rating,
    x="Rating",
    y="Price",
    marker="o"
)

plt.title(
    "Average Book Price by Rating",
    fontsize=16
)

plt.xlabel(
    "Rating",
    fontsize=12
)

plt.ylabel(
    "Average Price (£)",
    fontsize=12
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "average_price_by_rating.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 14. FINAL INSIGHTS
# ============================================================

average_price = df["Price"].mean()
maximum_price = df["Price"].max()
minimum_price = df["Price"].min()
average_rating = df["Rating"].mean()

most_common_rating = (
    df["Rating"]
    .mode()
    .iloc[0]
)

most_common_price_category = (
    df["PriceCategory"]
    .mode()
    .iloc[0]
)

print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)

print(
    f"\n1. Total books analyzed: {len(df)}"
)

print(
    f"2. Average book price: £{average_price:.2f}"
)

print(
    f"3. Minimum book price: £{minimum_price:.2f}"
)

print(
    f"4. Maximum book price: £{maximum_price:.2f}"
)

print(
    f"5. Average rating: {average_rating:.2f}/5"
)

print(
    f"6. Most common rating: {most_common_rating}/5"
)

print(
    f"7. Most common price category: "
    f"{most_common_price_category}"
)

# ============================================================
# 15. MARKETING / BUSINESS INSIGHTS
# ============================================================

print("\n" + "=" * 60)
print("BUSINESS INSIGHTS")
print("=" * 60)

print(
    "\n• Books can be grouped into price categories "
    "for targeted promotions."
)

print(
    "• Highly rated books can be highlighted as "
    "recommended or popular products."
)

print(
    "• Lower-priced books can be promoted using "
    "discount campaigns and bundle offers."
)

print(
    "• Price-versus-rating analysis can help identify "
    "good-value products."
)

# ============================================================
# COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("TASK 5 COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nGenerated files:")

print("1. scraped_books_cleaned.csv")
print("2. scraped_books_cleaned.xlsx")
print("3. price_distribution.png")
print("4. rating_distribution.png")
print("5. price_categories.png")
print("6. price_vs_rating.png")
print("7. average_price_by_rating.png")

print(
    f"\nAll files are available inside: {OUTPUT_DIR}"
)