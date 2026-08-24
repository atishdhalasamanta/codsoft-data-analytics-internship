# ============================================================
# Task 2 - Exploratory Data Analysis (EDA)
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

INPUT_FILE = "cleaned_dataset.csv"
OUTPUT_DIR = "eda_output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Helper Functions
# ============================================================

def save_text(filename, content):
    """Save text content to a file."""
    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", encoding="utf-8") as file:
        file.write(content)

    return path


def format_number(value):
    """Format numbers for readable reports."""
    if pd.isna(value):
        return "N/A"

    if isinstance(value, (int, np.integer)):
        return f"{value:,}"

    if isinstance(value, (float, np.floating)):
        return f"{value:,.2f}"

    return str(value)


# ============================================================
# Step 1 - Load Dataset
# ============================================================

if not os.path.exists(INPUT_FILE):
    print(f"ERROR: '{INPUT_FILE}' was not found.")
    print("Make sure cleaned_dataset.csv is inside the Task2 folder.")
    raise SystemExit

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset loaded successfully!")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")


# ============================================================
# Step 2 - Basic Dataset Information
# ============================================================

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nFirst 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nDataset Shape:")
print(df.shape)


# ============================================================
# Step 3 - Missing Values
# ============================================================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

missing_values = df.isnull().sum()

print(missing_values)

total_missing = int(missing_values.sum())

if total_missing == 0:
    print("\nNo missing values found.")
else:
    print(f"\nTotal missing values: {total_missing}")


# ============================================================
# Step 4 - Duplicate Records
# ============================================================

duplicates = int(df.duplicated().sum())

print("\n" + "=" * 60)
print("DUPLICATE RECORDS")
print("=" * 60)

print(f"Duplicate rows: {duplicates}")


# ============================================================
# Step 5 - Descriptive Statistics
# ============================================================

print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
categorical_columns = df.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

if numeric_columns:
    descriptive_stats = df[numeric_columns].describe().T

    print("\nNumerical Statistics:")
    print(descriptive_stats)
else:
    descriptive_stats = pd.DataFrame()
    print("\nNo numerical columns found.")


# ============================================================
# Step 6 - Categorical Statistics
# ============================================================

print("\n" + "=" * 60)
print("CATEGORICAL VARIABLES")
print("=" * 60)

for column in categorical_columns:
    print(f"\n--- {column} ---")
    print(f"Unique values: {df[column].nunique()}")

    print("Most common values:")
    print(df[column].value_counts().head(10))


# ============================================================
# Step 7 - Save Summary Statistics
# ============================================================

if not descriptive_stats.empty:
    summary_file = os.path.join(
        OUTPUT_DIR,
        "summary_statistics.csv"
    )

    descriptive_stats.to_csv(summary_file)

    print(
        f"\nSummary statistics saved to: {summary_file}"
    )


# ============================================================
# Step 8 - Distribution Charts
# ============================================================

print("\n" + "=" * 60)
print("CREATING DISTRIBUTION CHARTS")
print("=" * 60)

for column in numeric_columns:

    plt.figure(figsize=(8, 5))

    plt.hist(
        df[column].dropna(),
        bins=10,
        edgecolor="black"
    )

    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()

    filename = f"{column.lower()}_distribution.png"

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=150
    )

    plt.close()

    print(f"Created: {filename}")


# ============================================================
# Step 9 - Boxplots for Outlier Detection
# ============================================================

print("\n" + "=" * 60)
print("CREATING BOXPLOTS")
print("=" * 60)

for column in numeric_columns:

    plt.figure(figsize=(8, 5))

    plt.boxplot(
        df[column].dropna(),
        vert=True
    )

    plt.title(f"Boxplot of {column}")
    plt.ylabel(column)
    plt.tight_layout()

    filename = f"{column.lower()}_boxplot.png"

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=150
    )

    plt.close()

    print(f"Created: {filename}")


# ============================================================
# Step 10 - Outlier Detection Using IQR
# ============================================================

print("\n" + "=" * 60)
print("OUTLIER DETECTION")
print("=" * 60)

outlier_rows = []

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    mask = (
        (df[column] < lower_bound)
        | (df[column] > upper_bound)
    )

    column_outliers = df.loc[mask].copy()

    print(f"\nColumn: {column}")
    print(f"Q1: {format_number(Q1)}")
    print(f"Q3: {format_number(Q3)}")
    print(f"IQR: {format_number(IQR)}")
    print(f"Lower Bound: {format_number(lower_bound)}")
    print(f"Upper Bound: {format_number(upper_bound)}")
    print(f"Outliers Found: {len(column_outliers)}")

    for index in column_outliers.index:

        row = df.loc[index].to_dict()

        row["outlier_column"] = column
        row["outlier_value"] = df.loc[index, column]

        outlier_rows.append(row)


# Save outliers

if outlier_rows:

    outliers_df = pd.DataFrame(outlier_rows)

    outlier_file = os.path.join(
        OUTPUT_DIR,
        "outliers.csv"
    )

    outliers_df.to_csv(
        outlier_file,
        index=False
    )

    print(f"\nOutliers saved to: {outlier_file}")

else:

    print("\nNo statistical outliers detected.")

    outliers_df = pd.DataFrame()


# ============================================================
# Step 11 - Correlation Analysis
# ============================================================

print("\n" + "=" * 60)
print("CORRELATION ANALYSIS")
print("=" * 60)

if len(numeric_columns) >= 2:

    correlation = df[numeric_columns].corr()

    print(correlation)

    correlation_file = os.path.join(
        OUTPUT_DIR,
        "correlation_matrix.csv"
    )

    correlation.to_csv(correlation_file)

    # Correlation heatmap
    plt.figure(figsize=(7, 5))

    plt.imshow(
        correlation,
        interpolation="nearest",
        aspect="auto"
    )

    plt.colorbar()

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Correlation Matrix")

    # Add values
    for i in range(len(correlation.columns)):
        for j in range(len(correlation.columns)):
            value = correlation.iloc[i, j]

            plt.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center"
            )

    plt.tight_layout()

    correlation_chart = os.path.join(
        OUTPUT_DIR,
        "correlation_matrix.png"
    )

    plt.savefig(
        correlation_chart,
        dpi=150
    )

    plt.close()

    print("\nCorrelation chart created.")

else:

    correlation = pd.DataFrame()

    print(
        "Not enough numerical variables "
        "for correlation analysis."
    )


# ============================================================
# Step 12 - Age vs Salary Relationship
# ============================================================

if "Age" in df.columns and "Salary" in df.columns:

    print("\n" + "=" * 60)
    print("AGE VS SALARY RELATIONSHIP")
    print("=" * 60)

    age_salary_corr = df["Age"].corr(df["Salary"])

    print(
        f"Correlation between Age and Salary: "
        f"{age_salary_corr:.2f}"
    )

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["Age"],
        df["Salary"],
        alpha=0.8
    )

    plt.title("Age vs Salary")
    plt.xlabel("Age")
    plt.ylabel("Salary")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "age_vs_salary.png"
        ),
        dpi=150
    )

    plt.close()

    print("Created: age_vs_salary.png")


# ============================================================
# Step 13 - Business Insights
# ============================================================

print("\n" + "=" * 60)
print("BUSINESS INSIGHTS")
print("=" * 60)

insights = []

insights.append(
    f"The dataset contains {len(df)} records "
    f"and {len(df.columns)} variables."
)

# Age analysis
if "Age" in df.columns:

    average_age = df["Age"].mean()
    minimum_age = df["Age"].min()
    maximum_age = df["Age"].max()

    insights.append(
        f"The average age is {average_age:.2f} years, "
        f"with ages ranging from {minimum_age:.0f} "
        f"to {maximum_age:.0f} years."
    )


# Salary analysis
if "Salary" in df.columns:

    average_salary = df["Salary"].mean()
    minimum_salary = df["Salary"].min()
    maximum_salary = df["Salary"].max()

    highest_salary_index = df["Salary"].idxmax()
    lowest_salary_index = df["Salary"].idxmin()

    highest_salary_person = df.loc[
        highest_salary_index,
        "Name"
    ] if "Name" in df.columns else "Unknown"

    lowest_salary_person = df.loc[
        lowest_salary_index,
        "Name"
    ] if "Name" in df.columns else "Unknown"

    insights.append(
        f"The average salary is "
        f"{average_salary:,.2f}."
    )

    insights.append(
        f"The salary range is "
        f"{minimum_salary:,.2f} to "
        f"{maximum_salary:,.2f}."
    )

    insights.append(
        f"The highest salary belongs to "
        f"{highest_salary_person} "
        f"({maximum_salary:,.2f})."
    )

    insights.append(
        f"The lowest salary belongs to "
        f"{lowest_salary_person} "
        f"({minimum_salary:,.2f})."
    )


# City analysis
if "City" in df.columns:

    city_counts = df["City"].value_counts()

    if not city_counts.empty:

        most_common_city = city_counts.idxmax()
        most_common_city_count = city_counts.max()

        insights.append(
            f"The most represented city is "
            f"{most_common_city}, with "
            f"{most_common_city_count} record(s)."
        )


# Correlation insight
if (
    "Age" in df.columns
    and "Salary" in df.columns
):

    if not pd.isna(age_salary_corr):

        if age_salary_corr >= 0.7:

            relationship = "a strong positive"

        elif age_salary_corr >= 0.3:

            relationship = "a moderate positive"

        elif age_salary_corr <= -0.7:

            relationship = "a strong negative"

        elif age_salary_corr <= -0.3:

            relationship = "a moderate negative"

        else:

            relationship = "a weak or limited"

        insights.append(
            f"The analysis indicates {relationship} "
            f"relationship between age and salary "
            f"(correlation = {age_salary_corr:.2f})."
        )


# Missing data insight
if total_missing == 0:

    insights.append(
        "There are no missing values in the dataset."
    )

else:

    insights.append(
        f"The dataset contains {total_missing} "
        f"missing values."
    )


# Duplicate insight
if duplicates == 0:

    insights.append(
        "No duplicate records were found."
    )

else:

    insights.append(
        f"{duplicates} duplicate records were detected."
    )


for i, insight in enumerate(insights, 1):

    print(f"{i}. {insight}")


# ============================================================
# Step 14 - Business Questions
# ============================================================

print("\n" + "=" * 60)
print("KEY BUSINESS QUESTIONS")
print("=" * 60)

business_questions = []


if "Salary" in df.columns:

    business_questions.append(
        f"1. What is the average salary?\n"
        f"   Answer: {df['Salary'].mean():,.2f}"
    )

    business_questions.append(
        f"2. What is the highest salary?\n"
        f"   Answer: {df['Salary'].max():,.2f}"
    )

    business_questions.append(
        f"3. What is the lowest salary?\n"
        f"   Answer: {df['Salary'].min():,.2f}"
    )


if "Age" in df.columns:

    business_questions.append(
        f"4. What is the average age?\n"
        f"   Answer: {df['Age'].mean():.2f} years"
    )


if (
    "Age" in df.columns
    and "Salary" in df.columns
):

    business_questions.append(
        f"5. Is there a relationship between age "
        f"and salary?\n"
        f"   Answer: Correlation = "
        f"{age_salary_corr:.2f}"
    )


for question in business_questions:

    print("\n" + question)


# ============================================================
# Step 15 - Generate Report
# ============================================================

print("\n" + "=" * 60)
print("GENERATING REPORT")
print("=" * 60)

report = []

report.append(
    "============================================================\n"
    "EXPLORATORY DATA ANALYSIS REPORT\n"
    "============================================================\n"
)

report.append(
    "\n1. OBJECTIVE\n"
    "The objective of this analysis is to examine the dataset "
    "using descriptive statistics, identify trends and "
    "relationships, detect outliers, and generate business "
    "insights.\n"
)

report.append(
    "\n2. DATASET OVERVIEW\n"
)

report.append(
    f"Number of records: {len(df)}\n"
    f"Number of variables: {len(df.columns)}\n"
    f"Variables: {', '.join(df.columns)}\n"
)

report.append(
    "\n3. DATA QUALITY\n"
)

report.append(
    f"Missing values: {total_missing}\n"
    f"Duplicate records: {duplicates}\n"
)

report.append(
    "\n4. DESCRIPTIVE STATISTICS\n"
)

if not descriptive_stats.empty:

    report.append(
        descriptive_stats.to_string()
    )

report.append(
    "\n\n5. OUTLIER ANALYSIS\n"
)

if outlier_rows:

    report.append(
        f"Total outlier observations detected: "
        f"{len(outlier_rows)}\n"
    )

    for column in numeric_columns:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        count = (
            (df[column] < lower)
            | (df[column] > upper)
        ).sum()

        report.append(
            f"{column}: {count} outlier(s)\n"
        )

else:

    report.append(
        "No statistical outliers were detected "
        "using the IQR method.\n"
    )


report.append(
    "\n6. BUSINESS INSIGHTS\n"
)

for i, insight in enumerate(insights, 1):

    report.append(
        f"{i}. {insight}\n"
    )


report.append(
    "\n7. KEY BUSINESS QUESTIONS\n"
)

for question in business_questions:

    report.append(
        question + "\n\n"
    )


report.append(
    "\n8. CONCLUSION\n"
    "The exploratory data analysis successfully examined "
    "the structure, distributions, relationships, and "
    "potential outliers in the dataset. Descriptive "
    "statistics were used to summarize the data and "
    "answer key business questions. The generated charts "
    "and insights can support further analysis and "
    "data-driven decision making.\n"
)

report_text = "".join(report)

report_file = save_text(
    "EDA_Report.txt",
    report_text
)

print(f"Report saved to: {report_file}")


# ============================================================
# Step 16 - Final Output
# ============================================================

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):

    print(f" - {filename}")

print("\nAll analysis files are inside:")
print(f"{os.path.abspath(OUTPUT_DIR)}")