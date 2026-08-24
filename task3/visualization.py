
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

INPUT_FILE = "../Task2/cleaned_dataset.csv"
OUTPUT_DIR = "visualization_output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# Remove accidental spaces from column names
df.columns = df.columns.str.strip()

print("Dataset loaded successfully")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

print("\nColumns:")
print(df.columns.tolist())


# --------------------------------------------------
# 2. Visualization Style
# --------------------------------------------------

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 3. Bar Chart - Average Salary by City
# --------------------------------------------------

salary_by_city = (
    df.groupby("City")["Salary"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=salary_by_city.index,
    y=salary_by_city.values
)

plt.title("Average Salary by City", fontsize=16)
plt.xlabel("City")
plt.ylabel("Average Salary (₹)")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "01_salary_by_city.png"
    ),
    dpi=300
)

plt.show()
plt.close()


# --------------------------------------------------
# 4. Line Chart - Salary Trend
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(df) + 1),
    df["Salary"],
    marker="o",
    linewidth=2
)

plt.title(
    "Salary Trend Across Records",
    fontsize=16
)

plt.xlabel("Record Number")
plt.ylabel("Salary (₹)")

plt.legend(["Salary"])

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "02_salary_trend.png"
    ),
    dpi=300
)

plt.show()
plt.close()


# --------------------------------------------------
# 5. Pie Chart - Employee Distribution by City
# --------------------------------------------------

city_counts = df["City"].value_counts()

plt.figure(figsize=(8, 8))

plt.pie(
    city_counts.values,
    labels=city_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title(
    "Employee Distribution by City",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "03_city_distribution.png"
    ),
    dpi=300
)

plt.show()
plt.close()


# --------------------------------------------------
# 6. Histogram - Age Distribution
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    df["Age"],
    bins=8,
    kde=True
)

plt.title(
    "Age Distribution",
    fontsize=16
)

plt.xlabel("Age")
plt.ylabel("Number of Employees")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "04_age_distribution.png"
    ),
    dpi=300
)

plt.show()
plt.close()


# --------------------------------------------------
# 7. Scatter Plot - Age vs Salary
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Age",
    y="Salary",
    s=100
)

plt.title(
    "Age vs Salary",
    fontsize=16
)

plt.xlabel("Age")
plt.ylabel("Salary (₹)")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "05_age_vs_salary.png"
    ),
    dpi=300
)

plt.show()
plt.close()


# --------------------------------------------------
# 8. Generate Visualization Report
# --------------------------------------------------

report_file = os.path.join(
    OUTPUT_DIR,
    "visualization_report.txt"
)

# Calculate insights
highest_salary_city = salary_by_city.idxmax()
highest_salary = salary_by_city.max()

average_age = df["Age"].mean()
average_salary = df["Salary"].mean()
minimum_salary = df["Salary"].min()
maximum_salary = df["Salary"].max()


# Write report
with open(
    report_file,
    "w",
    encoding="utf-8"
) as report:

    report.write(
        "TASK 3 - DATA VISUALIZATION REPORT\n"
    )

    report.write("=" * 60 + "\n\n")

    report.write(
        f"Total Records: {len(df)}\n"
    )

    report.write(
        f"Total Columns: {len(df.columns)}\n\n"
    )

    report.write(
        "VISUALIZATIONS CREATED\n"
    )

    report.write(
        "-" * 60 + "\n"
    )

    report.write(
        "1. Bar Chart - Average Salary by City\n"
    )

    report.write(
        "2. Line Chart - Salary Trend Across Records\n"
    )

    report.write(
        "3. Pie Chart - Employee Distribution by City\n"
    )

    report.write(
        "4. Histogram - Age Distribution\n"
    )

    report.write(
        "5. Scatter Plot - Age vs Salary\n\n"
    )

    report.write(
        "KEY INSIGHTS\n"
    )

    report.write(
        "-" * 60 + "\n"
    )

    report.write(
        f"Highest average salary city: "
        f"{highest_salary_city}\n"
    )

    report.write(
        f"Highest average salary: "
        f"₹{highest_salary:.2f}\n"
    )

    report.write(
        f"Average age: "
        f"{average_age:.2f}\n"
    )

    report.write(
        f"Average salary: "
        f"₹{average_salary:.2f}\n"
    )

    report.write(
        f"Minimum salary: "
        f"₹{minimum_salary:.2f}\n"
    )

    report.write(
        f"Maximum salary: "
        f"₹{maximum_salary:.2f}\n"
    )


# --------------------------------------------------
# 9. Final Message
# --------------------------------------------------

print("\nTask 3 completed successfully!")

print(
    f"All visualizations saved inside: "
    f"{OUTPUT_DIR}"
)

print(
    f"Report saved as: "
    f"{report_file}"
)
