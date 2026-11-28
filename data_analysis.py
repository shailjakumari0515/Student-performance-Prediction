import pandas as pd

# Load dataset
df = pd.read_csv("data/Student_Performance.csv")

# Display first five records
print("First Five Records:")
print(df.head())

# Dataset size
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns)

# Dataset information
print("\nDataset Information:")
df.info()

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())



import matplotlib.pyplot as plt
import seaborn as sns

sns.histplot(
    data=df,
    x="Performance Index",
    kde=True
)

plt.title("Student Performance Distribution")
plt.xlabel("Performance Index")
plt.ylabel("Number of Students")

plt.show()



sns.scatterplot(
    data=df,
    x="Hours Studied",
    y="Performance Index"
)

plt.title("Study Hours vs Performance")
plt.show()


sns.scatterplot(
    data=df,
    x="Previous Scores",
    y="Performance Index"
)

plt.title("Previous Scores vs Performance")
plt.show()



sns.boxplot(
    data=df,
    x="Sleep Hours",
    y="Performance Index"
)

plt.title("Sleep Hours vs Performance")
plt.show()



plt.figure(figsize=(10, 6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()