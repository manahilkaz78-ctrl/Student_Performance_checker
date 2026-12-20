
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ==========================================
# PART 1: DATASET CREATION AND BASIC ANALYSIS
# ==========================================

data = [
    ('S001', 'Ayesha', 92, 3.5, 18, 17, 88),
    ('S002', 'Bilal', 78, 2.0, 15, 14, 72),
    ('S003', 'Hira', 85, 3.0, 17, 16, 81),
    ('S004', 'Daniyal', 68, 1.5, 13, 12, 59),
    ('S005', 'Maham', 95, 4.0, 19, 18, 94),
    ('S006', 'Usman', 73, 2.0, 14, 13, 65),
    ('S007', 'Zara', 88, 3.5, 18, 17, 90),
    ('S008', 'Hamza', 61, 1.0, 11, 10, 52),
    ('S009', 'Iqra', 82, 2.5, 16, 15, 76),
    ('S010', 'Saad', 70, 1.5, 12, 13, 58),
    ('S011', 'Noor', 97, 4.5, 20, 19, 96),
    ('S012', 'Ahmed', 76, 2.0, 15, 14, 69),
    ('S013', 'Laiba', 89, 3.0, 18, 16, 84),
    ('S014', 'Rayan', 55, 1.0, 10, 9, 48),
    ('S015', 'Eman', 80, 2.5, 16, 15, 74),
    ('S016', 'Talha', 66, 1.5, 12, 11, 57)
]

columns = [
    "Student_ID",
    "Student_Name",
    "Attendance",
    "Study_Hours",
    "Assignment_Marks",
    "Quiz_Marks",
    "Final_Marks"
]

df = pd.DataFrame(data, columns=columns)

print("\n===== COMPLETE DATASET =====")
print(df.to_string(index=False))

print("\n===== FIRST FIVE RECORDS =====")
print(df.head())

print("\n===== BASIC ANALYSIS =====")
print("Average Final Marks:", round(df["Final_Marks"].mean(), 2))
print("Highest Final Marks:", df["Final_Marks"].max())
print("Lowest Final Marks:", df["Final_Marks"].min())

print("\nDataset Shape:", df.shape)
print("Column Names:", df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================
# PART 2: STUDENT PERFORMANCE VISUALIZATION
# ==========================================

# 1. Line Chart
plt.figure(figsize=(9, 4))

plt.plot(
    df["Student_ID"],
    df["Final_Marks"],
    color="green",
    marker="o",
    linestyle="--",
    label="Final Marks"
)

plt.title("Students' Final Marks")
plt.xlabel("Student ID")
plt.ylabel("Final Marks")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# 2. Vertical Bar Chart
plt.figure(figsize=(9, 4))

bars = plt.bar(
    df["Student_ID"],
    df["Final_Marks"],
    color="skyblue",
    width=0.6,
    label="Final Marks"
)

plt.bar_label(bars, padding=2)
plt.title("Final Marks Comparison")
plt.xlabel("Student ID")
plt.ylabel("Final Marks")
plt.legend()
plt.grid(axis="y")
plt.tight_layout()
plt.show()


# 3. Horizontal Bar Chart
plt.figure(figsize=(9, 5))

plt.barh(
    df["Student_ID"],
    df["Attendance"],
    color="orange"
)

plt.title("Student Attendance Percentage")
plt.xlabel("Attendance (%)")
plt.ylabel("Student ID")
plt.grid(axis="x")
plt.tight_layout()
plt.show()


# 4. Scatter Plot
plt.figure(figsize=(7, 4))

plt.scatter(
    df["Study_Hours"],
    df["Final_Marks"],
    color="red",
    marker="o",
    s=100
)

plt.title("Study Hours vs Final Marks")
plt.xlabel("Daily Study Hours")
plt.ylabel("Final Marks")
plt.grid(True)
plt.tight_layout()
plt.show()


# 5. Histogram
plt.figure(figsize=(7, 4))

plt.hist(
    df["Final_Marks"],
    bins=5,
    color="purple",
    edgecolor="black"
)

plt.title("Distribution of Final Marks")
plt.xlabel("Final Marks")
plt.ylabel("Number of Students")
plt.grid(axis="y")
plt.tight_layout()
plt.show()


# ==========================================
# PART 3: DATA VISUALIZATION AND INTERPRETATION
# ==========================================

print("\n===== PERFORMANCE INTERPRETATION =====")

highest = df.loc[df["Final_Marks"].idxmax()]
lowest = df.loc[df["Final_Marks"].idxmin()]

print("Highest Scoring Student:",
      highest["Student_Name"],
      highest["Final_Marks"])

print("Lowest Scoring Student:",
      lowest["Student_Name"],
      lowest["Final_Marks"])

print("\nStudents with Attendance Below 75%:")
print(
    df.loc[
        df["Attendance"] < 75,
        ["Student_Name", "Attendance"]
    ].to_string(index=False)
)

correlation = df["Study_Hours"].corr(df["Final_Marks"])

print("\nStudy Hours and Final Marks Correlation:",
      round(correlation, 2))

counts, bin_edges = pd.cut(
    df["Final_Marks"],
    bins=5,
    include_lowest=True
).value_counts().sort_index(), None

print("\nHistogram Score Distribution:")
print(
    pd.cut(df["Final_Marks"], bins=5)
    .value_counts()
    .sort_index()
)

print("\nObservations:")
print("1. Average final marks are 72.69.")
print("2. Noor achieved the highest marks.")
print("3. Rayan achieved the lowest marks.")
print("4. Six students have attendance below 75%.")
print("5. Study hours and final marks show a positive association.")


# ==========================================
# PART 4: PREPARING DATA FOR MACHINE LEARNING
# ==========================================

df["Pass"] = (df["Final_Marks"] >= 60).astype(int)

feature_columns = [
    "Attendance",
    "Study_Hours",
    "Assignment_Marks",
    "Quiz_Marks"
]

X = df[feature_columns]
y = df["Pass"]

print("\n===== INPUT FEATURES (X) =====")
print(X.to_string(index=False))

print("\n===== TARGET VARIABLE (y) =====")
print(y.to_string(index=False))

print("\nTotal Passed Students:", (y == 1).sum())
print("Total Failed Students:", (y == 0).sum())


# ==========================================
# PART 5: TRAINING AND TESTING DATA PREPARATION
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("\n===== TRAINING AND TESTING RESULTS =====")

print("X_train Records:", len(X_train))
print("X_test Records:", len(X_test))
print("y_train Records:", len(y_train))
print("y_test Records:", len(y_test))

print("\nTraining Feature and Target Sizes Match:",
      len(X_train) == len(y_train))

print("Testing Feature and Target Sizes Match:",
      len(X_test) == len(y_test))

print("\n===== PROJECT COMPLETED SUCCESSFULLY =====")
