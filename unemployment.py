# ==========================================================
# TASK 2 : Unemployment Analysis with Python
# Internship Project
# ==========================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------
# Load Dataset
# Replace the file name with your dataset path
# Example:
# df = pd.read_csv("Unemployment in India.csv")
# ----------------------------------------------------------

df = pd.read_csv(r"C:\Users\Dell\Downloads\Unemployment in India (1).csv")

# Display first rows
print("\nFirst 5 Rows:")
print(df.head())

# ----------------------------------------------------------
# Data Cleaning
# ----------------------------------------------------------

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove missing values
df.dropna(inplace=True)

# Convert Date column into datetime format
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Extract Month and Year
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

# ----------------------------------------------------------
# Basic Information
# ----------------------------------------------------------

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# ----------------------------------------------------------
# Average Unemployment Rate by Region
# ----------------------------------------------------------

region_avg = df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False)

plt.figure(figsize=(12,8))
sns.barplot(x=region_avg.values, y=region_avg.index)
plt.title("Average Unemployment Rate by Region")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("Region")
plt.show()

# ----------------------------------------------------------
# Monthly Unemployment Trend
# ----------------------------------------------------------

monthly_avg = df.groupby('Month')['Estimated Unemployment Rate (%)'].mean()

plt.figure(figsize=(10,6))
sns.lineplot(x=monthly_avg.index, y=monthly_avg.values, marker='o')
plt.title("Monthly Average Unemployment Rate")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.grid(True)
plt.show()

# ----------------------------------------------------------
# Yearly Unemployment Trend
# ----------------------------------------------------------

yearly_avg = df.groupby('Year')['Estimated Unemployment Rate (%)'].mean()

plt.figure(figsize=(8,5))
sns.lineplot(x=yearly_avg.index, y=yearly_avg.values, marker='o')
plt.title("Year-wise Unemployment Rate")
plt.xlabel("Year")
plt.ylabel("Average Unemployment Rate (%)")
plt.grid(True)
plt.show()

# ----------------------------------------------------------
# Impact of COVID-19
# Before March 2020 and After March 2020
# ----------------------------------------------------------

covid_date = '2020-03-01'

before_covid = df[df['Date'] < covid_date]
after_covid = df[df['Date'] >= covid_date]

before_avg = before_covid['Estimated Unemployment Rate (%)'].mean()
after_avg = after_covid['Estimated Unemployment Rate (%)'].mean()

print("\nAverage Unemployment Rate Before COVID-19:", round(before_avg,2))
print("Average Unemployment Rate During COVID-19:", round(after_avg,2))

# Comparison Plot
plt.figure(figsize=(6,5))
sns.barplot(
    x=['Before COVID', 'During COVID'],
    y=[before_avg, after_avg]
)
plt.title("Impact of COVID-19 on Unemployment")
plt.ylabel("Average Unemployment Rate (%)")
plt.show()

# ----------------------------------------------------------
# Heatmap of Unemployment by Month and Year
# ----------------------------------------------------------

pivot_table = df.pivot_table(
    values='Estimated Unemployment Rate (%)',
    index='Month',
    columns='Year',
    aggfunc='mean'
)

plt.figure(figsize=(8,6))
sns.heatmap(pivot_table, annot=True, cmap='YlOrRd')
plt.title("Monthly Unemployment Heatmap")
plt.show()

# ----------------------------------------------------------
# Top 10 Regions with Highest Unemployment
# ----------------------------------------------------------

top_regions = region_avg.head(10)

plt.figure(figsize=(10,7))
sns.barplot(x=top_regions.values, y=top_regions.index)
plt.title("Top 10 Regions with Highest Unemployment")
plt.xlabel("Unemployment Rate (%)")
plt.show()

# ----------------------------------------------------------
# Key Insights
# ----------------------------------------------------------

print("\n================= INSIGHTS =================")
print("1. Unemployment rates vary significantly across regions.")
print("2. COVID-19 caused a noticeable increase in unemployment.")
print("3. Certain months show seasonal fluctuations.")
print("4. Some regions consistently experience higher unemployment.")
print("5. Policies focusing on high-unemployment regions may improve employment opportunities.")
print("=============================================")