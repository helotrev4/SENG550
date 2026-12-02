'''
This file aggregates job postings by month,
calculates technical skill frequencies and demand
percentages, and prepares the time-series dataset
for forecasting.

Holt's method tracks the current level and trend of demand, w
eighting recent months more, so it adapts to shifts better 
than a fixed regression line or just repeating last month.
'''

import pandas as pd

from data_loader import (
    load_postings,
    load_skills,
    join_postings_and_skills,
    SKILLS_FILE
)
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

SELECTED_SKILLS = ["SQL", "Linux", "Java"]

# Creates a datetime column representing each posting's month
def create_monthly_period(postings):

    # creates copy of DataFrame to prevent modifying original DF passed into function
    postings = postings.copy()

    postings["period"] = pd.to_datetime({
        "year": postings["Year"],
        "month": postings["Month"],
        "day": 1
    })

    return postings

# Counts the total number of job postings in each month
def calculate_monthly_totals(postings):

    # separates rows into groups sorted by different months
    monthly_totals = (
        postings.groupby("period")
        .size()
        .rename("total_postings")
        .sort_index()
    )

    return monthly_totals

# Counts the number of postings mentioning each skill per month
def calculate_skill_counts(postings):

    # Creates DataFrame containing only fields required for counting skills
    # explode converts each skill element into its own row 
    expanded = postings[
        ["_id", "period", "skills"]
    ].explode("skills")

    expanded = expanded.dropna(subset=["skills"])

    expanded = expanded.drop_duplicates(
        subset=["_id", "skills"]
    )

    # unstack transforms the still names from rows into columns
    skill_counts = (
        expanded.groupby(["period", "skills"])
        .size()
        .unstack(fill_value=0) # If skill isn't mentioned, count as 0
        .sort_index()
    )

    return skill_counts

# Calculates monthly demand percentages for selected skills
def calculate_monthly_demand(
    monthly_totals,
    skill_counts,
    selected_skills
):

    missing_skills = set(selected_skills) - set(skill_counts.columns)

    if missing_skills:
        raise ValueError(
            f"Skills not found: {missing_skills}"
        )

    # Include all observed months and selected skills
    # Ensures every month containing job postings are included
    selected_counts = skill_counts.reindex(
        index=monthly_totals.index,
        columns=selected_skills,
        fill_value=0
    )

    # Divide skill counts by total monthly postings
    # Divides every skill countr by monthly total, then * 100
    demand = selected_counts.div(
        monthly_totals,
        axis=0 #align monthly totals with rows of selected_counts
    ) * 100

    # Include monthly posting volume.
    demand["total_postings"] = monthly_totals

    return demand.sort_index()

# Calculates overall posting counts for each extracted skill
def calculate_overall_skill_counts(skill_counts):
    
    # Finds sum of each skill column then sort descending
    overall_counts = (
        skill_counts.sum(axis=0)
        .sort_values(ascending=False)
    )

    return overall_counts

# Validates the monthly time-series dataset before forecasting
def validate_monthly_demand(demand):

    if demand.empty:
        raise ValueError("Monthly demand dataset is empty.")

    # Check whether all months in the date range are present
    expected_months = pd.date_range(
        start=demand.index.min(),
        end=demand.index.max(),
        freq="MS"
    )

    missing_months = expected_months.difference(demand.index)

    if len(missing_months) > 0:
        raise ValueError(
            f"Missing monthly observations: {missing_months.tolist()}"
        )

    # Verify that every month has job postings
    if (demand["total_postings"] <= 0).any():
        raise ValueError("Invalid monthly posting totals.")

    # Select demand percentage columns
    percentages = demand.drop(columns=["total_postings"])

    # Check for missing demand values
    if percentages.isna().any().any():
        raise ValueError("Missing demand percentages.")

    # Verify percentages are within the valid range
    if ((percentages < 0) | (percentages > 100)).any().any():
        raise ValueError("Invalid demand percentages.")

# Tests the complete trend analysis pipeline.
if __name__ == "__main__":

    # Create the results directory.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load and integrate both data sources.
    postings = load_postings()
    skills = load_skills(SKILLS_FILE)

    merged = join_postings_and_skills(postings, skills)

    print("Total merged postings:", len(merged))

    # Convert year and month into monthly periods.
    merged = create_monthly_period(merged)

    # Calculate monthly posting totals and skill counts.
    monthly_totals = calculate_monthly_totals(merged)

    skill_counts = calculate_skill_counts(merged)

    # Calculate demand percentages for selected skills.
    demand = calculate_monthly_demand(
        monthly_totals,
        skill_counts,
        SELECTED_SKILLS
    )

    # Validate the resulting dataset.
    validate_monthly_demand(demand)

    # Verify that all original postings are represented.
    if monthly_totals.sum() != len(merged):
        raise ValueError("Monthly totals do not match posting count.")

    # Calculate overall skill frequencies.
    overall_counts = calculate_overall_skill_counts(
        skill_counts
    )

    # Display dataset statistics.
    print("Number of months:", len(demand))
    print("Total monthly postings:", monthly_totals.sum())
    print("Unique skill labels:", len(skill_counts.columns))

    print("Earliest period:", demand.index.min())
    print("Latest period:", demand.index.max())

    print("\nTop 15 extracted skills:")
    print(overall_counts.head(15))

    print("\nMonthly skill demand:")
    print(demand.head(12).round(2))

    print("\nAverage monthly skill demand:")
    print(demand[SELECTED_SKILLS].mean().round(2))

    # How many job postings published each month
    monthly_totals.to_csv(
        RESULTS_DIR / "monthly_totals.csv"
    )

    # How many job postings mentioned each skill during each month?
    skill_counts.to_csv(
        RESULTS_DIR / "monthly_skill_counts.csv"
    )

    # What percentage of job postings mentioned each selected technical skill during each month?
    demand.to_csv(
        RESULTS_DIR / "monthly_demand.csv"
    )

    # Which extracted skills appeared most frequently across the entire historical dataset?
    overall_counts.to_csv(
        RESULTS_DIR / "overall_skill_counts.csv",
        header=["posting_count"]
    )

    print("\nResults saved to:", RESULTS_DIR)