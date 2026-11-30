"""
This file generates visualizations of historical
job posting volumes, technical skill demand,
rolling averages and annual employment trends
"""


from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from trend_analysis import SELECTED_SKILLS, RESULTS_DIR


# Define the directory for generated figures
FIGURES_DIR = RESULTS_DIR / "figures"

# Define consistent colours for each technical skill
SKILL_COLORS = {
    "SQL": "#2563eb",
    "Linux": "#16a34a",
    "Java": "#ea580c"
}

# Saves a figure to the results directory and closes it
def save_figure(fig, filename):

    # Auto creates figures in results
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = FIGURES_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure saved:", output_path)
    
# Formats the horizontal axis to display years
def format_year_axis(ax):

    # Places a major tick on horizontal axis per year
    ax.xaxis.set_major_locator(
        mdates.YearLocator(1)
    )

    # Axis displays year instead of entire date
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y")
    )
    
# Plots the total number of job postings per month
def plot_monthly_volume(demand):

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        demand.index,
        demand["total_postings"],
        color="#475569",
        linewidth=1.5,
        label="Monthly postings"
    )

    ax.set_title("Monthly Job Posting Volume (2004–2015)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Job Postings")

    format_year_axis(ax)

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.3)

    ax.legend()

    save_figure(
        fig,
        "monthly_posting_volume.png"
    )
    
# Plots monthly demand percentages for selected technical skills
def plot_monthly_demand(demand, selected_skills):

    fig, ax = plt.subplots(figsize=(12, 5))

    # executes three times, one for each selected skill
    for skill in selected_skills:

        ax.plot(
            demand.index,
            demand[skill],
            label=skill,
            color=SKILL_COLORS.get(skill),
            linewidth=1.3
        )

    ax.set_title("Monthly Technical Skill Demand (2004–2015)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Percentage of Job Postings (%)")

    format_year_axis(ax)

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.3)

    ax.legend()

    save_figure(
        fig,
        "monthly_skill_demand.png"
    )

# Plots smoothed skill demand using a rolling average (last three months avg)
def plot_rolling_demand(
    demand,
    selected_skills,
    window=12
):

    fig, ax = plt.subplots(figsize=(12, 5))

    for skill in selected_skills:

        rolling_average = (
            demand[skill]
            .rolling(window=window)
            .mean()
        )

        ax.plot(
            rolling_average.index,
            rolling_average,
            label=skill,
            color=SKILL_COLORS.get(skill),
            linewidth=2
        )

    ax.set_title(
        f"{window}-Month Rolling Average of Skill Demand"
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Average Skill Demand (%)")

    format_year_axis(ax)

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.3)

    ax.legend()

    save_figure(
        fig,
        f"rolling_{window}_month_demand.png"
    )

# Calculates annual skill demand using posting counts
def calculate_annual_demand(
    monthly_totals,
    skill_counts,
    selected_skills
):

    # Include every month containing job postings
    selected_counts = skill_counts.reindex(
        index=monthly_totals.index,
        columns=selected_skills,
        fill_value=0
    )

    # Sum total job postings within each year
    annual_totals = monthly_totals.groupby(
        monthly_totals.index.year
    ).sum()

    # Sum individual skill counts within each year
    annual_skill_counts = selected_counts.groupby(
        selected_counts.index.year
    ).sum()

    # Calculate annual demand percentages
    annual_demand = annual_skill_counts.div(
        annual_totals,
        axis=0
    ) * 100

    annual_demand["total_postings"] = annual_totals

    annual_demand.index.name = "Year"

    return annual_demand

# Plots annual technical skill demand percentages
def plot_annual_demand(annual_demand, selected_skills):

    fig, ax = plt.subplots(figsize=(12, 5))

    for skill in selected_skills:
        # Marker at every annual observation
        ax.plot(
            annual_demand.index,
            annual_demand[skill],
            marker="o",
            label=skill,
            color=SKILL_COLORS.get(skill),
            linewidth=2
        )

    ax.set_title("Annual Technical Skill Demand (2004–2015)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Percentage of Job Postings (%)")

    ax.set_xticks(annual_demand.index)

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.3)

    ax.legend()

    save_figure(
        fig,
        "annual_skill_demand.png"
    )

# Plots overall posting counts for selected technical skills
def plot_overall_skill_counts(
    overall_counts,
    selected_skills
):

    selected_counts = overall_counts.reindex(
        selected_skills
    ).sort_values()

    colors = [
        SKILL_COLORS.get(skill, "#64748b")
        for skill in selected_counts.index
    ]

    fig, ax = plt.subplots(figsize=(8, 4))
    
    # Horizontal bar chart
    bars = ax.barh(
        selected_counts.index,
        selected_counts.values,
        color=colors
    )

    ax.bar_label(
        bars,
        padding=4
    )

    ax.set_title("Overall Technical Skill Frequency")
    ax.set_xlabel("Number of Job Postings")
    ax.set_ylabel("Technical Skill")

    ax.set_xlim(
        0,
        selected_counts.max() * 1.15
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    save_figure(
        fig,
        "overall_skill_frequency.png"
    )

# Generates all historical skill demand visualizations
def generate_trend_figures(
    demand,
    monthly_totals,
    skill_counts,
    overall_counts,
    selected_skills
):

    # Generate monthly posting volume graph
    plot_monthly_volume(demand)

    # Generate monthly skill demand graph
    plot_monthly_demand(
        demand,
        selected_skills
    )

    # Generate smoothed historical demand graph
    plot_rolling_demand(
        demand,
        selected_skills,
        window=12
    )

    # Calculate annual demand percentages
    annual_demand = calculate_annual_demand(
        monthly_totals,
        skill_counts,
        selected_skills
    )

    # Export annual skill demand results
    annual_demand.to_csv(
        RESULTS_DIR / "annual_demand.csv"
    )

    # Generate annual skill demand graph
    plot_annual_demand(
        annual_demand,
        selected_skills
    )

    # Generate overall skill frequency graph
    plot_overall_skill_counts(
        overall_counts,
        selected_skills
    )


# Tests the historical visualization pipeline
if __name__ == "__main__":

    # Load monthly demand percentages
    demand = pd.read_csv(
        RESULTS_DIR / "monthly_demand.csv",
        index_col="period",
        parse_dates=["period"]
    )

    # Load total monthly posting counts
    monthly_totals = pd.read_csv(
        RESULTS_DIR / "monthly_totals.csv",
        index_col="period",
        parse_dates=["period"]
    )["total_postings"]

    # Load monthly skill counts
    skill_counts = pd.read_csv(
        RESULTS_DIR / "monthly_skill_counts.csv",
        index_col="period",
        parse_dates=["period"]
    )

    # Load overall skill frequencies
    overall_counts = pd.read_csv(
        RESULTS_DIR / "overall_skill_counts.csv",
        index_col=0
    )["posting_count"]

    print("Generating historical trend figures")

    # Generate all historical figures
    generate_trend_figures(
        demand,
        monthly_totals,
        skill_counts,
        overall_counts,
        SELECTED_SKILLS
    )

    print("\nHistorical visualization complete")
    print("Figures saved to:", FIGURES_DIR)