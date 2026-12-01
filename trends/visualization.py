"""
This file generates visualizations of historical
job posting volumes, technical skill demand,
rolling averages and annual employment trends
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from trend_analysis import SELECTED_SKILLS, RESULTS_DIR
from forecasting import MODELS, TEST_START

# Define the directory for generated figures
FIGURES_DIR = RESULTS_DIR / "figures"

# Define consistent colours for each technical skill
SKILL_COLORS = {
    "SQL": "#2563eb",
    "Linux": "#16a34a",
    "Java": "#ea580c"
}

# Define consistent colours for forecasting models
MODEL_COLORS = {
    "persistence": "#94a3b8",
    "linear_regression": "#2563eb",
    "holt": "#ea580c"
}


# Define readable names for forecasting models
MODEL_LABELS = {
    "persistence": "Persistence",
    "linear_regression": "Linear Regression",
    "holt": "Holt"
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

# Plots actual and predicted demand for a selected technical skill
def plot_forecast_comparison(forecast_results, skill):

    # Retrieve forecast results for the selected skill
    skill_results = forecast_results[
        forecast_results["skill"] == skill
    ].sort_values("period")

    fig, ax = plt.subplots(figsize=(12, 5))

    # Plot actual monthly demand
    ax.plot(
        skill_results["period"],
        skill_results["actual"],
        label="Actual Demand",
        color="black",
        linewidth=2,
        marker="o",
        markersize=3
    )

    # Plot predictions from each forecasting model
    for model in MODELS:

        ax.plot(
            skill_results["period"],
            skill_results[model],
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
            linewidth=1.5,
            linestyle="--"
        )

    ax.set_title(
        f"{skill} Demand Forecast Comparison"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Skill Demand (%)")

    # Display date labels every three months
    ax.xaxis.set_major_locator(
        mdates.MonthLocator(interval=3)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%b %Y")
    )

    ax.tick_params(axis="x", rotation=45)

    ax.set_xlim(
        skill_results["period"].min(),
        skill_results["period"].max()
    )

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.3)
    ax.legend()

    save_figure(
        fig,
        f"{skill.lower()}_forecast_comparison.png"
    )

# Plots forecasting error comparisons across skills and models
def plot_metric_comparison(
    forecast_metrics,
    selected_skills,
    metric
):

    # Restructure metrics into skills and model columns
    metric_table = forecast_metrics.pivot(
        index="skill",
        columns="model",
        values=metric
    )

    # Arrange skills and models consistently
    metric_table = metric_table.reindex(
        index=selected_skills,
        columns=MODELS
    )

    # Create numerical positions for skill groups
    positions = np.arange(len(selected_skills))

    # Define the width of each model bar
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot a separate set of bars for every model
    for i, model in enumerate(MODELS):

        offset = (
            i - (len(MODELS) - 1) / 2
        ) * width

        bars = ax.bar(
            positions + offset,
            metric_table[model],
            width=width,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(selected_skills)

    # Retrieve the readable metric name
    metric_name = metric.replace("_pp", "")

    ax.set_title(
        f"Forecasting Model Comparison - {metric_name}"
    )

    ax.set_xlabel("Technical Skill")

    ax.set_ylabel(
        f"{metric_name} (Percentage Points)"
    )

    ax.set_ylim(
        0,
        max(1, metric_table.max().max() * 1.2)
    )

    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    save_figure(
        fig,
        f"{metric_name.lower()}_comparison.png"
    )

# Plots percentage improvement over the persistence baseline
def plot_baseline_improvement(
    forecast_metrics,
    selected_skills
):

    # Exclude the persistence baseline
    comparison = forecast_metrics[
        forecast_metrics["model"] != "persistence"
    ]

    # Retrieve alternative forecasting models
    alternative_models = [
        model for model in MODELS
        if model != "persistence"
    ]

    # Restructure improvement values into a table
    improvement_table = comparison.pivot(
        index="skill",
        columns="model",
        values="improvement_pct"
    )

    improvement_table = improvement_table.reindex(
        index=selected_skills,
        columns=alternative_models
    )

    positions = np.arange(len(selected_skills))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot improvements for each alternative model
    for i, model in enumerate(alternative_models):

        offset = (
            i - (len(alternative_models) - 1) / 2
        ) * width

        bars = ax.bar(
            positions + offset,
            improvement_table[model],
            width=width,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model]
        )

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3,
            fontsize=9
        )

    # Add a reference line for baseline performance
    ax.axhline(
        y=0,
        color="black",
        linewidth=1
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(selected_skills)

    ax.set_title(
        "MAE Improvement Over Persistence Baseline"
    )

    ax.set_xlabel("Technical Skill")
    ax.set_ylabel("Relative MAE Improvement (%)")

    ax.margins(y=0.2)

    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    save_figure(
        fig,
        "baseline_improvement.png"
    )

# Visualizes the chronological training and testing periods
def plot_train_test_split(
    demand,
    skill,
    test_start=TEST_START
):

    # Convert the test start date into a timestamp
    test_start = pd.Timestamp(test_start)

    # Separate initial training and testing observations
    training = demand.loc[
        demand.index < test_start,
        skill
    ]

    testing = demand.loc[
        demand.index >= test_start,
        skill
    ]

    fig, ax = plt.subplots(figsize=(12, 5))

    # Plot initial training observations
    ax.plot(
        training.index,
        training,
        label="Initial Training Data",
        color="#2563eb",
        linewidth=1.5
    )

    # Plot testing observations
    ax.plot(
        testing.index,
        testing,
        label="Testing Data",
        color="#ea580c",
        linewidth=1.5
    )

    # Highlight the testing period
    ax.axvspan(
        test_start,
        testing.index.max(),
        color="#ea580c",
        alpha=0.1
    )

    # Mark the beginning of testing
    ax.axvline(
        test_start,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Test Start"
    )

    ax.set_title(
        f"{skill} Demand Training and Testing Split"
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Skill Demand (%)")

    format_year_axis(ax)

    ax.set_xlim(
        demand.index.min(),
        demand.index.max()
    )

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.3)
    ax.legend()

    save_figure(
        fig,
        f"{skill.lower()}_train_test_split.png"
    )

# Generates all forecasting experiment visualizations
def generate_forecast_figures(
    demand,
    forecast_results,
    forecast_metrics,
    selected_skills
):

    # Generate actual versus predicted demand graphs
    for skill in selected_skills:

        plot_forecast_comparison(
            forecast_results,
            skill
        )

    # Generate the MAE comparison graph
    plot_metric_comparison(
        forecast_metrics,
        selected_skills,
        "MAE_pp"
    )

    # Generate the RMSE comparison graph
    plot_metric_comparison(
        forecast_metrics,
        selected_skills,
        "RMSE_pp"
    )

    # Generate the baseline improvement graph
    plot_baseline_improvement(
        forecast_metrics,
        selected_skills
    )

    # Visualize the chronological split using the first selected skill
    plot_train_test_split(
        demand,
        selected_skills[0]
    )

# Tests the complete historical and forecasting visualization pipeline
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

    # Load forecasting results
    forecast_results = pd.read_csv(
        RESULTS_DIR / "forecast_results.csv",
        parse_dates=["period"]
    )

    # Load forecasting evaluation metrics
    forecast_metrics = pd.read_csv(
        RESULTS_DIR / "forecast_metrics.csv"
    )

    print("Generating historical trend figures")

    # Generate historical figures
    generate_trend_figures(
        demand,
        monthly_totals,
        skill_counts,
        overall_counts,
        SELECTED_SKILLS
    )

    print("\nGenerating forecasting figures")

    # Generate forecasting figures
    generate_forecast_figures(
        demand,
        forecast_results,
        forecast_metrics,
        SELECTED_SKILLS
    )

    print("\nVisualization pipeline complete")
    print("Figures saved to:", FIGURES_DIR)