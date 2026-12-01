"""
This file executes the complete skill demand
analysis and forecasting pipeline by integrating
data loading, trend analysis, forecasting,
evaluation and visualization
"""
# Measure how long the operation takes to run
from time import perf_counter

from data_loader import (
    load_postings,
    load_skills,
    join_postings_and_skills,
    SKILLS_FILE
)

from trend_analysis import (
    create_monthly_period,
    calculate_monthly_totals,
    calculate_skill_counts,
    calculate_monthly_demand,
    calculate_overall_skill_counts,
    validate_monthly_demand,
    SELECTED_SKILLS,
    RESULTS_DIR
)

from forecasting import (
    run_forecasting_experiment,
    TEST_START
)

from visualization import (
    generate_trend_figures,
    generate_forecast_figures,
    FIGURES_DIR
)

# Executes the complete skill demand analysis pipeline
def main():

    pipeline_start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("TECHNICAL SKILL DEMAND ANALYSIS PIPELINE")
    print("=" * 60)

        # Stage 1 - Load and integrate job posting data
    print("\n[1/4] Loading and integrating data")

    start = perf_counter()

    postings = load_postings()
    skills = load_skills(SKILLS_FILE)

    merged = join_postings_and_skills(
        postings,
        skills
    )

    empty_skills = merged["skills"].apply(len).eq(0).sum()

    loading_time = perf_counter() - start

    print("MongoDB postings:", len(postings))
    print("Extraction records:", len(skills))
    print("Merged postings:", len(merged))
    print("Postings without extracted skills:", empty_skills)

    print(f"Data loading time: {loading_time:.3f} seconds")

        # Stage 2 - Calculate historical skill demand
    print("\n[2/4] Performing historical trend analysis")

    start = perf_counter()

    merged = create_monthly_period(merged)

    monthly_totals = calculate_monthly_totals(merged)

    skill_counts = calculate_skill_counts(merged)

    demand = calculate_monthly_demand(
        monthly_totals,
        skill_counts,
        SELECTED_SKILLS
    )

    validate_monthly_demand(demand)

    # Verify that all postings are represented
    if monthly_totals.sum() != len(merged):
        raise ValueError(
            "Monthly totals do not match posting count"
        )

    overall_counts = calculate_overall_skill_counts(
        skill_counts
    )

    # Export historical analysis results
    monthly_totals.to_csv(
        RESULTS_DIR / "monthly_totals.csv"
    )

    skill_counts.to_csv(
        RESULTS_DIR / "monthly_skill_counts.csv"
    )

    demand.to_csv(
        RESULTS_DIR / "monthly_demand.csv"
    )

    overall_counts.to_csv(
        RESULTS_DIR / "overall_skill_counts.csv",
        header=["posting_count"]
    )

    analysis_time = perf_counter() - start

    print("Monthly observations:", len(demand))
    print("Unique skill labels:", len(skill_counts.columns))
    print("Selected skills:", SELECTED_SKILLS)

    print("\nOverall selected skill counts:")
    print(overall_counts.reindex(SELECTED_SKILLS))

    print(f"\nTrend analysis time: {analysis_time:.3f} seconds")

        # Stage 3 - Execute the forecasting experiment
    print("\n[3/4] Running forecasting experiment")

    start = perf_counter()

    forecast_results, forecast_metrics = (
        run_forecasting_experiment(
            demand,
            SELECTED_SKILLS
        )
    )

    # Export individual forecasts
    forecast_results.to_csv(
        RESULTS_DIR / "forecast_results.csv",
        index=False
    )

    # Export forecasting evaluation metrics
    forecast_metrics.to_csv(
        RESULTS_DIR / "forecast_metrics.csv",
        index=False
    )

    # Identify the lowest MAE model for each skill
    best_indices = forecast_metrics.groupby(
        "skill"
    )["MAE_pp"].idxmin()

    best_models = forecast_metrics.loc[
        best_indices
    ]

    forecasting_time = perf_counter() - start

    print("\nTest start:", TEST_START)

    print("Total forecast rows:", len(forecast_results))

    print("Total evaluation rows:", len(forecast_metrics))

    print("\nBest observed forecasting models:")

    print(
        best_models.round(3).to_string(index=False)
    )

    print(
        f"\nForecasting time: {forecasting_time:.3f} seconds"
    )

        # Stage 4 - Generate historical and forecasting figures
    print("\n[4/4] Generating visualizations")

    start = perf_counter()

    # Generate historical trend figures
    generate_trend_figures(
        demand,
        monthly_totals,
        skill_counts,
        overall_counts,
        SELECTED_SKILLS
    )

    # Generate forecasting experiment figures
    generate_forecast_figures(
        demand,
        forecast_results,
        forecast_metrics,
        SELECTED_SKILLS
    )

    visualization_time = perf_counter() - start

    print(
        f"\nVisualization time: {visualization_time:.3f} seconds"
    )

        # Calculate total pipeline execution time
    total_time = perf_counter() - pipeline_start

    # Display execution time for each pipeline stage
    print("\n" + "=" * 60)
    print("PIPELINE PERFORMANCE SUMMARY")
    print("=" * 60)

    print(f"Data loading:    {loading_time:.3f} seconds")
    print(f"Trend analysis:  {analysis_time:.3f} seconds")
    print(f"Forecasting:     {forecasting_time:.3f} seconds")
    print(f"Visualization:   {visualization_time:.3f} seconds")
    print(f"Total execution: {total_time:.3f} seconds")

    print("\nResults directory:", RESULTS_DIR)
    print("Figures directory:", FIGURES_DIR)

    print("\nPipeline completed successfully")

# Runs the pipeline when this file is executed directly
if __name__ == "__main__":

    main()