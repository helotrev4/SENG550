'''
This module implements one-month-ahead technical
skill demand forecasting using persistence,
linear regression and Holt's exponential smoothing

Forecasting models are evaluated using chronological
walk-forward validation with MAE and RMSE measured
in percentage points
'''

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

from statsmodels.tsa.holtwinters import Holt

from trend_analysis import (
    SELECTED_SKILLS,
    RESULTS_DIR,
    validate_monthly_demand
)

# Define the beginning of the held-out test period (120 months train, 24 test)
TEST_START = "2014-01-01"

# Define the forecasting models used in the experiment
MODELS = [
    "persistence",
    "linear_regression",
    "holt"
]

# Predicts that next month's demand will equal the previous month
def persistence_forecast(history):

    return history[-1]

# Predicts next month's demand using a linear historical trend (y = mx+b)
def linear_regression_forecast(history):

    # Create numerical month indices
    X = np.arange(len(history)).reshape(-1, 1)

    # Convert historical demand values into a numerical array
    y = np.array(history)

    # Create and train the linear regression model
    model = LinearRegression()

    model.fit(X, y)

    # Predict demand for the next month
    prediction = model.predict(
        [[len(history)]]
    )[0]

    return float(prediction)

# Predicts next month's demand using Holt's exponential smoothing
# h = 1, for one month ahead
def holt_forecast(history):

    # Convert historical observations into a numerical array
    values = np.array(history, dtype=float)

    # Initialize the Holt forecasting model
    model = Holt(
        values,
        initialization_method="estimated"
    )

    # Fit the model using historical observations
    fitted_model = model.fit(
        optimized=True
    )

    # Generate a one-month-ahead forecast
    prediction = fitted_model.forecast(1)[0]

    return float(prediction)

# Restricts predicted demand to the valid percentage range
def clip_prediction(prediction):

    return float(
        np.clip(prediction, 0, 100)
    )
    
# Evaluates one-month-ahead forecasts using walk-forward validation
def forecast_skill(series, test_start=TEST_START):

    # Sort the time series chronologically
    series = series.sort_index()

    # Convert the test start date into a timestamp
    test_start = pd.Timestamp(test_start)

    # Separate the initial training data from the testing data
    # All observations before Jan 1, 2014
    training = series.loc[
        series.index < test_start
    ]

    # Obversations past Jan 1, 2014
    testing = series.loc[
        series.index >= test_start
    ]

    # Ensure sufficient training and testing observations
    if len(training) < 2:
        raise ValueError("Insufficient training observations")

    if testing.empty:
        raise ValueError("No testing observations")

    # Store the available historical observations
    history = training.tolist()

    # Store predictions and actual observations
    results = []

    # Predict each month in the testing period
    for date, actual in testing.items():

        # Generate predictions using only available history
        persistence = persistence_forecast(history)

        regression = linear_regression_forecast(history)

        holt = holt_forecast(history)

        # Save the predictions and actual demand
        results.append({
            "period": date,
            "actual": float(actual),
            "persistence": clip_prediction(persistence),
            "linear_regression": clip_prediction(regression),
            "holt": clip_prediction(holt)
        })

        # Reveal the actual observation before the next prediction
        # Only add observation after generating all three predictions
        history.append(float(actual))

    return pd.DataFrame(results)

# Calculates forecasting accuracy and improvement over the baseline
def evaluate_forecasts(results):

    # Retrieve the actual demand values
    actual = results["actual"]

    # Calculate the persistence baseline error
    baseline_mae = mean_absolute_error(
        actual,
        results["persistence"]
    )

    metrics = []

    # Evaluate each forecasting model
    for model in MODELS:

        # Retrieve predictions from the current model
        predictions = results[model]

        # Calculate mean absolute error
        mae = mean_absolute_error(
            actual,
            predictions
        )

        # Calculate root mean squared error
        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predictions
            )
        )

        # Calculate the improvement over persistence
        if baseline_mae > 0:

            improvement = (
                (baseline_mae - mae)
                / baseline_mae
            ) * 100

        else:

            improvement = np.nan

        # Store the evaluation metrics
        metrics.append({
            "model": model,
            "MAE_pp": mae,
            "RMSE_pp": rmse,
            "improvement_pct": improvement
        })

    return pd.DataFrame(metrics)

# Runs the forecasting experiment for every selected technical skill
def run_forecasting_experiment(
    demand,
    selected_skills
):

    all_forecasts = []
    all_metrics = []

    # Forecast each selected technical skill
    for skill in selected_skills:

        print(f"\nForecasting {skill}")

        # Generate one-month-ahead predictions
        forecasts = forecast_skill(
            demand[skill]
        )

        # Evaluate forecasting performance
        metrics = evaluate_forecasts(
            forecasts
        )

        # Identify the skill associated with each result
        forecasts.insert(0, "skill", skill)

        metrics.insert(0, "skill", skill)

        # Store results for the current skill
        all_forecasts.append(forecasts)

        all_metrics.append(metrics)

        print(metrics.round(3).to_string(index=False))

    # Combine forecasts for all skills
    forecast_results = pd.concat(
        all_forecasts,
        ignore_index=True
    )

    # Combine metrics for all skills
    forecast_metrics = pd.concat(
        all_metrics,
        ignore_index=True
    )

    return forecast_results, forecast_metrics

# Tests the complete forecasting and evaluation pipeline
if __name__ == "__main__":

    # Ensure the results directory exists
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load historical monthly skill demand
    demand = pd.read_csv(
        RESULTS_DIR / "monthly_demand.csv",
        index_col="period",
        parse_dates=["period"]
    )

    # Validate the monthly demand dataset
    validate_monthly_demand(demand)

    # Display the experimental configuration
    training_count = (
        demand.index < pd.Timestamp(TEST_START)
    ).sum()

    testing_count = (
        demand.index >= pd.Timestamp(TEST_START)
    ).sum()

    print("Skill Demand Forecasting Experiment")

    print("\nSelected skills:", SELECTED_SKILLS)

    print("Initial training months:", training_count)

    print("Testing months:", testing_count)

    print("Test start:", TEST_START)

    # Execute the forecasting experiment
    forecast_results, forecast_metrics = (
        run_forecasting_experiment(
            demand,
            SELECTED_SKILLS
        )
    )

    # Save predictions and actual observations
    forecast_results.to_csv(
        RESULTS_DIR / "forecast_results.csv",
        index=False
    )

    # Save forecasting evaluation metrics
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

    # Display the best observed forecasting models
    print("\nBest observed model for each skill")

    print(
        best_models.round(3).to_string(index=False)
    )

    print("\nTotal forecast rows:", len(forecast_results))

    print("Total evaluation rows:", len(forecast_metrics))

    print("\nForecasting experiment complete")

    print("Results saved to:", RESULTS_DIR)