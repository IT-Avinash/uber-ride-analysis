# Uber Ride Analysis — Submission Package

## Project overview
This project analyzes Uber ride records, explores temporal and geographic ride patterns, predicts trip fares, and evaluates hourly ride-demand forecasting models.

## Dataset
- Input: `uber.csv`
- Records supplied: 100,300
- Fields: fare amount, pickup timestamp, pickup/dropoff coordinates, passenger count (plus index/key fields removed during loading).
- Analysis period after preprocessing: 2009-01-01 to 2015-06-30.

## Run the project
1. Install dependencies:
   `pip install pandas numpy matplotlib seaborn scikit-learn tabulate openpyxl`
2. Keep `uber.csv` in the same folder as `uber_ride_analysis_optimized.py`.
3. Run:
   `python uber_ride_analysis_optimized.py`
4. Results are written to the `output/` directory.

## Project workflow
1. Load CSV and remove index-like columns.
2. Remove missing/duplicate rows and apply fare, passenger, coordinate and distance filters.
3. Engineer trip-distance and calendar features.
4. Generate EDA charts for demand, fares, distance, pickup density and feature correlations.
5. Train fare regression models and compare MAE, RMSE and R².
6. Train hourly demand forecasting models against a historical day-hour baseline.
7. Write computed findings to `output/results_summary.md`.

## Main results
- Final analyzed records: 97,600.
- Fare prediction: Histogram Gradient Boosting achieved MAE 0.817, RMSE 1.404 and R² 0.985 on the chronological test set.
- Demand forecasting: ML models did not clearly outperform the historical day-hour baseline on RMSE. This limitation is documented in the results summary.

## Important limitations
- Model fitting is optimized by sampling up to 20,000 training rows while retaining chronological train/test evaluation.
- The timestamp pipeline treats parsed timestamps as UTC and removes timezone information; local-time interpretation has not been independently verified.
- Filters and model results are specific to this supplied dataset and should not be generalized to all Uber trips.
