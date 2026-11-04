# Results Summary (generated from the dataset)

## Dataset after preprocessing

- Raw rows: 100,300
- After removing missing values and duplicates: 99,400
- After fare, passenger and coordinate filters: 97,600
- After distance filter: 97,600
- Final rows used: 97,600
- Date range: 2009-01-01 to 2015-06-30

## Summary statistics

|       |   fare_amount |   distance_km |   passenger_count |   fare_per_km |
|:------|--------------:|--------------:|------------------:|--------------:|
| count |      97600    |      97600    |          97600    |      97600    |
| mean  |         12.75 |          4.07 |              1.75 |          3.71 |
| std   |         10.66 |          4.07 |              1.42 |          1.17 |
| min   |          2.69 |          0.3  |              1    |          1.74 |
| 25%   |          6.45 |          1.6  |              1    |          2.91 |
| 50%   |          9.03 |          2.68 |              1    |          3.44 |
| 75%   |         14.35 |          4.92 |              2    |          4.22 |
| max   |         98.54 |         34.15 |              6    |         13.21 |

## Key insights

- Peak demand hours: 19:00, 18:00, 21:00, together 19.0% of all rides.
- Quietest hours: 04:00, 03:00, 05:00.
- Busiest day of week: Fri; quietest: Sun.
- Single busiest day-hour slot: Sat at 21:00.
- Highest average fare occurs at 04:00; lowest at 12:00.
- Busiest month overall: July 2011.
- Average fare changed by +22.4% between 2009 and 2015.
- Correlation between fare and distance: 0.95.
- Weekend rides are 27.0% of all rides.

## Fare prediction models (chronological 80/20 split)

|                             |   MAE |   RMSE |    R2 |
|:----------------------------|------:|-------:|------:|
| Linear Regression           | 2.033 |  2.836 | 0.938 |
| Random Forest               | 0.854 |  1.41  | 0.985 |
| Histogram Gradient Boosting | 0.817 |  1.404 | 0.985 |

Best model: **Histogram Gradient Boosting**.

## Demand forecasting models (hourly rides, chronological 80/20 split)

|                             |   MAE |   RMSE |    R2 |
|:----------------------------|------:|-------:|------:|
| Baseline (mean by day-hour) | 1.019 |  1.309 | 0.241 |
| Random Forest               | 1.042 |  1.347 | 0.197 |
| Histogram Gradient Boosting | 1.012 |  1.324 | 0.225 |

Best ML model: **Histogram Gradient Boosting**.


## Interpretation and limitations

- The demand forecasting models do not clearly outperform the historical day-of-week/hour baseline. Histogram Gradient Boosting has the lowest MAE among the ML models, but the baseline has a lower RMSE (1.309 versus 1.324). Treat this forecast as an exploratory result, not a production-ready demand predictor.
- Fare-model training used a reproducible random sample of up to 20,000 rows from the chronological training period to keep execution practical. Evaluation was performed on the later chronological test period.
- Demand-model training also used up to 20,000 sampled hourly observations from the chronological training period.
- Pickup timestamps are parsed as UTC and then made timezone-naive by the supplied analysis pipeline. Hour-of-day insights therefore reflect the timestamp values as stored, not a verified New York local-time conversion.
- Geographic, fare, distance and passenger filters are analytical assumptions. Results describe the retained subset, not every raw Uber trip.
