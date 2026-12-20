# Next-Candle Research Report

## Classification: final untouched test period

| Metric | Value |
|---|---:|
| accuracy | 0.505587 |
| precision | 0.471761 |
| recall | 0.421365 |
| f1 | 0.445141 |
| brier_score | 0.251134 |
| pr_auc | 0.470725 |
| roc_auc | 0.503950 |

## Regression: final untouched test period

| Metric | Value |
|---|---:|
| rmse | 0.894821 |
| mae | 0.651598 |
| r2 | -0.063854 |
| mape_pct | 362.871702 |
| directional_accuracy | 0.490223 |
| hit_rate | 0.490223 |
| correlation | -0.072085 |

## Top 30 permutation importances (final test; interpret cautiously)

| feature | importance_mean | importance_std |
|---|---|---|
| zscore_10_lag_3 | 0.002516 | 0.001155 |
| vwap_distance_20_lag_1 | 0.002403 | 0.001204 |
| vwap_distance_50_lag_5 | 0.001488 | 0.000756 |
| stochastic_k_5_lag_3 | 0.001189 | 0.000614 |
| rolling_kurtosis_50_lag_2 | 0.000735 | 0.001143 |
| distance_to_low_20_lag_3 | 0.000517 | 0.000882 |
| rolling_volatility_5_lag_2 | 0.000387 | 0.000338 |
| distance_to_low_5 | 0.000251 | 0.000163 |
| bollinger_width_20_lag_3 | 0.000149 | 0.000139 |
| hurst_50_lag_3 | 0.000130 | 0.000254 |
| bollinger_width_5_lag_1 | 0.000128 | 0.000448 |
| relative_volume_5_lag_1 | 0.000108 | 0.000162 |
| vwap_distance_10_lag_1 | 0.000080 | 0.000384 |
| rolling_skew_50_lag_3 | 0.000063 | 0.000321 |
| roc_20 | 0.000051 | 0.000031 |
| rolling_kurtosis_20_lag_2 | 0.000024 | 0.000148 |
| rolling_kurtosis_10 | 0.000016 | 0.000015 |
| break_of_structure_down_lag_3 | -0.000002 | 0.000001 |
| change_of_character_down_lag_1 | -0.000010 | 0.000171 |
| stochastic_k_5_lag_5 | -0.000010 | 0.000087 |
| distance_to_low_5_lag_1 | -0.000024 | 0.000107 |
| confirmed_swing_high_lag_3 | -0.000050 | 0.000052 |
| vwap_distance_50_lag_2 | -0.000118 | 0.000663 |
| lower_wick | -0.000122 | 0.000081 |
| cci_50_lag_1 | -0.000151 | 0.000288 |
| relative_volume_10_lag_5 | -0.000191 | 0.000142 |
| fractal_dimension_50_lag_5 | -0.000284 | 0.000283 |
| mfi_14_lag_1 | -0.000365 | 0.000209 |
| close_position_in_range_lag_3 | -0.000474 | 0.000336 |
| distance_to_high_20 | -0.000590 | 0.000480 |

## Limitations

- This is historical research, not a reliable market-prediction claim.

- Costs are simplified and may materially understate live implementation costs.

- Regime change can invalidate feature relationships and bootstrap intervals.

## Threshold-strategy backtest

| Metric | Value |
|---|---:|
| total_return_pct | -15.923876 |
| sharpe | -1.015364 |
| sortino | -0.812681 |
| max_drawdown_pct | -19.930530 |
| win_rate | 0.448276 |
| profit_factor | 0.770913 |
| expectancy | -0.000736 |
| average_trade | -0.000736 |
| cagr | -0.059220 |
| trade_periods | 174.000000 |
