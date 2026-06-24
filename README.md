# The Signal Engine — Pseudocode Reference

## Project Overview

The Signal Engine is an end-to-end quantitative trading intelligence system that reformulates equity strategy generation as a supervised time-series classification problem. The system has two strategy tiers: a manual rule engine that encodes expert knowledge as threshold intersections across technical indicators, and a machine-learned strategy that trains a Random Forest on N-period forward-return labels derived from the same indicators. A Theoretically Optimal Strategy (oracle using future prices) establishes the theoretical performance ceiling.

The central engineering challenge is temporal: financial data is a time-series, and standard bootstrap sampling for ensemble bagging would contaminate training with look-ahead information. The system solves this with consecutive-slice temporal sampling, preserving causal ordering within every training bag.

## System Architecture

The pipeline has four layers:

1. **Data acquisition layer** — retrieves historical OHLCV price data for a given symbol and date range.

2. **Indicator computation layer** — transforms raw prices into a multi-dimensional feature representation. Five indicators capture complementary market dimensions: trend (EMA ratio), volatility-normalized position (Bollinger Band %), momentum saturation (RSI), pure momentum rate (ROC), and price-vs-mean deviation (CCI). Each indicator has a configurable lookback window.

3. **Strategy layer (dual-path)** — two parallel signal generation mechanisms share the indicator features as input:
   - *Manual path:* Boolean threshold intersection — all three indicators must simultaneously signal overextension to generate a trade.
   - *Learner path:* N-period forward return labeling → supervised training of a temporal BagLearner → inference on test features → trade generation.

4. **Market simulation layer** — converts trade signals into portfolio value time-series, applying commission and market impact costs to each transaction.

## Key Algorithms

**Random Tree (RTLearner):** A decision tree node is represented as a 4-tuple [feature_index, split_value, left_child_offset, right_child_offset]. At each internal node, a feature is selected uniformly at random from all available features; the split value is the median of that feature in the current data partition. Leaf nodes store the majority class label across training examples reaching that node. Query traversal uses index arithmetic on the flat array, not recursion.

**Temporal Bag Aggregation (BagLearner):** Each of B trees is trained on a distinct temporal bag — a contiguous slice of the training time-series starting from a randomly selected valid start date, spanning a fixed number of consecutive trading days. Ensemble prediction is majority vote across all trees. This scheme prevents any training bag from containing future-dated examples.

**N-period Forward Return Labeling:** For each training day d, compute the return over the next N trading days. Days with return above threshold Y_B are labeled positive (long); below Y_S are labeled negative (short); otherwise neutral. This converts the strategy problem into a 3-class classification task.

## Results Summary

| Configuration | Period | Cumulative Return | vs. Benchmark |
|---|---|---|---|
| Manual Strategy | In-Sample (2008–2009) | +30.9% | +29.7pp |
| Manual Strategy | Out-of-Sample (2010–2011) | +19.3% | +27.6pp |
| Strategy Learner | In-Sample | Lower (hyperparameter gap) | — |
| Benchmark | In-Sample | +1.2% | — |
| Benchmark | Out-of-Sample | −8.3% | — |
| Sharpe (0% impact) | — | +0.42 | — |
| Sharpe (1% impact) | — | −0.20 | — |

## Conceptual Usage

1. Initialize the indicator module with a symbol, date range, and lookback parameters.
2. Compute the indicator suite on in-sample price data.
3. Generate N-day forward return labels from in-sample prices.
4. Train the temporal BagLearner on (indicator features, labels) pairs.
5. On test data: compute indicators, query the learner, generate trade signals.
6. Pass trade signals to the market simulator to compute portfolio value.
7. Compare cumulative return and Sharpe ratio against benchmark.

## Academic Integrity Note

This pseudocode is provided for conceptual reference and portfolio communication purposes. It is intentionally abstract and non-executable. It does not constitute a complete implementation and cannot be submitted as coursework. The underlying ideas (Random Trees, ensemble bagging, technical indicators) are well-established in the public literature.
