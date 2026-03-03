# Regime-Adaptive Statistical Arbitrage System

## Overview

A quantitative trading framework that exploits mean-reverting relationships between co-integrated equity pairs while dynamically adapting to market volatility regimes. The system uses:

- **Hidden Markov Models (HMM)** to classify market regimes (Calm vs Volatile)
- **Ornstein-Uhlenbeck processes** to model spread dynamics
- **Stochastic Control Theory** (Mean First Passage Time) to derive mathematically optimal entry/exit thresholds

The strategy preserves capital by liquidating positions when the HMM detects a volatile regime, addressing the fundamental flaw of static mean reversion models.

---

## Architecture

```
Raw Prices (yfinance)
       │
       ▼
   Log Prices → Rolling OLS → β, α → Spread s(t) = log(Y) - β·log(X) - α
                                              │
                        ┌─────────────────────┼──────────────────────┐
                        ▼                     ▼                      ▼
                   HMM on Δs(t)          AR(1) on s(t)         Signal Logic
                        │                     │                      │
                        ▼                     ▼                      ▼
                   P(calm)              φ, c → θ, μ, σ        Entry/Exit at
                   P(volatile)               │                  μ ± d*
                        │                     ▼                      │
                        │              Stochastic Control            │
                        │              d* = argmax (d-c)/E[T]       │
                        │                     │                      │
                        └──────── gate ───────┘                      │
                     (trade only if                                   │
                      P(calm) > min_prob_calm)                       │
                                                                     ▼
                                                              Position {-1, 0, 1}
                                                                     │
                                                                     ▼
                                                              PnL & Equity Curve
```

---

## Project Structure

### Core Library

| File | Purpose |
|------|---------|
| `quant_engine/strategy.py` | **Core engine.** Contains `RegimeAdaptiveStrategy` (HMM regime detection, OLS calibration, OU parameter estimation, signal generation) and `FastOUOptimizer` (MFPT-based stochastic control for optimal thresholds). |
| `quant_engine/data_loader.py` | Downloads and caches historical data from Yahoo Finance via `yfinance`. Returns aligned DataFrames of adjusted close prices. |
| `quant_engine/serialization.py` | JSON serialization utilities for strategy state persistence across sessions. |

### Scripts

| File | Purpose | Outputs |
|------|---------|---------|
| `run_backtest.py` | **Main entry point.** Walk-forward backtest across all pairs in `config.json` with telemetry capture and 4 types of visualizations. | `results/` (32 charts across 5 subfolders) |
| `run_live.py` | Live/paper trading runner using the same `RegimeAdaptiveStrategy` engine. Loads state from `strategy_state.json` between sessions. | `strategy_state.json` |
| `data_scanner_clean.py` | Universe scanner — downloads data, runs ADF cointegration tests, ranks pairs by p-value. | `results/scanner/` |
| `automated_scanner_clean.py` | Variant of the scanner that auto-selects the best pairs from a larger universe. | `results/scanner/` |
| `parallel_scanner_clean.py` | Parallel version of the scanner for faster pair scanning across large universes. | `results/scanner/` |
| `stochastic_control_clean.py` | Standalone visualization of the OU optimization landscape — plots the profit-rate function `F(d)` to show how `d*` is derived. | `results/scanner/` |

### Configuration

| File | Purpose |
|------|---------|
| `config.json` | All strategy parameters: pairs list, lookback window, cost, leverage, HMM threshold, data interval. |
| `requirements.txt` | Python dependencies. |
| `strategy_state.json` | Persisted strategy state for live trading continuity. |

### Documentation

| File | Purpose |
|------|---------|
| `SYSTEM_MATH.md` | Mathematical specification — full derivations of OLS, HMM, OU process, and stochastic control. |
| `VISUALIZATIONS.md` | Detailed guide to every chart type with underlying math and interpretation. |
| `HANDOFF_README.md` | Legacy handoff documentation (from initial project delivery). |

### Tests

| File | Purpose |
|------|---------|
| `tests/test_strategy.py` | Unit tests for `RegimeAdaptiveStrategy` — verifies signal generation, calibration, and edge cases. |

---

## Configuration (`config.json`)

```json
{
    "pairs": [["MS","GS"], ["XOM","CVX"], ["GOOG","GOOGL"], ...],
    "lookback": 200,
    "rebalance_freq": 24,
    "cost_bps": 0.0005,
    "leverage": 1.0,
    "min_prob_calm": 0.50,
    "max_phi": 0.999,
    "data_days": 730,
    "data_interval": "1h",
    "state_file": "strategy_state.json"
}
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lookback` | 200 | Rolling window (bars) for OLS/HMM/OU calibration |
| `rebalance_freq` | 24 | Recalibrate every N bars (24 = 1 trading day for hourly data) |
| `cost_bps` | 0.0005 | Transaction cost per leg (5 bps round-trip) |
| `leverage` | 1.0 | Position sizing multiplier |
| `min_prob_calm` | 0.50 | Minimum P(calm) from HMM to allow trading (below → Crisis Mode) |
| `max_phi` | 0.999 | Max AR(1) coefficient — rejects near-unit-root spreads |
| `data_days` | 730 | Historical lookback for data download (2 years) |
| `data_interval` | `1h` | Bar frequency (`1h`, `1d`, `1m`) — affects `dt` in OU calibration |

---

## Quick Start

### Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run Backtest

```bash
python run_backtest.py
```

Generates 32 charts organized in `results/`:

```
results/
├── backtests/          # 10× Equity + Spread Overlay
│   └── backtest_{PAIR}.png
├── regimes/            # 10× HMM Regime Scatter
│   └── regimes_{PAIR}.png
├── strategy/           # 10× Strategy Mechanics
│   └── strategy_detail_{PAIR}.png
├── portfolio/          # 1× Portfolio Benchmark
│   └── benchmark_production.png
├── sensitivity/        # 1× Parameter Sensitivity
│   └── sensitivity_heatmap.png
└── scanner/            # Scanner outputs (from data_scanner / stochastic_control)
    ├── best_spread.csv
    ├── best_spread.png
    ├── universe_ranking.csv
    ├── stochastic_optimization.png
    └── optimal_thresholds.csv
```

### Run Scanner

```bash
python data_scanner_clean.py
```

### Run Tests

```bash
python -m pytest tests/
```

---

## Decision Logic

The strategy operates on a hierarchical decision tree at each timestep:

1. **Regime Gate** — Calculate P(Calm) from HMM on spread changes
   - If `P(Calm) < min_prob_calm` → **FLATTEN** (Crisis Mode)

2. **Stability Check** — Fit AR(1) on spread levels
   - If `φ ≤ 0.001` or `φ ≥ max_phi` → **NO TRADE** (non-stationary)

3. **Threshold Optimization** — Solve stochastic control problem
   - `d* = argmax (d - cost) / E[T_cycle(d)]`
   - If optimization fails → **NO TRADE**

4. **Signal Generation**
   - Long if `s(t) < μ_OU - d*`
   - Short if `s(t) > μ_OU + d*`
   - Exit if spread crosses `μ_OU` (take profit)
   - Stop-loss if `|s(t) - μ_OU| > 3·d*`

---

## Latest Backtest Results

> See `VISUALIZATIONS.md` for full mathematical detail on each chart type.

### Per-Pair Performance

| Pair | Return | Sharpe | Calm Ratio | Verdict |
|------|--------|--------|------------|---------|
| C-WFC | **+13.67%** | **1.18** | 40.9x | Best performer — strong cointegration between Citi and Wells Fargo |
| XOM-CVX | +6.95% | — | — | Energy sector pair; stable mean reversion |
| COP-EOG | +4.75% | — | — | Energy sector pair; consistent |
| MS-GS | +2.96% | 0.56 | 68.8x | Classic bank pair; high calm ratio, moderate returns |
| AMD-NVDA | +0.52% | — | — | Semiconductor pair; spread too noisy for strong edge |
| GOOG-GOOGL | 0.00% | — | — | Share class arb; spread rarely exceeds threshold |
| JPM-BAC | -2.52% | — | — | Bank pair; competitive positioning makes spread erratic |
| AAPL-MSFT | -5.06% | — | — | Tech giants; not truly cointegrated, fundamentals diverge |
| HD-LOW | -5.28% | — | — | Home improvement; seasonal patterns break OU assumptions |
| TGT-WMT | **-22.43%** | **-0.90** | 20.0x | Worst performer — structural break in early 2023 |

**Portfolio: -0.64%** (equal-weighted across all 10 pairs)

### Chart Interpretations

**Equity + Spread Overlays** (`results/backtests/`) — The best-performing pair C-WFC shows a textbook staircase equity curve: flat during crisis periods (red bands), stepping up during calm regimes as the spread mean-reverts. The worst pair TGT-WMT suffered a catastrophic ~25% drawdown in June 2023 when Target's fundamental discount to Walmart widened permanently — a structural break the HMM detected too late.

**Regime Scatter** (`results/regimes/`) — C-WFC's 40.9x calm/volatile ratio (4910 calm vs 120 volatile observations) confirms the pair spends >97% of time in a tradeable regime. TGT-WMT's lower 20.0x ratio, with more dispersed red clusters, indicates a more fragile cointegration relationship that triggers crisis mode more frequently.

**Strategy Mechanics** (`results/strategy/`) — The bottom panels reveal that C-WFC has tight, stable threshold bands (d* ≈ 0.05-0.1) that contract over time as the spread's OU parameters stabilize. TGT-WMT shows explosive threshold spikes (d* > 4.0) indicating the OU optimizer is struggling with a poorly-fitting process — the spread is drifting, not mean-reverting, so θ ≈ 0 causes σ_OU to blow up.

**Sensitivity Heatmap** (`results/sensitivity/`) — The 4×4 grid confirms:
- **Lookback=200** (current config) is optimal, returning +1.56% to +1.86% across all cost levels
- **Lookback=100** is uniformly negative (-1.75% to -2.22%) — insufficient data for reliable HMM/OU estimation
- **Lookback=150** is positive but weaker (+0.32% to +1.36%)
- **Lookback=300** decays to +0.34%–0.58% — too slow to adapt to regime changes
- The strategy is robust to cost variation (1-10 bps), with only ~30 bps return difference between cheapest and most expensive execution

**Portfolio Benchmark** (`results/portfolio/`) — The aggregate equity curve shows the system dropped from \$100 to ~\$97 in mid-2023 (driven by TGT-WMT and HD-LOW losses), then gradually recovered to \$99.36 by early 2026. The step-like structure is characteristic of infrequent trading — the strategy only enters when the HMM, OU, and threshold conditions are all met simultaneously.

---

## Design Rationale

| Choice | Alternatives Considered | Why Chosen |
|--------|------------------------|------------|
| **Gaussian HMM** for regime detection | Rolling volatility threshold, K-Means | HMM models *temporal transitions* between states and outputs *probabilities*, enabling risk-calibrated decisions |
| **OU process** for spread modeling | Bollinger Bands, ARIMA | OU has closed-form MFPT, enabling mathematically optimal thresholds rather than arbitrary σ-bands |
| **MFPT stochastic control** for thresholds | Grid search, fixed Z-score | Derives threshold from the asset's *physics* (θ, σ), not curve-fitting to historical returns |
| **Walk-forward** backtesting | Expanding window, k-fold | Eliminates look-ahead bias entirely — only past data used for calibration at each step |

---

## Known Limitations

1. **Gaussian assumption** — HMM assumes normal returns; real markets have fat tails. The TGT-WMT structural break in June 2023 (visible in its backtest chart) is a tail event the model was too slow to detect. Fix: Student-t HMM.
2. **Linear OU** — Assumes constant mean-reversion speed θ. The explosive threshold bands in TGT-WMT's strategy detail chart show what happens when θ ≈ 0 — the model degrades. Fix: Threshold Autoregression (TAR).
3. **Discrete rebalancing** — Regime changes between rebalance intervals go undetected. Fix: Online learning / particle filters.
4. **Cost sensitivity** — The sensitivity heatmap shows returns degrade from +1.86% to +1.56% as cost increases from 1 to 10 bps. Strategy is unviable beyond ~15 bps.
5. **Pair instability** — Cointegration relationships break over time (TGT-WMT, AAPL-MSFT). The scanner must be run periodically to rotate out degraded pairs.

