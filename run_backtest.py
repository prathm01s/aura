import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from hmmlearn.hmm import GaussianHMM
from quant_engine.strategy import RegimeAdaptiveStrategy
from quant_engine.data_loader import get_historical_data
import os
import warnings

warnings.filterwarnings("ignore")

RESULTS_DIR = "results"
DIR_BACKTESTS = os.path.join(RESULTS_DIR, "backtests")
DIR_REGIMES = os.path.join(RESULTS_DIR, "regimes")
DIR_STRATEGY = os.path.join(RESULTS_DIR, "strategy")
DIR_PORTFOLIO = os.path.join(RESULTS_DIR, "portfolio")
DIR_SENSITIVITY = os.path.join(RESULTS_DIR, "sensitivity")

def load_config(path="config.json"):
    with open(path, 'r') as f:
        return json.load(f)

# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def plot_equity_spread_overlay(pair_name, index, equity, spreads, mu_ous, prob_calms, min_prob_calm):
    """Chart 1: Per-pair equity + spread overlay with regime shading."""
    fig, ax1 = plt.subplots(figsize=(14, 6))

    # Equity (left axis)
    ax1.plot(index, equity, color='steelblue', linewidth=1.5, label='Equity')
    ax1.set_ylabel('Equity ($)', color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')

    # Crisis shading
    crisis = np.array(prob_calms) < min_prob_calm
    for i in range(len(index)):
        if crisis[i]:
            ax1.axvspan(index[max(0, i-1)], index[min(len(index)-1, i)],
                        alpha=0.15, color='red', linewidth=0)

    # Spread (right axis)
    ax2 = ax1.twinx()
    ax2.plot(index, spreads, color='gray', alpha=0.5, linewidth=0.7, label='Spread')
    ax2.plot(index, mu_ous, color='black', linestyle='--', linewidth=0.8, alpha=0.7, label='OU Mean')
    ax2.set_ylabel('Spread', color='gray')
    ax2.tick_params(axis='y', labelcolor='gray')

    # Sharpe in title
    rets = pd.Series(equity).pct_change().dropna()
    sharpe = 0.0
    if rets.std() > 1e-8:
        sharpe = (rets.mean() * 252 * 6.5) / (rets.std() * np.sqrt(252 * 6.5))

    fig.suptitle(f'Regime-Adaptive Strategy: {pair_name} (Sharpe: {sharpe:.2f})', fontsize=13)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    crisis_patch = Patch(facecolor='red', alpha=0.15, label='Crisis Mode')
    ax1.legend(lines1 + lines2 + [crisis_patch], labels1 + labels2 + ['Crisis Mode'],
               loc='upper left', fontsize=8)

    plt.tight_layout()
    path = os.path.join(DIR_BACKTESTS, f"backtest_{pair_name}.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved {path}")


def plot_regime_scatter(pair_name, index, spreads, hmm_states):
    """Chart 2: Spread colored by HMM regime (green=calm, red=volatile)."""
    fig, ax = plt.subplots(figsize=(14, 5))

    colors = ['green' if s == 0 else 'red' for s in hmm_states]
    ax.scatter(index, spreads, c=colors, s=4, alpha=0.7, edgecolors='none')

    # Count ratio
    n_calm = sum(1 for s in hmm_states if s == 0)
    n_vol = len(hmm_states) - n_calm
    ratio = n_calm / max(n_vol, 1)

    ax.set_title(f'{pair_name} Spread Regimes (Ratio: {ratio:.1f}x calm/volatile)')
    ax.set_ylabel('Log Spread')

    calm_patch = Patch(facecolor='green', label=f'Calm ({n_calm})')
    vol_patch = Patch(facecolor='red', label=f'Volatile ({n_vol})')
    ax.legend(handles=[calm_patch, vol_patch], loc='upper right', fontsize=9)

    plt.tight_layout()
    path = os.path.join(DIR_REGIMES, f"regimes_{pair_name}.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved {path}")


def plot_strategy_detail(pair_name, index, equity, spreads, mu_ous, thresholds, prob_calms, min_prob_calm):
    """Chart 3: Strategy mechanics — equity (top) + spread with bands (bottom)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                    gridspec_kw={'height_ratios': [1, 1.5]})

    # Top: Equity
    rets = pd.Series(equity).pct_change().dropna()
    sharpe = 0.0
    if rets.std() > 1e-8:
        sharpe = (rets.mean() * 252 * 6.5) / (rets.std() * np.sqrt(252 * 6.5))

    ax1.plot(index, equity, color='steelblue', linewidth=1.5, label='Equity')
    ax1.set_ylabel('Equity ($)')
    ax1.set_title(f'Walk-Forward Equity: {pair_name} (Sharpe: {sharpe:.2f})')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Bottom: Spread + Mean + Threshold Bands
    ax2.plot(index, spreads, color='gray', linewidth=0.7, label='Spread')
    ax2.plot(index, mu_ous, color='black', linestyle='--', linewidth=1.0, label='Dynamic Mean')

    # Threshold bands
    upper = [m + t if t is not None else np.nan for m, t in zip(mu_ous, thresholds)]
    lower = [m - t if t is not None else np.nan for m, t in zip(mu_ous, thresholds)]
    ax2.plot(index, upper, color='green', linestyle=':', linewidth=0.8, alpha=0.7)
    ax2.plot(index, lower, color='green', linestyle=':', linewidth=0.8, alpha=0.7, label='Threshold (±d*)')

    # Crisis shading
    crisis = np.array(prob_calms) < min_prob_calm
    for i in range(len(index)):
        if crisis[i]:
            ax2.axvspan(index[max(0, i-1)], index[min(len(index)-1, i)],
                        alpha=0.15, color='red', linewidth=0)

    crisis_patch = Patch(facecolor='red', alpha=0.15, label='Crisis Mode')
    ax2.legend(handles=ax2.get_legend_handles_labels()[0] + [crisis_patch],
               labels=[l for l in ax2.get_legend_handles_labels()[1]] + ['Crisis Mode'],
               loc='upper right', fontsize=8)
    ax2.set_ylabel('Log Spread')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(DIR_STRATEGY, f"strategy_detail_{pair_name}.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved {path}")


def plot_sensitivity_heatmap(config, df_all, pairs):
    """Chart 4: Parameter sensitivity heatmap (lookback × cost).
    Uses 3 representative pairs for speed (best, median, worst from main backtest).
    """
    lookbacks = [100, 150, 200, 300]
    costs = [0.0001, 0.0003, 0.0005, 0.0010]

    # Use 3 representative pairs for speed (first, middle, last from config)
    sample_pairs = [pairs[0], pairs[len(pairs)//2], pairs[-1]]

    print("\n--- Running Sensitivity Analysis ---")
    results_grid = np.zeros((len(lookbacks), len(costs)))

    for i, lb in enumerate(lookbacks):
        for j, cost in enumerate(costs):
            test_config = config.copy()
            test_config['lookback'] = lb
            test_config['cost_bps'] = cost

            total_ret = 0.0
            n_valid = 0

            for y, x in sample_pairs:
                if y not in df_all.columns or x not in df_all.columns:
                    continue

                series_y = np.log(df_all[y].dropna())
                series_x = np.log(df_all[x].dropna())
                common_idx = series_y.index.intersection(series_x.index)
                series_y = series_y.loc[common_idx]
                series_x = series_x.loc[common_idx]

                n = len(series_y)
                if n < lb:
                    continue

                strategy = RegimeAdaptiveStrategy(test_config)
                equity = 100.0
                active_position = 0
                rebalance_freq = test_config['rebalance_freq']
                leverage = test_config['leverage']

                vals_y = series_y.values
                vals_x = series_x.values
                prices_y = np.exp(vals_y)
                prices_x = np.exp(vals_x)

                for t in range(lb, n):
                    r_y = vals_y[t] - vals_y[t-1]
                    r_x = vals_x[t] - vals_x[t-1]

                    if active_position != 0:
                        raw_return = r_y - strategy.beta * r_x
                        outcome = active_position * raw_return
                        equity += equity * leverage * outcome

                    if (t - lb) % rebalance_freq == 0:
                        strategy.recalibrate(series_y.iloc[t-lb:t], series_x.iloc[t-lb:t])

                    new_pos = strategy.get_signal(prices_y[t], prices_x[t])
                    if new_pos != active_position:
                        equity -= equity * leverage * cost

                    active_position = new_pos
                    strategy.set_position(active_position)

                    if equity < 1.0:
                        break

                pair_ret = (equity / 100.0) - 1.0
                total_ret += pair_ret
                n_valid += 1

            results_grid[i, j] = (total_ret / max(n_valid, 1)) * 100
            print(f"  Lookback={lb:3d}, Cost={cost:.4f} => Avg Return: {results_grid[i,j]:.3f}%")

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(results_grid, cmap='RdYlGn', aspect='auto', origin='lower')

    ax.set_xticks(range(len(costs)))
    ax.set_xticklabels([f'{c*10000:.1f}' for c in costs])
    ax.set_yticks(range(len(lookbacks)))
    ax.set_yticklabels(lookbacks)
    ax.set_xlabel('Cost (bps)')
    ax.set_ylabel('Lookback (bars)')

    # Annotate cells
    for i in range(len(lookbacks)):
        for j in range(len(costs)):
            ax.text(j, i, f'{results_grid[i,j]:.2f}%', ha='center', va='center',
                    fontsize=9, color='black' if abs(results_grid[i,j]) < 2 else 'white')

    max_ret = results_grid.max()
    ax.set_title(f'Sensitivity Heatmap: Avg Return by Lookback × Cost (Max: {max_ret:.2f}%)')
    fig.colorbar(im, ax=ax, label='Avg Return %')

    plt.tight_layout()
    path = os.path.join(DIR_SENSITIVITY, "sensitivity_heatmap.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


# ============================================================
# MAIN BACKTEST WITH TELEMETRY
# ============================================================

def run_backtest():
    print("--- Starting Production Backtest ---")
    config = load_config()

    for d in [DIR_BACKTESTS, DIR_REGIMES, DIR_STRATEGY, DIR_PORTFOLIO, DIR_SENSITIVITY]:
        os.makedirs(d, exist_ok=True)

    # 1. Get Data
    pairs = config['pairs']
    all_tickers = []
    for p in pairs:
        all_tickers.extend(p)
    all_tickers = list(set(all_tickers))

    print("Fetching historical data...")
    df_all = get_historical_data(all_tickers, days=config['data_days'], interval=config['data_interval'])

    if df_all is None or df_all.empty:
        print("CRITICAL: No data.")
        return

    portfolio_equity = pd.Series(0.0, index=df_all.index)
    valid_pairs = 0

    config['lookback'] = 200
    REBALANCE_FREQ = config['rebalance_freq']
    LOOKBACK = config['lookback']
    LEVERAGE = config['leverage']
    MIN_PROB_CALM = config['min_prob_calm']

    results = {}

    for y, x in pairs:
        pair_name = f"{y}-{x}"
        print(f"Testing {pair_name}...")
        if y not in df_all.columns or x not in df_all.columns:
            print("  Missing data.")
            continue

        series_y = np.log(df_all[y].dropna())
        series_x = np.log(df_all[x].dropna())
        common_idx = series_y.index.intersection(series_x.index)
        series_y = series_y.loc[common_idx]
        series_x = series_x.loc[common_idx]

        n = len(series_y)
        if n < LOOKBACK:
            continue

        strategy = RegimeAdaptiveStrategy(config)

        equity_curve = [100.0] * n
        active_position = 0

        # Telemetry arrays (for charts)
        spreads = [0.0] * n
        mu_ous = [0.0] * n
        thresholds_arr = [None] * n
        prob_calms = [0.5] * n
        hmm_states = [0] * n  # 0=calm, 1=volatile

        vals_y = series_y.values
        vals_x = series_x.values
        prices_y = np.exp(vals_y)
        prices_x = np.exp(vals_x)

        for t in range(LOOKBACK, n):
            # 1. PnL from Previous Step
            r_y = vals_y[t] - vals_y[t-1]
            r_x = vals_x[t] - vals_x[t-1]

            step_pnl = 0.0
            if active_position != 0:
                raw_return = r_y - strategy.beta * r_x
                outcome = active_position * raw_return
                dollar_change = equity_curve[t-1] * LEVERAGE * outcome
                step_pnl += dollar_change

            equity_curve[t] = equity_curve[t-1] + step_pnl

            # 2. Recalibrate (Periodically)
            if (t - LOOKBACK) % REBALANCE_FREQ == 0:
                hist_y_slice = series_y.iloc[t-LOOKBACK : t]
                hist_x_slice = series_x.iloc[t-LOOKBACK : t]
                strategy.recalibrate(hist_y_slice, hist_x_slice)

            # Record telemetry
            curr_spread = vals_y[t] - (strategy.beta * vals_x[t] + strategy.alpha)
            spreads[t] = curr_spread
            mu_ous[t] = strategy.mu_ou
            thresholds_arr[t] = strategy.threshold
            prob_calms[t] = strategy.prob_calm

            # Determine HMM state for this point (calm=0, volatile=1)
            hmm_states[t] = 0 if strategy.prob_calm >= MIN_PROB_CALM else 1

            # 3. Signal
            new_pos = strategy.get_signal(prices_y[t], prices_x[t])

            if new_pos != active_position:
                cost = equity_curve[t] * LEVERAGE * config['cost_bps']
                equity_curve[t] -= cost

            active_position = new_pos
            strategy.set_position(active_position)

            if equity_curve[t] < 1.0:
                equity_curve[t] = 1.0
                break

        # Fill pre-lookback telemetry with first valid values
        for t in range(LOOKBACK):
            spreads[t] = spreads[LOOKBACK]
            mu_ous[t] = mu_ous[LOOKBACK]
            prob_calms[t] = prob_calms[LOOKBACK]
            hmm_states[t] = hmm_states[LOOKBACK]

        # Store Result
        eq_series = pd.Series(equity_curve, index=series_y.index)
        results[pair_name] = eq_series

        ret = (equity_curve[-1] / 100.0) - 1.0
        print(f"  > {pair_name}: {ret*100:.2f}%")

        # --- Generate per-pair charts ---
        plot_idx = series_y.index

        plot_equity_spread_overlay(pair_name, plot_idx, equity_curve, spreads,
                                   mu_ous, prob_calms, MIN_PROB_CALM)

        plot_regime_scatter(pair_name, plot_idx, spreads, hmm_states)

        plot_strategy_detail(pair_name, plot_idx, equity_curve, spreads,
                             mu_ous, thresholds_arr, prob_calms, MIN_PROB_CALM)

        # Valid pairs aggregation
        aligned_eq = eq_series.reindex(df_all.index, method='ffill').fillna(100.0)
        portfolio_equity += aligned_eq
        valid_pairs += 1

    if valid_pairs > 0:
        start_val = portfolio_equity.iloc[0]
        if start_val > 0:
            portfolio_equity = (portfolio_equity / start_val) * 100.0

        print("\n--- Benchmark Results ---")
        final_val = portfolio_equity.iloc[-1]
        print(f"Final Portfolio Equity: {final_val:.2f}")
        total_ret = (final_val / 100.0) - 1.0
        print(f"Total Return: {total_ret*100:.2f}%")

        # Portfolio equity chart
        plt.figure(figsize=(10, 6))
        portfolio_equity.plot(title="Production System Benchmark")
        plt.ylabel("Equity")
        plt.grid(True, alpha=0.3)
        path = os.path.join(DIR_PORTFOLIO, "benchmark_production.png")
        plt.savefig(path, dpi=120)
        plt.close()
        print(f"Saved {path}")

        # Sensitivity heatmap
        plot_sensitivity_heatmap(config, df_all, pairs)
    else:
        print("No valid pairs.")

if __name__ == "__main__":
    run_backtest()
