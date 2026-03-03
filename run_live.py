import json
import time
import pandas as pd
import numpy as np
from quant_engine.strategy import RegimeAdaptiveStrategy
from quant_engine.data_loader import get_historical_data
from quant_engine.serialization import StateManager
import os
import datetime

def load_config(path="config.json"):
    with open(path, 'r') as f:
        return json.load(f)

def run_live():
    # 1. Load Config & State
    try:
        config = load_config()
    except FileNotFoundError:
        print("Error: config.json not found.")
        return

    state_mgr = StateManager(config.get("state_file", "strategy_state.json"))
    saved_state = state_mgr.load()
    
    print(f"--- Starting Live Trading Engine ({datetime.datetime.now()}) ---")
    
    # 2. Initialize Strategies for each pair
    pairs = config['pairs']
    strategies = {}
    
    for pair in pairs:
        pair_key = f"{pair[0]}-{pair[1]}"
        strategy = RegimeAdaptiveStrategy(config)
        
        # Load State if exists
        if pair_key in saved_state:
            strategy.set_state(saved_state[pair_key])
            print(f"Restored state for {pair_key}: Pos={strategy.position}, Beta={strategy.beta:.4f}")
        else:
            print(f"Initialized new strategy for {pair_key}")
            
        strategies[pair_key] = strategy

    # 3. Execution Loop (Mock: Single Iteration for Demonstration/Cron usage)
    # In a real daemon, this would be a while True loop with sleep.
    # For now, we perform ONE "On Bar" update.
    
    all_tickers = []
    for p in pairs:
        all_tickers.extend(p)
    all_tickers = list(set(all_tickers))
    
    # Get Data (Live + Lookback)
    # Fetching 730 days to ensure enough history for recalibration
    # In production, you might maintain a local DB and only fetch recent.
    print("Fetching market data...")
    df_all = get_historical_data(all_tickers, days=config['data_days'], interval=config['data_interval'])
    
    if df_all is None or df_all.empty:
        print("CRITICAL: No data received.")
        return

    # Update Each Pair
    current_state_export = {}
    
    for pair in pairs:
        y, x = pair
        pair_key = f"{y}-{x}"
        strategy = strategies[pair_key]
        
        if y not in df_all.columns or x not in df_all.columns:
            print(f"Skipping {pair_key}: Missing data")
            current_state_export[pair_key] = strategy.get_state()
            continue
            
        # Get History
        hist_y = np.log(df_all[y].dropna())
        hist_x = np.log(df_all[x].dropna())
        
        # Align
        common_idx = hist_y.index.intersection(hist_x.index)
        hist_y = hist_y.loc[common_idx]
        hist_x = hist_x.loc[common_idx]
        
        if len(hist_y) < config['lookback']:
            print(f"Skipping {pair_key}: Insufficient history ({len(hist_y)})")
            continue
            
        # Check if we need to Recalibrate
        # Simple Logic: Recalibrate at every step in this "Live" mock? 
        # Or check time?
        # Let's recalibrate now to ensure fresh params.
        # print(f"Recalibrating {pair_key}...")
        strategy.recalibrate(hist_y, hist_x)
        
        # Get Signal for latest price
        latest_y = np.exp(hist_y.iloc[-1])
        latest_x = np.exp(hist_x.iloc[-1])
        
        prev_pos = strategy.position
        new_pos = strategy.get_signal(latest_y, latest_x)
        
        if new_pos != prev_pos:
            print(f"[{pair_key}] SIGNAL CHANGE: {prev_pos} -> {new_pos}")
            print(f"   Price Y: {latest_y:.2f}, Price X: {latest_x:.2f}")
            print(f"   Beta: {strategy.beta:.4f}, Alpha: {strategy.alpha:.4f}, Threshold: {strategy.threshold}")
            # Here: Send Order to Broker API
            strategy.set_position(new_pos)
        else:
            # print(f"[{pair_key}] No Change. Pos={strategy.position}")
            pass
            
        current_state_export[pair_key] = strategy.get_state()

    # 4. Save State
    state_mgr.save(current_state_export)
    print("--- Cycle Complete ---\n")

if __name__ == "__main__":
    run_live()
