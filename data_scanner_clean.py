import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt
import traceback
import os

SCANNER_DIR = os.path.join("results", "scanner")

PAIRS = [
    ('GOOG', 'GOOGL'),
    ('AMD', 'NVDA'),
    ('CRM', 'ORCL'),
    ('JPM', 'BAC'),
    ('MS', 'GS'),
    ('XOM', 'CVX'),
    ('OXY', 'EOG'),
    ('KO', 'PEP'),
    ('MA', 'V')
]
PERIOD = "730d"
INTERVAL = "1h"

def get_data(tickers, period, interval):
    print(f"Downloading {tickers}...")
    try:
        data = yf.download(tickers, period=period, interval=interval)
        if 'Adj Close' in data.columns.get_level_values(0):
            df = data['Adj Close'].dropna()
        elif 'Close' in data.columns.get_level_values(0):
            df = data['Close'].dropna()
        else:
            df = data.xs('Close', axis=1, level=0).dropna()
        return df
    except Exception as e:
        print(f"Error: {e}")
        return pd.DataFrame()

def test_pair(df, ticker_y, ticker_x):
    try:
        Y = np.log(df[ticker_y])
        X = np.log(df[ticker_x])
        
        X_const = sm.add_constant(X)
        model = sm.OLS(Y, X_const).fit()
        beta = model.params[ticker_x]
        spread = Y - (beta * X + model.params['const'])
        
        adf = adfuller(spread)
        t_stat = adf[0]
        p_value = adf[1]
        
        return {
            'Pair': f"{ticker_y}/{ticker_x}",
            'Beta': beta,
            'ADF_t': t_stat,
            'ADF_p': p_value,
            'Spread': spread
        }
    except Exception as e:
        print(f"Failed {ticker_y}/{ticker_x}: {e}")
        return None

def run_scan():
    results = []
    best_spread = None
    best_pair_name = ""
    best_p = 1.0
    
    print("--- STARTING UNIVERSE SCAN ---")
    
    unique_tickers = list(set([t for pair in PAIRS for t in pair]))
    df_all = get_data(unique_tickers, PERIOD, INTERVAL)
    
    if df_all.empty:
        print("No data downloaded.")
        return

    for y, x in PAIRS:
        if y not in df_all.columns or x not in df_all.columns:
            print(f"Skipping {y}/{x} (Missing data)")
            continue
            
        res = test_pair(df_all, y, x)
        if res:
            print(f"{res['Pair']}: p={res['ADF_p']:.4f}, t={res['ADF_t']:.2f}")
            results.append({k:v for k,v in res.items() if k != 'Spread'})
            
            if res['ADF_p'] < best_p:
                best_p = res['ADF_p']
                best_spread = res['Spread']
                best_pair_name = res['Pair']
    
    os.makedirs(SCANNER_DIR, exist_ok=True)

    ranking_df = pd.DataFrame(results).sort_values('ADF_p')
    ranking_df.to_csv(os.path.join(SCANNER_DIR, 'universe_ranking.csv'), index=False)
    print("\n--- TOP 3 PAIRS ---")
    print(ranking_df.head(3))
    
    if best_spread is not None:
        best_spread.to_csv(os.path.join(SCANNER_DIR, 'best_spread.csv'))
        print(f"\nSaved best spread ({best_pair_name}) to {SCANNER_DIR}/best_spread.csv")
        
        plt.figure(figsize=(12, 6))
        best_spread.plot()
        plt.title(f"Best Spread: {best_pair_name} (p={best_p:.4f})")
        plt.axhline(best_spread.mean(), color='black', linestyle='--')
        plt.ylabel("Log Spread")
        plt.savefig(os.path.join(SCANNER_DIR, 'best_spread.png'))
        print(f"Saved {SCANNER_DIR}/best_spread.png")

if __name__ == "__main__":
    run_scan()
