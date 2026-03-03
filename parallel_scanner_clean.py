import pandas as pd
import numpy as np
import yfinance as yf
from statsmodels.tsa.stattools import coint
from concurrent.futures import ProcessPoolExecutor
import itertools
import warnings
from functools import partial

warnings.filterwarnings("ignore")

TICKERS = [
    'AAPL', 'MSFT', 'NVDA', 'AMD', 'GOOG', 'GOOGL', 'META', 'TSLA', 'CRM', 'ADBE', 'ORCL', 'INTC', 'QCOM', 'CSCO', 'TXN', 'IBM', 'AMAT', 'LRCX', 'MU', 'ADI',
    'JPM', 'BAC', 'WFC', 'C', 'GS', 'MS', 'BLK', 'AXP', 'V', 'MA', 'SCHW', 'SPGI', 'PNC', 'TFC', 'USB', 'COF', 'MET',
    'XOM', 'CVX', 'COP', 'EOG', 'OXY', 'SLB', 'MPC', 'VLO', 'PSX', 'HAL', 'KMI', 'WMB',
    'UNH', 'JNJ', 'LLY', 'MRK', 'PFE', 'ABBV', 'TMO', 'DHR', 'ABT', 'BMY', 'AMGN', 'ISRG',
    'PG', 'KO', 'PEP', 'WMT', 'COST', 'MCD', 'NKE', 'PM', 'DIS', 'HD', 'SBUX', 'LOW', 'TGT',
    'CAT', 'DE', 'HON', 'MMM', 'GE', 'UNP', 'LIN', 'SHW', 'FCX', 'NEM',
    'SPY', 'QQQ', 'IWM', 'XLK', 'XLE', 'XLF', 'XLV', 'XLY', 'XLP', 'XLI', 'GLD', 'SLV', 'GDX'
]

def analyze_pair(pair_tuple, data):
    s1, s2 = pair_tuple
    try:
        series1 = np.log(data[s1].dropna())
        series2 = np.log(data[s2].dropna())
        
        common_idx = series1.index.intersection(series2.index)
        if len(common_idx) < 500: return None
        
        y = series1.loc[common_idx]
        x = series2.loc[common_idx]
        
        corr = y.corr(x)
        if corr < 0.85: return None
        
        score, pvalue, _ = coint(y, x)
        if pvalue > 0.05: return None
        
        return {"Pair": f"{s1}/{s2}", "P-Value": pvalue, "Corr": corr}
    except:
        return None

def run_scan():
    print(f"--- Starting Parallel Universe Scan ({len(TICKERS)} tickers) ---")
    
    print("Downloading data...")
    try:
        data = yf.download(TICKERS, period="730d", interval="1h", progress=False, auto_adjust=False)
        
        if isinstance(data.columns, pd.MultiIndex):
            try: df = data['Adj Close'].copy()
            except KeyError: df = data['Close'].copy()
        else:
            df = data[['Adj Close']].copy() if 'Adj Close' in data.columns else data[['Close']].copy()
            
        df = df.dropna(axis=1, how='all')
        valid_tickers = df.columns.tolist()
        print(f"Successfully loaded {len(valid_tickers)} tickers.")
        
    except Exception as e:
        print(f"Download Failed: {e}")
        return

    pairs = list(itertools.combinations(valid_tickers, 2))
    print(f"Analyzing {len(pairs)} pairs...")
    
    results = []
    
    with ProcessPoolExecutor(max_workers=4) as executor:
        analyze_partial = partial(analyze_pair, data=df)
        
        for i, res in enumerate(executor.map(analyze_partial, pairs)):
            if res:
                results.append(res)
            if i % 500 == 0 and i > 0:
                print(f"Processed {i} pairs...")

    if results:
        results_df = pd.DataFrame(results).sort_values("P-Value")
        print("\n--- TOP CANDIDATES ---")
        print(results_df.head(10))
        results_df.to_csv("large_universe_candidates.csv", index=False)
        print(f"\nSaved {len(results_df)} candidates to large_universe_candidates.csv")
    else:
        print("No candidates found.")

if __name__ == "__main__":
    run_scan()
