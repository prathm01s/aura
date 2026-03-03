import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller
import warnings
import traceback

warnings.filterwarnings("ignore")

TICKERS = [
    'AAPL', 'MSFT', 'NVDA', 'AMD', 'GOOG', 'GOOGL', 'META', 'TSLA', 'CRM', 'ADBE', 'ORCL', 'INTC', 'QCOM',
    'JPM', 'BAC', 'WFC', 'C', 'GS', 'MS', 'BLK', 'AXP', 'V', 'MA',
    'XOM', 'CVX', 'COP', 'EOG', 'OXY', 'SLB', 'MPC',
    'UNH', 'JNJ', 'LLY', 'MRK', 'PFE', 'ABBV',
    'PG', 'KO', 'PEP', 'WMT', 'COST', 'MCD',
    'SPY', 'QQQ', 'IWM', 'XLK', 'XLE', 'XLF'
]

PERIOD = "730d"
INTERVAL = "1h"

def get_hurst_exponent(time_series):
    try:
        lags = range(2, 100)
        tau = [np.sqrt(np.std(np.subtract(time_series[lag:], time_series[:-lag]))) for lag in lags]
        poly = np.polyfit(np.log(lags), np.log(tau), 1)
        return poly[0] * 2.0
    except:
        return 0.5

def fetch_data():
    print(f"Downloading data for {len(TICKERS)} tickers...")
    try:
        data = yf.download(TICKERS, period=PERIOD, interval=INTERVAL, progress=False, auto_adjust=False)
        
        if isinstance(data.columns, pd.MultiIndex):
            try: df = data['Adj Close'].copy()
            except KeyError: df = data['Close'].copy()
        else:
            df = data[['Adj Close']].copy() if 'Adj Close' in data.columns else data[['Close']].copy()
            
        df = df.dropna(axis=1, how='all').dropna()
        print(f"Data Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Download Error: {e}")
        return pd.DataFrame()

def scan_universe():
    df = fetch_data()
    if df.empty: return

    df_log = np.log(df)
    
    print("Running Correlation Scan...")
    corr_matrix = df_log.corr()
    
    corr_pairs = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)).stack()
    high_corr = corr_pairs[corr_pairs > 0.90] 
    
    print(f"Found {len(high_corr)} pairs with correlation > 0.90")
    
    results = []
    
    print("Running Cointegration & Hurst Scan...")
    count = 0
    for idx, corr_val in high_corr.items():
        y_ticker, x_ticker = idx
        count += 1
        
        if count % 10 == 0: print(f"Processing pair {count}/{len(high_corr)}...")

        Y = df_log[y_ticker]
        X = df_log[x_ticker]
        
        try:
            score, p_value, _ = coint(Y, X)
            
            if p_value < 0.05:
                model = sm.OLS(Y, sm.add_constant(X)).fit()
                beta = model.params[1]
                spread = Y - (beta * X + model.params[0])
                
                hurst = get_hurst_exponent(spread.values)
                
                results.append({
                    'Ticker_Y': y_ticker,
                    'Ticker_X': x_ticker,
                    'Correlation': corr_val,
                    'Coint_p': p_value,
                    'Hurst': hurst,
                    'Beta': beta
                })
        except:
            continue

    results_df = pd.DataFrame(results)
    
    if not results_df.empty:
        results_df = results_df[results_df['Hurst'] < 0.5].sort_values('Coint_p')
        
        print("\n--- TOP COINTEGRATED PAIRS ---")
        print(results_df.head(10))
        
        results_df.to_csv('automated_universe.csv', index=False)
        print("\nSaved automated_universe.csv")
    else:
        print("No valid pairs found.")

if __name__ == "__main__":
    scan_universe()
