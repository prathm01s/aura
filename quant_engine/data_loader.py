import yfinance as yf
import pandas as pd
import numpy as np

def get_historical_data(tickers, days=730, interval="1h"):
    print(f"Downloading data for {tickers}...")
    try:
        data = yf.download(tickers, period=f"{days}d", interval=interval, progress=False, threads=False, group_by='ticker', auto_adjust=False)
        clean_data = pd.DataFrame()
        
        for t in tickers:
            if (t, 'Adj Close') in data.columns:
                series = data[(t, 'Adj Close')]
            elif (t, 'Close') in data.columns:
                series = data[(t, 'Close')]
            elif 'Adj Close' in data.columns and isinstance(data.columns, pd.Index) and not isinstance(data.columns, pd.MultiIndex):
                return data['Adj Close'] if 'Adj Close' in data.columns else data['Close']
            else:
                try:
                    series = data[t]['Adj Close']
                except:
                    series = data[t]['Close']
            clean_data[t] = series
            
        clean_data = clean_data.dropna()
        return clean_data
    except Exception as e:
        print(f"Error downloading data: {e}")
        return None
