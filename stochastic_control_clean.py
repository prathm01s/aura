import numpy as np
import scipy.integrate as integrate
from scipy.optimize import minimize_scalar
import pandas as pd
import matplotlib.pyplot as plt
import traceback
import os

SCANNER_DIR = os.path.join("results", "scanner")

def ou_mean_first_passage_time(a, b, theta, mu, sigma):
    
    def inner_integrand(y):
        return np.exp(-theta * (y - mu)**2 / sigma**2)
    
    def outer_integrand(x):
        inner_val, _ = integrate.quad(inner_integrand, mu - 10*sigma/np.sqrt(2*theta), x)
        return np.exp(theta * (x - mu)**2 / sigma**2) * inner_val

    val, _ = integrate.quad(outer_integrand, a, b)
    return (2 / sigma**2) * val

def objective_function(delta, theta, mu, sigma, cost):
    b = mu + delta
    a = mu
    
    profit = delta - cost
    
    if profit <= 0:
        return 1e9 
        
    duration = ou_mean_first_passage_time(a, b, theta, mu, sigma)
    
    if duration <= 0:
        return 1e9
        
    rate = profit / duration
    return -rate 

def optimize_ou_thresholds():
    try:
        calib = pd.read_csv('ms_gs_calibration.csv', index_col=0)
        regime_0 = calib.loc[0]
        
        theta = regime_0['theta']
        mu = regime_0['mu']
        sigma = regime_0['sigma']
        
        print(f"Optimizing for Regime 0: Theta={theta:.4f}, Sigma={sigma:.4f}")
        
        cost = 0.0002 * 2 
        
        res = minimize_scalar(
            objective_function, 
            bounds=(cost * 1.1, sigma * 4 / np.sqrt(2*theta) * 3), 
            args=(theta, mu, sigma, cost),
            method='bounded'
        )
        
        optimal_delta = res.x
        optimal_rate = -res.fun
        
        print(f"\n--- OPTIMAL STOCHASTIC CONTROL ---")
        print(f"Optimal Entry Delta: {optimal_delta:.5f}")
        print(f"Optimal Entry Price: {mu + optimal_delta:.5f} / {mu - optimal_delta:.5f}")
        print(f"Optimal Exit Price:  {mu:.5f}")
        print(f"Max Profit Rate:     {optimal_rate:.6f} per year")
        
        eq_std = sigma / np.sqrt(2 * theta)
        z_score = optimal_delta / eq_std
        print(f"Optimal Z-Score:     {z_score:.4f} sigma")
        
        duration = ou_mean_first_passage_time(mu, mu + optimal_delta, theta, mu, sigma)
        print(f"Expected Duration:   {duration * 252 * 6.5:.2f} hours") 
        
        deltas = np.linspace(cost * 1.1, optimal_delta * 2, 50)
        rates = [-objective_function(d, theta, mu, sigma, cost) for d in deltas]
        
        os.makedirs(SCANNER_DIR, exist_ok=True)

        plt.figure(figsize=(10, 6))
        plt.plot(deltas, rates, label='Profit Rate')
        plt.axvline(optimal_delta, color='r', linestyle='--', label=f'Optimal: {optimal_delta:.4f}')
        plt.title("Objective Function: Expected Return per Unit Time")
        plt.xlabel("Entry Threshold (Distance from Mean)")
        plt.ylabel("Profit per Year")
        plt.legend()
        plt.savefig(os.path.join(SCANNER_DIR, 'stochastic_optimization.png'))
        print(f"Saved {SCANNER_DIR}/stochastic_optimization.png")
        
        pd.Series({
            'optimal_delta': optimal_delta,
            'optimal_z': z_score,
            'expected_duration_hours': duration * 252 * 6.5,
            'profit_rate': optimal_rate
        }).to_csv(os.path.join(SCANNER_DIR, 'optimal_thresholds.csv'))

    except Exception:
        traceback.print_exc()

if __name__ == "__main__":
    optimize_ou_thresholds()
