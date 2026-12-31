import numpy as np
from scipy.stats import norm

def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def monte_carlo_call(S, K, T, r, sigma, simulations=100000):
    np.random.seed(42)
    Z = np.random.standard_normal(simulations)
    ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoff = np.maximum(ST - K, 0)
    return np.exp(-r * T) * np.mean(payoff)

if __name__ == "__main__":
    S, K, T, r, sigma = 100.0, 105.0, 1.0, 0.05, 0.2
    print(f"Black-Scholes Price: {black_scholes_call(S, K, T, r, sigma):.4f}")
    print(f"Monte Carlo Price:   {monte_carlo_call(S, K, T, r, sigma):.4f}")
