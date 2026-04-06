import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path


def fetch_data(ticker: str, start: str, end: str, cache_dir: str = "data") -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance with local caching.

    Args:
        ticker: Stock symbol, e.g. 'AAPL'
        start: Start date 'YYYY-MM-DD'
        end: End date 'YYYY-MM-DD'
        cache_dir: Directory to cache CSV files

    Returns:
        DataFrame with columns: open, high, low, close, volume
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache_dir) / f"{ticker}_{start}_{end}.csv"

    if cache_path.exists():
        print(f"[Data] Loading cached data for {ticker}")
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return df

    print(f"[Data] Fetching {ticker} from Yahoo Finance ({start} → {end})")
    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

    if raw.empty:
        raise ValueError(f"No data returned for {ticker}. Check ticker and date range.")

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["open", "high", "low", "close", "volume"]
    df = df.dropna()

    df.to_csv(cache_path)
    print(f"[Data] Saved to {cache_path} ({len(df)} rows)")
    return df


def train_test_split(df: pd.DataFrame, train_ratio: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/test split (no shuffling for time-series)."""
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    print(f"[Data] Train: {len(train_df)} rows | Test: {len(test_df)} rows")
    return train_df, test_df


def add_noise(df: pd.DataFrame, noise_std: float = 0.001) -> pd.DataFrame:
    """
    Light price noise for data augmentation — prevents overfitting to exact price levels.
    Applied to OHLC only, not volume.
    """
    df = df.copy()
    for col in ["open", "high", "low", "close"]:
        noise = np.random.normal(0, noise_std, len(df))
        df[col] = df[col] * (1 + noise)
    return df
