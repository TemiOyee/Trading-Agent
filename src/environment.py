import numpy as np
import pandas as pd
from typing import Tuple


class TradingEnvironment:
    """
    Simulated trading environment with a $10,000 starting portfolio.

    State space: windowed technical indicators
    Action space: 0=Hold, 1=Buy, 2=Sell
    Reward: shaped return signal with risk penalties
    """

    HOLD = 0
    BUY = 1
    SELL = 2

    def __init__(self, df: pd.DataFrame, config: dict = None):
        cfg = config or {}
        self.initial_balance = cfg.get("initial_balance", 10_000.0)
        self.window_size = cfg.get("window_size", 20)
        self.transaction_cost = cfg.get("transaction_cost", 0.001)  # 0.1% per trade
        self.max_position_pct = cfg.get("max_position_pct", 1.0)    # allow full portfolio
        self.reward_scaling = cfg.get("reward_scaling", 100.0)

        self.df = df.reset_index(drop=True)
        self.prices = df["close"].values.astype(np.float32)
        self.features = self._build_features(df)
        self.state_size = self.features.shape[1] * self.window_size + 2  # +portfolio state

        self.reset()

    def _build_features(self, df: pd.DataFrame) -> np.ndarray:
        """Compute normalised technical indicator matrix."""
        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        volume = df["volume"].values

        # Returns
        returns = np.diff(close, prepend=close[0]) / (close + 1e-8)

        # Simple Moving Averages
        sma5 = pd.Series(close).rolling(5, min_periods=1).mean().values
        sma20 = pd.Series(close).rolling(20, min_periods=1).mean().values
        sma_ratio = (close / (sma20 + 1e-8)) - 1

        # Bollinger Bands
        rolling_std = pd.Series(close).rolling(20, min_periods=1).std().fillna(0).values
        bb_upper = sma20 + 2 * rolling_std
        bb_lower = sma20 - 2 * rolling_std
        bb_position = (close - bb_lower) / (bb_upper - bb_lower + 1e-8)

        # RSI
        rsi = self._compute_rsi(close, period=14)

        # MACD
        ema12 = pd.Series(close).ewm(span=12, adjust=False).mean().values
        ema26 = pd.Series(close).ewm(span=26, adjust=False).mean().values
        macd = (ema12 - ema26) / (close + 1e-8)

        # Volume ratio
        vol_ma = pd.Series(volume).rolling(20, min_periods=1).mean().values
        vol_ratio = volume / (vol_ma + 1e-8) - 1

        # High-Low range
        hl_range = (high - low) / (close + 1e-8)

        feat = np.column_stack([
            returns, sma_ratio, bb_position,
            rsi / 100.0, macd, vol_ratio, hl_range
        ]).astype(np.float32)

        # Clip extreme values
        feat = np.clip(feat, -5.0, 5.0)
        return feat

    @staticmethod
    def _compute_rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
        delta = np.diff(prices, prepend=prices[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        avg_gain = pd.Series(gain).ewm(span=period, adjust=False).mean().values
        avg_loss = pd.Series(loss).ewm(span=period, adjust=False).mean().values
        rs = avg_gain / (avg_loss + 1e-8)
        return 100 - (100 / (1 + rs))

    def reset(self) -> np.ndarray:
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.total_trades = 0
        self.peak_portfolio_value = self.initial_balance
        self.episode_returns = []
        self._prev_portfolio_value = self.initial_balance
        return self._get_state()

    def _portfolio_value(self) -> float:
        return self.balance + self.shares_held * self.prices[self.current_step]

    def _get_state(self) -> np.ndarray:
        window = self.features[self.current_step - self.window_size: self.current_step]
        flat = window.flatten()
        portfolio_value = self._portfolio_value()
        # Normalised portfolio state
        pct_invested = (self.shares_held * self.prices[self.current_step]) / (portfolio_value + 1e-8)
        portfolio_norm = (portfolio_value - self.initial_balance) / self.initial_balance
        return np.append(flat, [pct_invested, portfolio_norm]).astype(np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        current_price = self.prices[self.current_step]
        prev_value = self._portfolio_value()

        if action == self.BUY:
            max_shares = (self.balance * self.max_position_pct) / (current_price * (1 + self.transaction_cost))
            if max_shares >= 1:
                self.shares_held += max_shares
                self.balance -= max_shares * current_price * (1 + self.transaction_cost)
                self.total_trades += 1

        elif action == self.SELL:
            if self.shares_held > 0:
                proceeds = self.shares_held * current_price * (1 - self.transaction_cost)
                self.balance += proceeds
                self.shares_held = 0.0
                self.total_trades += 1

        self.current_step += 1
        done = self.current_step >= len(self.prices) - 1

        new_value = self._portfolio_value()
        step_return = (new_value - prev_value) / (prev_value + 1e-8)
        self.episode_returns.append(step_return)

        # Update peak for drawdown tracking
        self.peak_portfolio_value = max(self.peak_portfolio_value, new_value)

        reward = self._shape_reward(step_return, new_value, action)
        self._prev_portfolio_value = new_value

        info = {
            "portfolio_value": new_value,
            "balance": self.balance,
            "shares_held": self.shares_held,
            "total_trades": self.total_trades,
            "step": self.current_step,
        }

        return self._get_state(), reward, done, info

    def _shape_reward(self, step_return: float, portfolio_value: float, action: int) -> float:
        """
        Shaped reward balancing profit, drawdown penalty, and trade friction.
        This is the most impactful design decision in the entire system.
        """
        # Primary: scaled portfolio return
        reward = step_return * self.reward_scaling

        # Drawdown penalty
        drawdown = (self.peak_portfolio_value - portfolio_value) / (self.peak_portfolio_value + 1e-8)
        reward -= drawdown * 5.0

        # Reward Sharpe-like consistency
        if len(self.episode_returns) > 10:
            recent = self.episode_returns[-20:]
            mean_r = np.mean(recent)
            std_r = np.std(recent) + 1e-8
            reward += (mean_r / std_r) * 0.5

        # Small penalty for excessive trading (discourages churn)
        if action != self.HOLD:
            reward -= 0.01

        return float(np.clip(reward, -10.0, 10.0))

    def get_metrics(self) -> dict:
        """Compute episode-level performance metrics."""
        portfolio_value = self._portfolio_value()
        total_return = (portfolio_value - self.initial_balance) / self.initial_balance

        returns_arr = np.array(self.episode_returns)
        sharpe = 0.0
        if len(returns_arr) > 1 and returns_arr.std() > 0:
            sharpe = (returns_arr.mean() / returns_arr.std()) * np.sqrt(252)

        # Max drawdown
        cumulative = np.cumprod(1 + returns_arr)
        rolling_max = np.maximum.accumulate(cumulative)
        drawdowns = (rolling_max - cumulative) / (rolling_max + 1e-8)
        max_drawdown = drawdowns.max() if len(drawdowns) > 0 else 0.0

        return {
            "portfolio_value": portfolio_value,
            "total_return": total_return,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
            "total_trades": self.total_trades,
        }
