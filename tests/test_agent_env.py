"""
tests/test_agent_env.py — Basic sanity checks for agent and environment.
Run with: pytest tests/
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.environment import TradingEnvironment
from src.agent import DQNAgent
from src.model import DQNetwork


def _make_dummy_df(n: int = 200) -> pd.DataFrame:
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
    prices = np.maximum(prices, 1.0)
    return pd.DataFrame({
        "open":   prices * (1 + np.random.uniform(-0.005, 0.005, n)),
        "high":   prices * (1 + np.random.uniform(0.0,   0.01,  n)),
        "low":    prices * (1 - np.random.uniform(0.0,   0.01,  n)),
        "close":  prices,
        "volume": np.random.randint(100_000, 1_000_000, n).astype(float),
    })


class TestTradingEnvironment:
    def setup_method(self):
        self.df = _make_dummy_df()
        self.env = TradingEnvironment(self.df, config={"window_size": 10})

    def test_reset_returns_correct_shape(self):
        state = self.env.reset()
        assert state.shape == (self.env.state_size,)
        assert np.isfinite(state).all()

    def test_step_hold(self):
        self.env.reset()
        state, reward, done, info = self.env.step(TradingEnvironment.HOLD)
        assert state.shape == (self.env.state_size,)
        assert isinstance(reward, float)
        assert isinstance(done, bool)
        assert "portfolio_value" in info

    def test_step_buy_reduces_balance(self):
        self.env.reset()
        initial_balance = self.env.balance
        self.env.step(TradingEnvironment.BUY)
        assert self.env.balance < initial_balance or self.env.shares_held > 0

    def test_full_episode(self):
        state = self.env.reset()
        steps = 0
        while True:
            action = np.random.randint(0, 3)
            state, reward, done, info = self.env.step(action)
            steps += 1
            if done:
                break
        assert steps > 0
        metrics = self.env.get_metrics()
        assert "total_return" in metrics
        assert "sharpe_ratio" in metrics
        assert "max_drawdown" in metrics

    def test_portfolio_value_non_negative(self):
        state = self.env.reset()
        while True:
            state, _, done, info = self.env.step(TradingEnvironment.BUY)
            assert info["portfolio_value"] >= 0
            if done:
                break


class TestDQNetwork:
    def test_forward_pass(self):
        import torch
        net = DQNetwork(state_size=50, action_size=3)
        x = torch.randn(8, 50)
        q = net(x)
        assert q.shape == (8, 3)
        assert torch.isfinite(q).all()

    def test_output_range(self):
        import torch
        net = DQNetwork(state_size=30, action_size=3)
        x = torch.randn(16, 30)
        q = net(x)
        # Q-values should be finite and not all identical
        assert q.std().item() > 0


class TestDQNAgent:
    def setup_method(self):
        self.df = _make_dummy_df()
        self.env = TradingEnvironment(self.df, config={"window_size": 10})
        self.agent = DQNAgent(state_size=self.env.state_size)

    def test_act_returns_valid_action(self):
        state = self.env.reset()
        action = self.agent.act(state)
        assert action in [0, 1, 2]

    def test_act_greedy(self):
        state = self.env.reset()
        action = self.agent.act(state, training=False)
        assert action in [0, 1, 2]

    def test_replay_returns_none_when_buffer_empty(self):
        result = self.agent.replay()
        assert result is None

    def test_replay_returns_loss_after_buffer_fill(self):
        state = self.env.reset()
        for _ in range(100):
            action = self.agent.act(state)
            next_state, reward, done, _ = self.env.step(action)
            self.agent.remember(state, action, reward, next_state, done)
            state = next_state if not done else self.env.reset()

        # Override batch size for test
        self.agent.batch_size = 32
        loss = self.agent.replay()
        assert loss is not None
        assert loss >= 0

    def test_epsilon_decay(self):
        initial_epsilon = self.agent.epsilon
        state = self.env.reset()
        for _ in range(200):
            action = self.agent.act(state)
            next_state, reward, done, _ = self.env.step(action)
            self.agent.remember(state, action, reward, next_state, done)
            self.agent.replay()
            state = next_state if not done else self.env.reset()
        assert self.agent.epsilon < initial_epsilon

    def test_save_load(self, tmp_path):
        path = str(tmp_path / "model.pt")
        self.agent.save(path)
        new_agent = DQNAgent(state_size=self.env.state_size)
        new_agent.load(path)
        assert abs(new_agent.epsilon - self.agent.epsilon) < 1e-6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
