[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TemiOyee/Trading-Agent/blob/main/DQN_Trading_Agent_Demo.ipynb)
# DQN Trading Agent

**500 training episodes. $10,000 simulated portfolio. One Deep Q-Network making every decision.**

An autonomous trading agent built with PyTorch and Yahoo Finance data. The agent observes market state through technical indicators and learns to buy, sell, or hold — with no human in the loop.

---

## Architecture

```
State (20-day window of 7 indicators + 2 portfolio features)
         │
         ▼
┌─────────────────────────────┐
│   Shared Feature Extractor  │   Linear → LayerNorm → ReLU (×2)
└──────────┬──────────────────┘
           │
    ┌──────┴──────┐
    ▼             ▼
  Value        Advantage
  Stream        Stream
  V(s)         A(s, a)
    │             │
    └──────┬──────┘
           ▼
    Q(s,a) = V(s) + A(s,a) − mean(A)   ← Dueling DQN
```

**Key design choices:**
- **Dueling DQN** — separates state-value from action-advantage for more stable updates
- **Double DQN** — uses online net to select actions, target net to evaluate them (reduces overestimation)
- **Experience Replay** — 50k buffer breaks correlation between consecutive transitions
- **Huber Loss** — robust to outlier rewards during early chaotic episodes

---

## Technical Stack

| Component | Tool |
|---|---|
| Neural network | PyTorch |
| Market data | Yahoo Finance API (`yfinance`) |
| Action space | Buy / Sell / Hold (discrete, 3 actions) |
| State space | 7 technical indicators × 20-day window + 2 portfolio features |
| Training signal | Shaped reward: return − drawdown penalty + Sharpe consistency bonus |

---

## State Features

The agent observes a 20-day rolling window of:

1. **Daily returns** — momentum signal
2. **SMA ratio** — price relative to 20-day moving average
3. **Bollinger Band position** — mean-reversion signal
4. **RSI (14-day)** — overbought/oversold indicator
5. **MACD** — trend-following signal
6. **Volume ratio** — unusual activity detection
7. **High-Low range** — volatility proxy

Plus two portfolio state features:
- Percentage of portfolio currently invested
- Running portfolio return (normalised)

---

## Reward Shaping

The reward function is **the most impactful design decision** in the entire system.

```python
reward = step_return × 100          # Primary: scaled P&L signal
       − drawdown × 5.0             # Penalty: protect peak capital
       + sharpe_bonus × 0.5         # Bonus: reward consistency
       − 0.01 (if traded)           # Friction: discourage churning
```

Rewards are clipped to `[-10, 10]` to stabilise early training.

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/dqn-trading-agent
cd dqn-trading-agent
pip install -r requirements.txt
```

### 2. Train the agent

```bash
# Default: AAPL, 500 episodes, $10k portfolio
python train.py

# Custom configuration
python train.py --ticker MSFT --episodes 500 --balance 10000 --augment
```

### 3. Evaluate on held-out test data

```bash
python evaluate.py --ticker AAPL --model checkpoints/best_model.pt
```

### 4. Run tests

```bash
pytest tests/ -v
```

---

## CLI Reference

### `train.py`

| Flag | Default | Description |
|---|---|---|
| `--ticker` | `AAPL` | Stock symbol |
| `--start` | `2018-01-01` | Training data start |
| `--end` | `2023-12-31` | Training data end |
| `--episodes` | `500` | Number of training episodes |
| `--balance` | `10000` | Initial portfolio ($) |
| `--window` | `20` | Lookback window (days) |
| `--save_dir` | `checkpoints/` | Checkpoint directory |
| `--save_freq` | `100` | Save every N episodes |
| `--augment` | `False` | Enable price noise augmentation |

### `evaluate.py`

| Flag | Default | Description |
|---|---|---|
| `--ticker` | `AAPL` | Stock symbol |
| `--model` | `checkpoints/best_model.pt` | Path to saved model |
| `--balance` | `10000` | Initial portfolio ($) |

---

## Training Observations

| Phase | Behaviour |
|---|---|
| Episodes 0–100 | Random exploration; chaotic buy/sell; portfolio haemorrhages |
| Episodes 100–200 | Loss curve begins stabilising; epsilon drops below 0.5 |
| Episodes 200–350 | Agent starts holding positions longer; Sharpe improves |
| Episodes 350–500 | Recognisable momentum patterns emerge; drawdowns reduce |

---

## Output Files

```
checkpoints/
├── best_model.pt           # Best Sharpe ratio checkpoint
├── checkpoint_ep100.pt     # Periodic checkpoints
└── final_model.pt          # End of training

results/
├── training_results.png    # 5-panel training dashboard
├── backtest.png            # Backtest vs buy-and-hold
└── training_history.json   # Raw metrics (all episodes)
```

---

## Project Structure

```
dqn-trading-agent/
├── src/
│   ├── agent.py            # DQNAgent with Double DQN + experience replay
│   ├── model.py            # Dueling DQNetwork (PyTorch)
│   ├── environment.py      # TradingEnvironment with reward shaping
│   ├── data_loader.py      # Yahoo Finance fetch + caching + augmentation
│   └── metrics.py          # Plotting and performance metrics
├── tests/
│   └── test_agent_env.py   # Pytest unit tests
├── train.py                # Training entrypoint
├── evaluate.py             # Backtest entrypoint
├── requirements.txt
└── README.md
```

---

## Key Learning: Reward Shaping > Architecture

The reward function matters more than network size or architecture. A naive reward of `portfolio_return` alone teaches the agent to:
- Over-trade (maximise transaction frequency)
- Ignore risk (no drawdown awareness)
- Optimise short-term at the expense of long-term consistency

The shaped reward above directly addresses each failure mode.

---

## Disclaimer

This project is for **educational and research purposes only**. It does not constitute financial advice. Past simulated performance does not predict future real-world results. Never trade with capital you cannot afford to lose.

---

## License

MIT
