"""
evaluate.py — Backtest a trained DQN agent on held-out test data
================================================================
Usage:
    python evaluate.py
    python evaluate.py --ticker AAPL --model checkpoints/best_model.pt
"""

import argparse
from pathlib import Path

import numpy as np

from src.agent import DQNAgent
from src.data_loader import fetch_data, train_test_split
from src.environment import TradingEnvironment
from src.metrics import plot_backtest, print_metrics_table


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DQN Trading Agent")
    parser.add_argument("--ticker",  type=str,   default="AAPL",                    help="Stock ticker")
    parser.add_argument("--start",   type=str,   default="2018-01-01",               help="Data start date")
    parser.add_argument("--end",     type=str,   default="2023-12-31",               help="Data end date")
    parser.add_argument("--balance", type=float, default=10_000.0,                   help="Initial portfolio balance")
    parser.add_argument("--window",  type=int,   default=20,                         help="Lookback window")
    parser.add_argument("--model",   type=str,   default="checkpoints/best_model.pt", help="Path to saved model")
    return parser.parse_args()


def evaluate(args):
    print("\n" + "=" * 60)
    print("  DQN TRADING AGENT — BACKTEST EVALUATION")
    print("=" * 60)

    df = fetch_data(args.ticker, args.start, args.end)
    _, test_df = train_test_split(df, train_ratio=0.8)

    env_config = {"initial_balance": args.balance, "window_size": args.window}
    env = TradingEnvironment(test_df, config=env_config)

    agent = DQNAgent(state_size=env.state_size)
    agent.load(args.model)

    state = env.reset()
    portfolio_history = [args.balance]
    actions_taken = []

    while True:
        action = agent.act(state, training=False)
        actions_taken.append(action)
        state, _, done, info = env.step(action)
        portfolio_history.append(info["portfolio_value"])
        if done:
            break

    metrics = env.get_metrics()

    # Buy-and-hold benchmark
    prices = test_df["close"].values
    bh_return = (prices[-1] / prices[args.window]) - 1
    bh_final = args.balance * (1 + bh_return)

    print_metrics_table(
        {
            "DQN Final Portfolio": metrics["portfolio_value"],
            "DQN Total Return": metrics["total_return"],
            "Buy & Hold Return": bh_return,
            "Buy & Hold Final": bh_final,
            "Alpha (DQN - B&H)": metrics["total_return"] - bh_return,
            "Sharpe Ratio": metrics["sharpe_ratio"],
            "Max Drawdown": metrics["max_drawdown"],
            "Total Trades": metrics["total_trades"],
        },
        label="Backtest Results",
    )

    Path("results").mkdir(exist_ok=True)
    plot_backtest(
        prices=prices,
        portfolio_history=portfolio_history,
        actions=actions_taken,
        initial_balance=args.balance,
        save_path="results/backtest.png",
    )

    action_counts = np.bincount(actions_taken, minlength=3)
    print(f"\n  Action breakdown: Hold={action_counts[0]} | Buy={action_counts[1]} | Sell={action_counts[2]}")


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
