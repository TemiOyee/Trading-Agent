"""
train.py — DQN Trading Agent Training Script
=============================================
Trains a Deep Q-Network agent over N episodes on historical price data.
Tracks Sharpe ratio, max drawdown, and cumulative return at each episode.

Usage:
    python train.py
    python train.py --ticker MSFT --episodes 500 --balance 10000
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.agent import DQNAgent
from src.data_loader import fetch_data, train_test_split, add_noise
from src.environment import TradingEnvironment
from src.metrics import plot_training_results, print_metrics_table


def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN Trading Agent")
    parser.add_argument("--ticker",    type=str,   default="AAPL",       help="Stock ticker symbol")
    parser.add_argument("--start",     type=str,   default="2018-01-01",  help="Training data start date")
    parser.add_argument("--end",       type=str,   default="2023-12-31",  help="Training data end date")
    parser.add_argument("--episodes",  type=int,   default=500,           help="Number of training episodes")
    parser.add_argument("--balance",   type=float, default=10_000.0,      help="Starting portfolio balance ($)")
    parser.add_argument("--window",    type=int,   default=20,            help="Lookback window size")
    parser.add_argument("--save_dir",  type=str,   default="checkpoints", help="Directory for model checkpoints")
    parser.add_argument("--save_freq", type=int,   default=100,           help="Save checkpoint every N episodes")
    parser.add_argument("--augment",   action="store_true",               help="Apply price noise augmentation")
    return parser.parse_args()


def train(args):
    print("\n" + "=" * 60)
    print("  DQN TRADING AGENT — TRAINING")
    print("=" * 60)
    print(f"  Ticker   : {args.ticker}")
    print(f"  Episodes : {args.episodes}")
    print(f"  Balance  : ${args.balance:,.0f}")
    print(f"  Window   : {args.window} days")
    print("=" * 60 + "\n")

    # ── Data ──────────────────────────────────────────────────────────
    df = fetch_data(args.ticker, args.start, args.end)
    train_df, test_df = train_test_split(df, train_ratio=0.8)

    env_config = {
        "initial_balance": args.balance,
        "window_size": args.window,
        "transaction_cost": 0.001,
    }

    env = TradingEnvironment(train_df, config=env_config)
    agent_config = {
        "gamma": 0.95,
        "epsilon_start": 1.0,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.995,
        "learning_rate": 0.0005,
        "batch_size": 64,
        "memory_size": 50_000,
        "target_update_freq": 10,
    }
    agent = DQNAgent(state_size=env.state_size, config=agent_config)

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    # ── Training loop ─────────────────────────────────────────────────
    history = {
        "rewards": [],
        "portfolio_values": [],
        "sharpe_ratios": [],
        "max_drawdowns": [],
        "losses": [],
        "epsilons": [],
    }

    best_sharpe = -np.inf
    t_start = time.time()

    for episode in range(1, args.episodes + 1):
        ep_df = add_noise(train_df) if args.augment else train_df
        if args.augment:
            env = TradingEnvironment(ep_df, config=env_config)

        state = env.reset()
        total_reward = 0.0
        ep_losses = []

        while True:
            action = agent.act(state, training=True)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.replay()
            if loss is not None:
                ep_losses.append(loss)
            state = next_state
            total_reward += reward
            if done:
                break

        metrics = env.get_metrics()
        avg_loss = np.mean(ep_losses) if ep_losses else 0.0

        history["rewards"].append(total_reward)
        history["portfolio_values"].append(metrics["portfolio_value"])
        history["sharpe_ratios"].append(metrics["sharpe_ratio"])
        history["max_drawdowns"].append(metrics["max_drawdown"])
        history["losses"].append(avg_loss)
        history["epsilons"].append(agent.epsilon)

        # Logging
        elapsed = time.time() - t_start
        print(
            f"[{episode:4d}/{args.episodes}] "
            f"Portfolio: ${metrics['portfolio_value']:>10,.2f} | "
            f"Return: {metrics['total_return']:>+7.2%} | "
            f"Sharpe: {metrics['sharpe_ratio']:>6.3f} | "
            f"Drawdown: {metrics['max_drawdown']:>5.2%} | "
            f"ε: {agent.epsilon:.3f} | "
            f"Loss: {avg_loss:.4f} | "
            f"Trades: {metrics['total_trades']:>4d} | "
            f"Elapsed: {elapsed:.0f}s"
        )

        # Save best model
        if metrics["sharpe_ratio"] > best_sharpe:
            best_sharpe = metrics["sharpe_ratio"]
            agent.save(f"{args.save_dir}/best_model.pt")

        # Periodic checkpoint
        if episode % args.save_freq == 0:
            agent.save(f"{args.save_dir}/checkpoint_ep{episode}.pt")

    # ── Post-training ─────────────────────────────────────────────────
    agent.save(f"{args.save_dir}/final_model.pt")

    with open("results/training_history.json", "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.items()}, f, indent=2)

    plot_training_results(
        episode_rewards=history["rewards"],
        portfolio_values=history["portfolio_values"],
        sharpe_ratios=history["sharpe_ratios"],
        max_drawdowns=history["max_drawdowns"],
        losses=history["losses"],
    )

    print_metrics_table(
        {
            "Final Portfolio Value": history["portfolio_values"][-1],
            "Best Sharpe Ratio": best_sharpe,
            "Final Epsilon": agent.epsilon,
            "Total Training Time": f"{(time.time()-t_start)/60:.1f} min",
        },
        label="Training Complete",
    )


if __name__ == "__main__":
    args = parse_args()
    Path("results").mkdir(exist_ok=True)
    train(args)
