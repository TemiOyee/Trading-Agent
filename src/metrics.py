import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import List


def plot_training_results(
    episode_rewards: List[float],
    portfolio_values: List[float],
    sharpe_ratios: List[float],
    max_drawdowns: List[float],
    losses: List[float],
    save_path: str = "results/training_results.png",
):
    """
    Comprehensive training dashboard — 5-panel plot matching the metrics that matter in finance.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 12), facecolor="#0d1117")
    fig.suptitle(
        "DQN Trading Agent — Training Dashboard",
        fontsize=18,
        color="#e6edf3",
        fontweight="bold",
        y=0.98,
    )

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)
    axes = [
        fig.add_subplot(gs[0, :]),   # Full-width: portfolio value
        fig.add_subplot(gs[1, 0]),   # Sharpe ratio
        fig.add_subplot(gs[1, 1]),   # Max drawdown
        fig.add_subplot(gs[2, 0]),   # Episode rewards
        fig.add_subplot(gs[2, 1]),   # Training loss
    ]

    style = {
        "facecolor": "#161b22",
        "grid_color": "#30363d",
        "text_color": "#8b949e",
        "title_color": "#e6edf3",
    }

    datasets = [
        (portfolio_values, "Portfolio Value ($)", "#58a6ff", "Portfolio Value over Episodes"),
        (sharpe_ratios,    "Sharpe Ratio",        "#3fb950", "Sharpe Ratio (Annualised)"),
        (max_drawdowns,    "Max Drawdown",         "#f85149", "Maximum Drawdown"),
        (episode_rewards,  "Total Reward",         "#d2a8ff", "Episode Reward"),
        (losses,           "Huber Loss",           "#ffa657", "Training Loss"),
    ]

    for ax, (data, ylabel, color, title) in zip(axes, datasets):
        ax.set_facecolor(style["facecolor"])
        ax.tick_params(colors=style["text_color"])
        for spine in ax.spines.values():
            spine.set_edgecolor(style["grid_color"])
        ax.grid(color=style["grid_color"], linestyle="--", linewidth=0.5, alpha=0.7)
        ax.set_title(title, color=style["title_color"], fontsize=11, pad=8)
        ax.set_ylabel(ylabel, color=style["text_color"], fontsize=9)
        ax.set_xlabel("Episode", color=style["text_color"], fontsize=9)

        episodes = np.arange(len(data))
        ax.plot(episodes, data, color=color, linewidth=0.8, alpha=0.5)

        # Smoothed overlay
        if len(data) > 20:
            window = max(10, len(data) // 20)
            smoothed = np.convolve(data, np.ones(window) / window, mode="valid")
            smooth_ep = np.arange(window - 1, len(data))
            ax.plot(smooth_ep, smoothed, color=color, linewidth=2.0, label="Smoothed")
            ax.legend(fontsize=8, facecolor=style["facecolor"], labelcolor=style["text_color"], framealpha=0.8)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Plot] Training dashboard saved → {save_path}")


def plot_backtest(
    prices: np.ndarray,
    portfolio_history: List[float],
    actions: List[int],
    initial_balance: float,
    save_path: str = "results/backtest.png",
):
    """Plot backtest performance vs buy-and-hold benchmark."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    buy_and_hold = prices / prices[0] * initial_balance

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), facecolor="#0d1117", gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle("DQN Agent — Backtest vs Buy & Hold", fontsize=15, color="#e6edf3", fontweight="bold")

    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        ax.grid(color="#30363d", linestyle="--", linewidth=0.5, alpha=0.7)

    steps = np.arange(len(portfolio_history))

    ax1.plot(steps, portfolio_history, color="#58a6ff", linewidth=1.8, label="DQN Agent")
    ax1.plot(steps, buy_and_hold[: len(portfolio_history)], color="#8b949e", linewidth=1.2, linestyle="--", label="Buy & Hold")
    ax1.axhline(initial_balance, color="#f85149", linewidth=0.8, linestyle=":", alpha=0.8, label="Initial Capital")
    ax1.set_ylabel("Portfolio Value ($)", color="#8b949e")
    ax1.set_title("Portfolio Performance", color="#e6edf3", fontsize=11)
    ax1.legend(facecolor="#161b22", labelcolor="#e6edf3", framealpha=0.9)

    # Action markers
    actions_arr = np.array(actions)
    buy_steps = np.where(actions_arr == 1)[0]
    sell_steps = np.where(actions_arr == 2)[0]

    if len(buy_steps):
        ax2.scatter(buy_steps, prices[buy_steps], marker="^", color="#3fb950", s=20, alpha=0.7, label="Buy", zorder=5)
    if len(sell_steps):
        ax2.scatter(sell_steps, prices[sell_steps], marker="v", color="#f85149", s=20, alpha=0.7, label="Sell", zorder=5)
    ax2.plot(steps, prices[: len(steps)], color="#8b949e", linewidth=0.9, alpha=0.6)
    ax2.set_ylabel("Price ($)", color="#8b949e")
    ax2.set_xlabel("Time Step", color="#8b949e")
    ax2.set_title("Trade Signals on Price", color="#e6edf3", fontsize=11)
    ax2.legend(facecolor="#161b22", labelcolor="#e6edf3", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Plot] Backtest chart saved → {save_path}")


def print_metrics_table(metrics: dict, label: str = "Episode"):
    """Pretty-print performance metrics to stdout."""
    line = "─" * 50
    print(f"\n{line}")
    print(f"  {label} Performance Metrics")
    print(line)
    for key, value in metrics.items():
        if isinstance(value, float):
            if "return" in key or "drawdown" in key:
                print(f"  {key:<25} {value:>10.2%}")
            else:
                print(f"  {key:<25} {value:>10.4f}")
        else:
            print(f"  {key:<25} {value:>10}")
    print(line)
