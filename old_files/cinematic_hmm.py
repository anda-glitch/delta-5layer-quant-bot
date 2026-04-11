import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

THEME = {
    "BG":        "#0b0b0b",
    "PANEL_BG":  "#0e0e0e",
    "GRID":      "#1a1a1a",
    "GRID_ALT":  "#1f1f1f",
    "SPINE":     "#333333",
    "TEXT":      "#ffffff",
    "TEXT_DIM":  "#888888",
    "TEXT_SEC":  "#c0c0c0",
    "CYAN":      "#00f2ff",
    "GREEN":     "#00ff41",
    "RED":       "#ff0055",
    "MAGENTA":   "#ff1493",
    "ORANGE":    "#ff9800",
    "BLUE":      "#00bfff",
    "YELLOW":    "#ffcc00",
    "FONT":      "sans-serif",
}

STATE_COLORS = ["#00ff41", "#ff9800", "#ff0055"]

HMM = {
    "n_states": 3,
    "names": ["Bull", "Bear", "Crisis"],
    "means": np.array([0.0009, -0.0006, -0.0020]),
    "stds":  np.array([0.0080,  0.0145,  0.0310]),
    "trans": np.array([
        [0.970, 0.025, 0.005],
        [0.040, 0.945, 0.015],
        [0.020, 0.080, 0.900],
    ]),
    "init": np.array([0.7, 0.2, 0.1]),
}

def _hex_to_rgba(hexc, alpha=1.0):
    h = hexc.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, alpha)

def _style_2d(ax, xlabel=False):
    ax.set_facecolor(THEME["PANEL_BG"])
    for sp in ax.spines.values():
        sp.set_color(THEME["SPINE"]); sp.set_linewidth(0.6)
    ax.tick_params(axis="both", colors=THEME["TEXT_DIM"], labelsize=9, direction="in", length=4)
    ax.yaxis.grid(True, lw=0.3, alpha=0.4, color=THEME["GRID_ALT"])
    ax.xaxis.grid(False)
    if not xlabel:
        ax.tick_params(axis="x", labelbottom=False)

def run_forward(returns):
    n = len(returns)
    K = HMM["n_states"]
    log_emit = np.zeros((n, K))
    for k in range(K):
        log_emit[:, k] = (-0.5 * np.log(2 * np.pi * HMM["stds"][k] ** 2)
                          - (returns - HMM["means"][k]) ** 2 / (2 * HMM["stds"][k] ** 2))

    log_trans = np.log(HMM["trans"] + 1e-15)
    log_init  = np.log(HMM["init"] + 1e-15)

    log_alpha = np.full((n, K), -np.inf)
    log_alpha[0] = log_init + log_emit[0]
    for t in range(1, n):
        for j in range(K):
            log_alpha[t, j] = np.logaddexp.reduce(log_alpha[t - 1] + log_trans[:, j]) + log_emit[t, j]

    log_gamma = log_alpha
    log_gamma -= np.logaddexp.reduce(log_gamma, axis=1, keepdims=True)
    return np.exp(log_gamma)

def render_cinematic_plot(df_1h, equity_curve, out_path="Hidden_Markov_Regime.png"):
    print("Generating Cinematic HMM Visualizer...")
    
    # We slice to match the equity curve size if they differ
    prices = df_1h['close'].values
    # Align lengths
    min_len = min(len(prices), len(equity_curve))
    prices = prices[-min_len:]
    equity = np.array(equity_curve[-min_len:])
    
    returns = np.diff(np.log(prices + 1e-9))
    returns = np.concatenate([[0.0], returns])
    
    gamma = run_forward(returns)
    states = np.argmax(gamma, axis=1)
    t_arr = np.arange(min_len)

    K = HMM["n_states"]
    trans = HMM["trans"]
    names = HMM["names"]
    cur_state = int(states[-1])
    alpha_3d  = 0.88

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=THEME["BG"])
    gs = gridspec.GridSpec(4, 2, width_ratios=[1, 1.15], height_ratios=[1.2, 1, 1, 1.2],
                           hspace=0.30, wspace=0.28, left=0.05, right=0.97, top=0.86, bottom=0.06)

    # LEFT: 3D transition matrix bars
    ax = fig.add_subplot(gs[:, 0], projection="3d", computed_zorder=False)
    ax.set_facecolor(THEME["BG"])
    pane = (0.043, 0.043, 0.043, 1)
    ax.xaxis.set_pane_color(pane); ax.yaxis.set_pane_color(pane); ax.zaxis.set_pane_color(pane)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a._axinfo["grid"]["color"] = (0.1, 0.1, 0.1, 0.5)
        a._axinfo["grid"]["linewidth"] = 0.4

    xpos, ypos = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
    xpos = xpos.flatten().astype(float); ypos = ypos.flatten().astype(float)
    zpos = np.zeros(K * K)
    dx = dy = 0.65; xpos -= dx / 2; ypos -= dy / 2
    dz = trans.flatten()

    bar_colors, bar_edges = [], []
    for i in range(K):
        for j in range(K):
            base = STATE_COLORS[i]
            a = alpha_3d if i == cur_state else alpha_3d * 0.40
            bar_colors.append(_hex_to_rgba(base, a))
            bar_edges.append(_hex_to_rgba(THEME["CYAN"], 0.55))

    ax.bar3d(xpos, ypos, zpos, dx, dy, dz, color=bar_colors, edgecolor=bar_edges, linewidth=0.7, shade=True, zorder=1)

    for k in range(K * K):
        i, j = k // K, k % K
        label_alpha = 1.0 if i == cur_state else 0.55
        label_color = THEME["TEXT"] if i == cur_state else THEME["TEXT_DIM"]
        ax.text(xpos[k] + dx / 2, ypos[k] + dy / 2, dz[k] + 0.04, f"{dz[k]:.2f}",
                color=label_color, fontsize=9, ha="center", va="bottom", alpha=label_alpha)

    ax.set_xticks(np.arange(K)); ax.set_yticks(np.arange(K))
    ax.set_xticklabels(names, color=THEME["TEXT_DIM"], fontsize=10)
    ax.set_yticklabels(names, color=THEME["TEXT_DIM"], fontsize=10)
    ax.set_zlim(0, 1.15)
    ax.view_init(elev=32, azim=30)
    ax.set_title("Transition Matrix", fontsize=14, fontweight="bold", color=THEME["CYAN"], pad=8)

    # RIGHT: 4 panels
    yr_price = (prices.min() * 0.94, prices.max() * 1.06)
    yr_returns = (returns.min() * 0.9, returns.max() * 1.1)
    
    # Scale equity to base 100
    eq = equity / (equity[0] + 1e-9) * 100
    yr_equity = (eq.min() * 0.94, eq.max() * 1.06)

    # P1: Price + regime fill
    a1 = fig.add_subplot(gs[0, 1])
    _style_2d(a1)
    for s in range(K):
        if np.any(states == s):
            a1.fill_between(t_arr, yr_price[0], yr_price[1], where=(states == s), 
                          color=STATE_COLORS[s], alpha=0.13, step="mid", linewidth=0)
    a1.plot(t_arr, prices, color=THEME["TEXT"], lw=1.0)
    a1.set_xlim(0, min_len); a1.set_ylim(*yr_price)
    a1.set_title("Price + HMM Regime", fontsize=11, fontweight="bold", color=THEME["TEXT_SEC"], loc="left", pad=4)

    # P2: Returns barcode
    a2 = fig.add_subplot(gs[1, 1])
    _style_2d(a2)
    cols = [STATE_COLORS[s] for s in states]
    a2.vlines(t_arr, 0, returns, colors=cols, linewidth=0.7, alpha=0.85)
    a2.axhline(0, color=THEME["SPINE"], lw=0.5, alpha=0.5)
    a2.set_xlim(0, min_len); a2.set_ylim(*yr_returns)
    a2.set_title("Returns", fontsize=11, fontweight="bold", color=THEME["TEXT_SEC"], loc="left", pad=4)

    # P3: Smoothed probs
    a3 = fig.add_subplot(gs[2, 1])
    _style_2d(a3)
    a3.stackplot(t_arr, gamma[:, 0], gamma[:, 1], gamma[:, 2], colors=STATE_COLORS, alpha=0.78, edgecolor="none")
    a3.set_xlim(0, min_len); a3.set_ylim(0, 1)
    a3.set_title("Smoothed State Probabilities P(s_t|y)", fontsize=11, fontweight="bold", color=THEME["TEXT_SEC"], loc="left", pad=4)

    # P4: Equity
    a4 = fig.add_subplot(gs[3, 1])
    _style_2d(a4, xlabel=True)
    a4.plot(t_arr, eq, color=THEME["CYAN"], lw=1.1)
    a4.fill_between(t_arr, 100, eq, where=eq >= 100, color=THEME["CYAN"], alpha=0.12)
    a4.fill_between(t_arr, 100, eq, where=eq < 100, color=THEME["RED"], alpha=0.12)
    a4.axhline(100, color=THEME["SPINE"], lw=0.5, alpha=0.5)
    a4.set_xlim(0, min_len); a4.set_ylim(*yr_equity)
    a4.set_xlabel("Time [bars]", fontsize=10, color=THEME["TEXT_DIM"])
    a4.set_title("Strategy Equity (Base 100)", fontsize=11, fontweight="bold", color=THEME["TEXT_SEC"], loc="left", pad=4)

    fig.text(0.50, 0.955, "Static HMM Regime Strategy Alpha", ha="center", va="center", fontsize=24, fontweight="bold", color=THEME["TEXT"])
    
    eq_now = eq[-1]
    fig.text(0.97, 0.875, f"bar {min_len:4d}    regime: {names[cur_state].upper():7s}    eq = {eq_now:6.1f}",
             ha="right", va="center", fontsize=11, fontweight="bold", color=STATE_COLORS[cur_state], alpha=0.9)

    fig.savefig(out_path, dpi=100, facecolor=THEME["BG"])
    plt.close(fig)
    print(f"Artifact Saved: {out_path}")
