import matplotlib.pyplot as plt
import numpy as np

# collusion Detection Rate
x = np.arange(1, 9)

# FMNIST
series_a = np.array([100, 100, 100, 100, 100, 100, 100, 100])
# CIFAR-10
series_b = np.array([100, 100, 100, 100, 93.33, 71.43, 43.8, 20.83])
# CIFAR-100
series_c = np.array([100, 100, 89.9, 66.67, 30, 20.83, 14.29, 12.5])

# Okabe–Ito colorblind-safe palette
okabe_ito = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # magenta
    "#F0E442",  # yellow
    "#56B4E9",  # sky blue
    "#E69F00",  # orange
    "#000000",  # black
]

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,        # IEEE 单栏标准
    "axes.linewidth": 0.8
})

fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=600)  # 单栏图 + 高分辨率

# FMNIST
ax.plot(x, series_a, marker="o", markersize=3, linewidth=1.0,
        label="FMNIST", color=okabe_ito[0])

# CIFAR-10
ax.plot(x, series_b, marker="s", markersize=3, linewidth=1.0,
        label="CIFAR-10", color=okabe_ito[6])

# CIFAR-100
ax.plot(x, series_c, marker="^", markersize=3, linewidth=1.0,
        label="CIFAR-100", color=okabe_ito[2])

ax.set_xlabel("Number of colluders")
ax.set_ylabel("Detection Rate (%)")
ax.set_xticks(x)
ax.set_yticks(np.arange(0, 105, 20))  # 纵坐标 0–100, 间隔 20
ax.set_ylim(0, 105)

ax.grid(True, linestyle="--", alpha=0.5, linewidth=0.5)
ax.legend(frameon=False, fontsize=7)  # 小号图例，去掉边框

plt.tight_layout()
plt.savefig("./DR.pdf", dpi=600, bbox_inches="tight")
plt.show()
