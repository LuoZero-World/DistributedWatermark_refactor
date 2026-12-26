import matplotlib.pyplot as plt
import numpy as np

# fune-tuning
x = np.arange(2, 22, 2)  # 2, 4, 6, ..., 20 (共10个点)

# CIFAR-10
series_b = np.array([99.90, 99.78, 98.52, 98.23, 99.11, 98.75, 98.89, 99.12, 99.03, 98.80])
# CIFAR-100
series_c = np.array([97.18, 95.43, 89.79, 90.90, 89.92, 88.15, 88.42, 88.84, 89.57, 89.01])

# Okabe–Ito colorblind-safe palette
okabe_ito = [
    "#009E73",  # green
    "#E69F00",  # orange
]

# 设置 IEEE 单栏图尺寸 (3.5in 宽)，字体 Times New Roman
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,        # IEEE 推荐 8pt
    "axes.linewidth": 0.8  # 坐标轴线条适中
})

fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=400)  # 单栏图 + 高分辨率

# CIFAR-10
ax.plot(x, series_b, marker="s", markersize=3, linewidth=1.0, label="CIFAR-10", color=okabe_ito[1])

# CIFAR-100
ax.plot(x, series_c, marker="^", markersize=3, linewidth=1.0, label="CIFAR-100", color=okabe_ito[0])

ax.set_xlabel("Fine-tuning Epochs")
ax.set_ylabel("Watermark Success Rate (%)")
ax.set_xticks(x)

ax.grid(True, linestyle="--", alpha=0.5, linewidth=0.5)
ax.legend(frameon=False, fontsize=7)  # 图例小一点，去掉边框

plt.tight_layout()
plt.savefig("./ft.pdf", dpi=400, bbox_inches="tight")  # 保存 PDF 矢量图（推荐用于论文）
plt.show()
