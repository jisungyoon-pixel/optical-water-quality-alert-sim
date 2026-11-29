"""광학 센서 수질 측정과 이상 알림의 간단한 계산 모델 (합성 데이터)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(42)
t = np.arange(0, 24, 1 / 60)                       # 24시간, 1분 간격
true_ntu = 5 + 25 * np.clip((t - 12) / 8, 0, None)  # 12시부터 서서히 탁해짐

# 비어-람베르트: V = V0 exp(-k * NTU) + 잡음
V0, k = 3.0, 0.03
volt = V0 * np.exp(-k * true_ntu) + rng.normal(0, 0.01, t.size)
ntu = -np.log(np.clip(volt, 1e-3, None) / V0) / k

LIMIT = 20.0                                       # 긴급 알림 기준 (NTU)
smooth = np.array([ntu[max(0, i - 9):i + 1].mean() for i in range(t.size)])
base_mean, base_std = ntu[:360].mean(), ntu[:360].std()   # 처음 6시간 = 평소 상태
anomaly = smooth > base_mean + 3 * base_std


def first(mask):
    """조건이 10분 연속 참이 되는 첫 시각의 인덱스."""
    run = 0
    for i, m in enumerate(mask):
        run = run + 1 if m else 0
        if run >= 10:
            return i
    return None


# 최근 2시간 직선 추세로 1시간 뒤 값을 예측
pred = np.full(t.size, np.nan)
for i in range(120, t.size):
    slope, icpt = np.polyfit(t[i - 120:i + 1], ntu[i - 120:i + 1], 1)
    pred[i] = slope * (t[i] + 1) + icpt

events = {"anomaly": first(anomaly), "early_warning": first(pred > LIMIT), "emergency": first(smooth > LIMIT)}

out = Path("results")
out.mkdir(exist_ok=True)
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item", "value"])
    w.writerow(["ntu_rmse", f"{np.sqrt(np.mean((ntu - true_ntu) ** 2)):.3f}"])
    for name, i in events.items():
        w.writerow([f"{name}_hour", "none" if i is None else f"{t[i]:.2f}"])

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(t, ntu, lw=0.6, alpha=0.5, label="measured")
ax.plot(t, true_ntu, "k", lw=1, label="true")
ax.plot(t, pred, lw=1, label="1 h forecast")
ax.axhline(LIMIT, color="r", ls="--", label="limit")
for (name, i), c in zip(events.items(), ["tab:green", "tab:orange", "tab:red"]):
    if i is not None:
        ax.axvline(t[i], color=c, label=name)
ax.set(xlabel="time (h)", ylabel="turbidity (NTU)")
ax.legend()
fig.tight_layout()
fig.savefig(out / "overview.png", dpi=150)
print((out / "summary.csv").read_text())
