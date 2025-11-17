# -*- coding: utf-8 -*-

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ========= 配置 ========= #
VALID_TRIALS_CSV = "data/valid_trials_merged.csv"
SAE_JSON = "data/sae_data.json"
FIG_DIR = "figures"   # 输出图像的目录

os.makedirs(FIG_DIR, exist_ok=True)

# ========= 1. 读取数据 ========= #

print("[INFO] Loading valid_trials_merged.csv ...")
df_trials = pd.read_csv(VALID_TRIALS_CSV)
df_trials["nctid"] = df_trials["nctid"].astype(str).str.upper()

print("[INFO] Loading sae_data.json ...")
with open(SAE_JSON, "r", encoding="utf-8") as f:
    sae_dict = json.load(f)

# 从 JSON 里抽出 nctid 与 total_sae_rate
records = []
for nctid, d in sae_dict.items():
    total_rate = d.get("total_sae_rate")
    records.append({"nctid": nctid.upper(), "total_sae_rate": total_rate})

df_sae = pd.DataFrame(records)

# inner join: 只保留既在 valid_trials 又有 SAE 的 trial
df = df_trials.merge(df_sae, on="nctid", how="inner")
df = df.dropna(subset=["total_sae_rate"])

# label 转成 int
df["label"] = df["label"].astype(int)

# ========= 2. phase 预处理 ========= #

def normalize_phase(p):
    """把各种写法归一成 Phase 1/2/3/4，其它的原样保留。"""
    if pd.isna(p):
        return "Unknown"
    p = str(p)
    for main in ["Phase 1", "Phase 2", "Phase 3", "Phase 4"]:
        if main in p:
            return main
    return p

df["phase_norm"] = df["phase"].apply(normalize_phase)

# 只看 Phase 1-4
phase_order = ["Phase 1", "Phase 2", "Phase 3", "Phase 4"]
df = df[df["phase_norm"].isin(phase_order)]

print(df[["nctid", "phase", "phase_norm", "label", "total_sae_rate"]].head())

# ========= 3. 逐个 phase 画图（加上 0/1 样本数） ========= #

sns.set(style="whitegrid")

for phase in phase_order:
    sub = df[df["phase_norm"] == phase]
    if sub.empty:
        print(f"[INFO] {phase} has no data, skip.")
        continue

    # 统计当前 phase 下 label 0/1 的数量
    counts = sub["label"].value_counts().to_dict()
    n0 = counts.get(0, 0)
    n1 = counts.get(1, 0)

    plt.figure(figsize=(6, 4))
    ax = plt.gca()

    # boxplot 展示分布
    sns.boxplot(data=sub, x="label", y="total_sae_rate", ax=ax)
    # 再叠加散点，看看每个点
    sns.stripplot(data=sub, x="label", y="total_sae_rate",
                  alpha=0.4, jitter=True, ax=ax)

    # 在每个 label 上方标 n=...
    y_max = sub["total_sae_rate"].max()
    ax.set_ylim(top=y_max * 1.2 if y_max > 0 else 1.0)

    for label_val, x_pos in [(0, 0), (1, 1)]:
        n = counts.get(label_val, 0)
        ax.text(
            x_pos,
            y_max * 1.05 if y_max > 0 else 0.05,
            f"n={n}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="black",
        )

    plt.title(f"{phase}: Total SAE rate vs Approval label (n0={n0}, n1={n1})")
    plt.xlabel("Approval label (0 = fail, 1 = success)")
    plt.ylabel("Total SAE rate")

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, f"sae_rate_vs_label_{phase.replace(' ', '_')}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved figure: {out_path}")

# ========= 4. Facet 图（4 个 phase 放在一张图里，并在标题里加 n0/n1） ========= #

g = sns.catplot(
    data=df,
    x="label",
    y="total_sae_rate",
    col="phase_norm",
    col_order=phase_order,
    kind="box",
    col_wrap=2,
    height=4,
    sharey=False
)

g.set_axis_labels("Approval label (0 = fail, 1 = success)", "Total SAE rate")

# 对每个子图，单独统计 n0/n1，更新标题
for phase in phase_order:
    sub = df[df["phase_norm"] == phase]
    if sub.empty or phase not in g.axes_dict:
        continue
    counts = sub["label"].value_counts().to_dict()
    n0 = counts.get(0, 0)
    n1 = counts.get(1, 0)
    ax = g.axes_dict[phase]
    ax.set_title(f"{phase}\n(n0={n0}, n1={n1})")

plt.tight_layout()
facet_path = os.path.join(FIG_DIR, "sae_rate_vs_label_by_phase_facet.png")
plt.savefig(facet_path, dpi=300)
plt.close()
print(f"[INFO] Saved facet figure: {facet_path}")
