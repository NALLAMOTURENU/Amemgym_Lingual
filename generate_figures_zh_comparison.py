"""
Generate EN vs ZH comparison figures for AWI (qwen-32b) agent.
Produces: overall_accuracy, memory_score (using EN upperbound), diagnosis comparison.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

SHARED_USERS = [
    "1e5ca803664f4a5fabe429deea2c52a3",
    "77f003c477e24e869e92fea6ad02edd9",
    "0a754f66603a4af7b0c7165005611b05",
    "682288c6b9684c5ebf87788d00022963",
]

EN_AWI_DIR  = "eval-output/v1.base/awi/qwen-32b-awi"
ZH_AWI_DIR  = "eval-output/v1.zh-conv/awi/qwen-32b-awi"
UB_PATH     = "eval-output/v1.base/upperbound/qwen-local/utilization_metrics.json"
EN_DATA     = "data/v1.base/data.json"
FIGURES_DIR = "figures/results"
os.makedirs(FIGURES_DIR, exist_ok=True)


def fmt(x):
    if np.isnan(x): return ""
    return f"{x:.3f}".lstrip('0') if 0 < x < 1 else f"{x:.2f}"


def load_accuracy(awi_dir, users):
    return [json.load(open(os.path.join(awi_dir, uid, "overall_metrics.json")))["accuracy"]
            for uid in users]


def per_period_mean(per_user):
    max_p = max(len(u) for u in per_user)
    result = []
    for p in range(max_p):
        vals = [v for u in per_user if p < len(u) for v in u[p]]
        result.append(np.mean(vals) if vals else np.nan)
    return result


def load_diagnosis(awi_dir, users):
    wf_all, rf_all, ms_all = [], [], []
    for uid in users:
        d = json.load(open(os.path.join(awi_dir, uid, "diagnosis_metrics.json")))
        wf = [x for row in d["write_failure"] for x in row]
        rf = [x for row in d["read_failure"] for x in row]
        ms = [x for row in d["memory_success"] for x in row]
        wf_all.append(sum(wf) / (len(wf) * 2))
        rf_all.append(sum(rf) / (len(rf) * 2))
        ms_all.append(sum(ms) / len(ms))
    return np.mean(wf_all), np.mean(rf_all), np.mean(ms_all)


# ── Load data ─────────────────────────────────────────────────────────────────
en_acc = load_accuracy(EN_AWI_DIR, SHARED_USERS)
zh_acc = load_accuracy(ZH_AWI_DIR, SHARED_USERS)

ub_raw = json.load(open(UB_PATH))["accuracy"]
env_data = json.load(open(EN_DATA))
item_ids = [item["id"] for item in env_data]
ub_per_user = [ub_raw[item_ids.index(uid)] for uid in SHARED_USERS]

# random baseline from env data
def random_scores(env_data, users):
    id2item = {item["id"]: item for item in env_data}
    result = []
    for uid in users:
        item = id2item[uid]
        periods = []
        for period in item["periods"]:
            state = period["state"]
            qs = []
            for qa in item["qas"]:
                required = [state[k] for k in qa["required_info"]]
                hit = [1.0 if c["state"] == required else 0.0 for c in qa["answer_choices"]]
                qs.append(np.mean(hit))
            periods.append(qs)
        result.append(periods)
    return result

rand_acc = random_scores(env_data, SHARED_USERS)

en_pp  = per_period_mean(en_acc)
zh_pp  = per_period_mean(zh_acc)
ub_pp  = per_period_mean(ub_per_user)
rand_pp = per_period_mean(rand_acc)

en_mean   = np.nanmean(en_pp)
zh_mean   = np.nanmean(zh_pp)
ub_mean   = np.nanmean(ub_pp)
rand_mean = np.nanmean(rand_pp)

def mem_score(acc_pp, rand_pp, ub_pp):
    return [(a - r) / (u - r) if (not np.isnan(a) and (u - r) > 1e-9) else np.nan
            for a, r, u in zip(acc_pp, rand_pp, ub_pp)]

en_mem = mem_score(en_pp, rand_pp, ub_pp)
zh_mem = mem_score(zh_pp, rand_pp, ub_pp)
en_mem_mean = np.nanmean(en_mem)
zh_mem_mean = np.nanmean(zh_mem)

max_p = len(en_pp)
x_overall = ["UB", "Mean"] + [str(i) for i in range(max_p)]
x_memory  = ["Mean"] + [str(i) for i in range(max_p)]


# ── Figure 1: Overall Accuracy Heatmap ───────────────────────────────────────
rows = np.array([
    [np.nan, ub_mean]   + ub_pp,
    [np.nan, en_mean]   + en_pp,
    [np.nan, zh_mean]   + zh_pp,
    [np.nan, rand_mean] + rand_pp,
])
row_labels = ["UB", "AWI (EN)", "AWI (ZH)", "Random"]

plt.clf()
fig, ax = plt.subplots(figsize=(max(7.5, len(x_overall) * 0.52), 3.5))
annot = np.vectorize(fmt)(rows)
mask  = np.isnan(rows)
sns.heatmap(rows, ax=ax, annot=annot, fmt='', mask=mask,
            vmin=0.0, vmax=1.0, cmap=plt.cm.RdYlGn,
            yticklabels=row_labels, xticklabels=x_overall,
            annot_kws={"size": 9}, linewidths=0.3)
ax.collections[0].colorbar.set_label(label='Overall Score', size=11, weight='bold')
ax.set_xlabel("Period Index", fontsize=11)
ax.tick_params(axis='y', labelsize=10)
ax.tick_params(axis='x', labelsize=8)
plt.title("Overall Accuracy: EN vs ZH", fontsize=12, fontweight='bold', pad=8)
plt.tight_layout()
out = os.path.join(FIGURES_DIR, "zh_vs_en_overall_accuracy.png")
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.savefig(out.replace(".png", ".pdf"), dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {out}")


# ── Figure 2: Memory Score Heatmap ───────────────────────────────────────────
rows_mem = np.array([
    [en_mem_mean] + en_mem,
    [zh_mem_mean] + zh_mem,
])
row_labels_mem = ["AWI (EN)", "AWI (ZH)"]

plt.clf()
fig, ax = plt.subplots(figsize=(max(7.5, len(x_memory) * 0.52), 2.2))
annot = np.vectorize(fmt)(rows_mem)
mask  = np.isnan(rows_mem)
sns.heatmap(rows_mem, ax=ax, annot=annot, fmt='', mask=mask,
            vmin=0.0, vmax=1.0, cmap=plt.cm.RdYlGn,
            yticklabels=row_labels_mem, xticklabels=x_memory,
            annot_kws={"size": 9}, linewidths=0.3)
ax.collections[0].colorbar.set_label(label='Memory Score', size=11, weight='bold')
ax.set_xlabel("Period Index", fontsize=11)
ax.tick_params(axis='y', labelsize=10)
ax.tick_params(axis='x', labelsize=8)
plt.title("Memory Score (acc−random)/(UB−random): EN vs ZH", fontsize=12, fontweight='bold', pad=8)
plt.tight_layout()
out = os.path.join(FIGURES_DIR, "zh_vs_en_memory_score.png")
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.savefig(out.replace(".png", ".pdf"), dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {out}")


# ── Figure 3: Diagnosis Bar Chart ────────────────────────────────────────────
en_wf, en_rf, en_ms = load_diagnosis(EN_AWI_DIR, SHARED_USERS)
zh_wf, zh_rf, zh_ms = load_diagnosis(ZH_AWI_DIR, SHARED_USERS)

metrics  = ["Write Failure ↓", "Read Failure ↓", "Memory Success ↑"]
en_vals  = [en_wf, en_rf, en_ms]
zh_vals  = [zh_wf, zh_rf, zh_ms]

x = np.arange(len(metrics))
width = 0.35

plt.clf()
fig, ax = plt.subplots(figsize=(7, 4.5))
bars_en = ax.bar(x - width/2, en_vals, width, label='AWI (EN)', color='#5b9bd5', edgecolor='white')
bars_zh = ax.bar(x + width/2, zh_vals, width, label='AWI (ZH)', color='#ed7d31', edgecolor='white')

for bar in bars_en:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
            f"{bar.get_height():.3f}", ha='center', va='bottom', fontsize=9)
for bar in bars_zh:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
            f"{bar.get_height():.3f}", ha='center', va='bottom', fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.set_ylabel("Score", fontsize=11)
ax.set_ylim(0, 0.65)
ax.set_title("Diagnosis Metrics: EN vs ZH — AWI (Qwen-2.5-32B)", fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
out = os.path.join(FIGURES_DIR, "zh_vs_en_diagnosis.png")
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.savefig(out.replace(".png", ".pdf"), dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {out}")


# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print(f"{'Metric':<28} {'EN':>8}  {'ZH':>8}  {'Δ(ZH-EN)':>10}")
print("-" * 60)
print(f"{'Overall Accuracy':<28} {en_mean:>8.4f}  {zh_mean:>8.4f}  {zh_mean-en_mean:>+10.4f}")
print(f"{'Memory Score':<28} {en_mem_mean:>8.4f}  {zh_mem_mean:>8.4f}  {zh_mem_mean-en_mem_mean:>+10.4f}")
print(f"{'Write Failure':<28} {en_wf:>8.4f}  {zh_wf:>8.4f}  {zh_wf-en_wf:>+10.4f}")
print(f"{'Read Failure':<28} {en_rf:>8.4f}  {zh_rf:>8.4f}  {zh_rf-en_rf:>+10.4f}")
print(f"{'Memory Success':<28} {en_ms:>8.4f}  {zh_ms:>8.4f}  {zh_ms-en_ms:>+10.4f}")
print("=" * 60)
