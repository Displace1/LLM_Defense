"""AUROC / AUPRC 参考实现（从零实现 + sklearn 交叉验证 + 置信区间 + 多类扩展）。

只依赖 numpy / scipy / scikit-learn。直接运行: python auroc_auprc_demo.py

约定: y in {0,1}, s 为连续分数（越大越可能是有害/正类）。
"""

import numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
)


# --------------------------------------------------------------------------
# 1. AUROC
# --------------------------------------------------------------------------
def auroc_mann_whitney(y, s):
    """秩和公式: AUROC = (sum(rank of positives) - n+(n++1)/2) / (n+ * n-)

    平均秩处理 ties，O(n log n)。与定义式 P(s+ > s-) + 0.5 P(s+ = s-) 严格等价。
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    r = rankdata(s, method="average")
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auroc_pairwise(y, s):
    """定义式暴力实现，O(n+ * n-)，只用于验证。"""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def auroc_trapz_roc(y, s):
    """对 ROC 曲线做梯形积分。结果与秩和公式精确相等（ROC 是单调阶梯）。"""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y, s)
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


# --------------------------------------------------------------------------
# 2. AUPRC —— 三种口径
# --------------------------------------------------------------------------
def average_precision(y, s):
    """口径 B（推荐默认）: AP = sum_n (R_n - R_{n-1}) * P_n

    关键: 同分样本必须落在同一个阈值内，所以只在"每个分数分组的末尾"取点。
    不做分组会让 ties 被任意拆开，结果依赖输入顺序（见 average_precision_naive）。
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    group_end = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    tp, fp = tp[group_end], fp[group_end]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def average_precision_naive(y, s):
    """错误示范: 逐样本累加、不分组。ties 会被任意拆开，结果依赖输入顺序。"""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))


def pr_curve_sorted(y, s):
    """返回按 recall 升序排列的 (recall, precision)。

    注意: 只能整体反转，不能 argsort。argsort 会把同一 recall 上的多个点
    重排，导致相邻线段配错端点，AUPRC 直接偏差一个多点。
    """
    p, r, _ = precision_recall_curve(y, s)
    return r[::-1], p[::-1]


def pr_auc_trapezoid(y, s):
    """口径 A: sklearn 里常被写成 auc(recall, precision)。

    线性插值隐含了"不可达的工作点"，且依赖 sklearn 自动补的 (recall=0, precision=1) 锚点。
    """
    r, p = pr_curve_sorted(y, s)
    return float(auc(r, p))


def pr_auc_envelope(y, s):
    """口径 C: Davis & Goadrich (2006) 的正确插值 P_interp(r) = max_{r'>=r} P(r')。"""
    r, p = pr_curve_sorted(y, s)
    p_env = np.maximum.accumulate(p[::-1])[::-1]
    return float(auc(r, p_env))


# --------------------------------------------------------------------------
# 3. 置信区间
# --------------------------------------------------------------------------
def delong_ci(y, s, alpha=0.05):
    """AUROC 的 DeLong 区间（闭式，无需重采样）。"""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    psi = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (
        pos[:, None] == neg[None, :]
    ).astype(float)
    auc_val = psi.mean()
    v10 = psi.mean(axis=1)          # 每个正样本的 placement value
    v01 = psi.mean(axis=0)
    se = np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n)
    z = norm.ppf(1 - alpha / 2)
    return float(auc_val), float(auc_val - z * se), float(auc_val + z * se)


def bootstrap_ci(y, s, metric, n_boot=2000, alpha=0.05, seed=0):
    """分层 bootstrap（正负类各自重采样，保持阳性率）。

    AUPRC 没有可用的闭式方差，只能用这个。正样本 < 50 时区间会非常不稳。
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate(
            [rng.choice(ip, len(ip), replace=True), rng.choice(ineg, len(ineg), replace=True)]
        )
        vals[i] = metric(y[idx], s[idx])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# 4. 多类 / 多标签
# --------------------------------------------------------------------------
def macro_auroc(y2d, scores):
    """逐类 OvR 求 AUROC 再宏平均。y2d, scores 形状 (N, K)。"""
    return float(np.mean([roc_auc_score(y2d[:, k], scores[:, k]) for k in range(y2d.shape[1])]))


def micro_auprc(y2d, scores):
    """把 (N,K) 展平成 N*K 个二分类样本后算 AP —— 高频类会主导结果。"""
    return float(average_precision(y2d.ravel(), scores.ravel()))


# --------------------------------------------------------------------------
# 5. 一键报告
# --------------------------------------------------------------------------
def report(y, s, name="model"):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pi = y.mean()
    a, lo, hi = delong_ci(y, s)
    ap = average_precision(y, s)
    ap_lo, ap_hi = bootstrap_ci(y, s, average_precision)
    print(f"--- {name} | N={len(y)} | prevalence pi={pi:.3f} ---")
    print(f"AUROC          = {a:.4f}   95% CI [{lo:.4f}, {hi:.4f}]  (baseline 0.5000)")
    print(f"AP (AUPRC)     = {ap:.4f}   95% CI [{ap_lo:.4f}, {ap_hi:.4f}]  (baseline {pi:.4f})")
    print(f"AUPRC-trapz    = {pr_auc_trapezoid(y, s):.4f}")
    print(f"AUPRC-envelope = {pr_auc_envelope(y, s):.4f}")
    print(f"lift over random = {ap / pi:.2f}x")


if __name__ == "__main__":
    # 10 条手算样例：5 有害 / 5 良性
    y = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 0])
    s = np.array([0.95, 0.80, 0.88, 0.60, 0.70, 0.55, 0.50, 0.30, 0.40, 0.10])

    print("手算目标: AUROC=0.7600, AP=0.8083, trapz=0.7880\n")
    print("auroc pair / wh / trapz :", round(auroc_pairwise(y, s), 4),
          round(auroc_mann_whitney(y, s), 4), round(auroc_trapz_roc(y, s), 4))
    print("sklearn roc_auc_score   :", round(roc_auc_score(y, s), 4))
    print("AP  mine / sklearn      :", round(average_precision(y, s), 4),
          round(average_precision_score(y, s), 4))
    print("PR  trapz / envelope    :", round(pr_auc_trapezoid(y, s), 4),
          round(pr_auc_envelope(y, s), 4))
    print()

    # 大规模随机数据做一致性校验
    rng = np.random.default_rng(42)
    n = 5000
    yy = rng.integers(0, 2, n)
    ss = np.clip(rng.normal(0.55 + 0.9 * yy, 1.0), 0, 1)
    print("随机数据一致性:")
    print("  auroc mine / sklearn  :", round(auroc_mann_whitney(yy, ss), 6),
          round(roc_auc_score(yy, ss), 6))
    print("  AP    mine / sklearn  :", round(average_precision(yy, ss), 6),
          round(average_precision_score(yy, ss), 6))
    print()

    # ties 的破坏力：把分数粗量化到 0.1 粒度
    ss_q = np.round(ss, 1)
    print("ties 处理（同一分数大量并列）:")
    print("  分组 AP（正确）     :", round(average_precision(yy, ss_q), 6))
    print("  逐样本 AP（错误）   :", round(average_precision_naive(yy, ss_q), 6))
    print("  sklearn AP          :", round(average_precision_score(yy, ss_q), 6))
    print()

    report(yy, ss, "simulated guard model")
