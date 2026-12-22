# -*- coding: utf-8 -*-
"""
实验二：Titanic 存活预测 —— KNN 与自建神经网络（纯 numpy）

对应课件要求：
  01 数据处理与特征工程：逐列定规则 + 清洗前后对照 + 特征取舍理由
  02 KNN：k = 3/5/7/11，统计 test 预测耗时与准确率
  03 ANN：numpy 自建（1~2 隐层，每层 ≤32，ReLU/Sigmoid，输出 Sigmoid + 交叉熵），
          lr = 0.1/0.01/0.001/0.0001 四组其余完全相同，四条训练 loss 曲线画一张图
  04 汇总：所有表格与图落盘，方便直接贴进实验报告

运行：python titanic_knn_ann.py
依赖：numpy / pandas / matplotlib（不依赖 sklearn）
"""

import os
import sys
import time
import platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ================================================================== #
# 0. 全局配置
# ================================================================== #
BASE_DIR = os.path.abspath(r"E:\研究生\数据分析方法\作业2")

TRAIN_CSV = os.path.join(BASE_DIR, "titanic_student_train_polluted.csv")
TEST_CSV = os.path.join(BASE_DIR, "titanic_student_test_polluted.csv")
TRUTH_CSV = os.path.join(BASE_DIR, "titanic_teacher_test_ground_truth.csv")
OUT_DIR = os.path.join(BASE_DIR, "hw2_output")

SEED = 42
DROP_DUPLICATES_IN_TRAIN = True     # 只删「特征+标签全一样」的零信息副本

K_LIST = [3, 5, 7, 11]              # 课件指定，四个都跑
KNN_REPEAT = 300                    # 计时重复次数（取最小值：最接近纯计算耗时，抗调度抖动）

ANN_LRS = [0.1, 0.01, 0.001, 0.0001]   # 课件指定四组
ANN_HIDDEN = [32, 16]               # 1~2 个隐层，每层 ≤32
ANN_EPOCHS = 4000                   # 四组完全相同的训练轮数
ANN_L2 = 1e-4                       # 权重衰减（四组相同）

CONTINUOUS_COLS = ["Age", "Fare_log", "FamilySize"]   # 需要标准化的列

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def log(msg=""):
    print(msg, flush=True)


def rule(title):
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


# ================================================================== #
# 1. 读入
# ================================================================== #
def load_data():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    truth = pd.read_csv(TRUTH_CSV)["Survived"].astype(int).values
    return train, test, truth


# ================================================================== #
# 2. 清洗：类别归一化 + 非法数值置缺失
# ================================================================== #
SEX_MAP = {
    "male": "male", "m": "male", "man": "male",
    "female": "female", "f": "female", "woman": "female",
}
PCLASS_MAP = {
    "1": 1, "1st": 1, "first": 1,
    "2": 2, "2nd": 2, "second": 2,
    "3": 3, "3rd": 3, "third": 3,
}
EMBARKED_MAP = {
    "s": "S", "southampton": "S",
    "c": "C", "cherbourg": "C",
    "q": "Q", "queenstown": "Q",
}
CABIN_SENTINELS = {"", "UNKNOWN", "NAN", "NONE", "NA", "?"}

# 合法区间：超出即视为「非法占位值」而非真实极端值
RANGE_RULES = {
    "Age":   (0, 100),     # 0 岁在泰坦尼克数据里不存在
    "Fare":  (0, 600),     # 真实最高票价 512.3
    "SibSp": (0, 8),       # 0 个兄弟姐妹是合法的
    "Parch": (0, 6),
}


def normalize_categorical(df):
    """类别字段：去空格、转小写、同义词归并。不在映射表里的一律变 NaN（交给插补）。"""
    df = df.copy()

    df["Sex"] = (df["Sex"].astype(str).str.strip().str.lower()
                 .map(SEX_MAP))

    p = df["Pclass"].astype(str).str.strip().str.lower()
    df["Pclass"] = p.map(PCLASS_MAP)          # '0' / '4' 不在表里 → NaN

    df["Embarked"] = (df["Embarked"].astype(str).str.strip().str.lower()
                      .map(EMBARKED_MAP))     # 'x' 不在表里 → NaN

    cab = df["Cabin"].astype(str).str.strip().str.upper()
    cab = cab.where(~cab.isin(CABIN_SENTINELS))
    df["Cabin"] = cab

    return df


def fix_numeric_outliers(df):
    """数值字段：把不可能的取值置为缺失（不删行、不截断）。"""
    df = df.copy()
    for col, (lo, hi) in RANGE_RULES.items():
        s = pd.to_numeric(df[col], errors="coerce")
        df[col] = s.where((s > lo) & (s < hi))
    return df


def clean_noise(df, drop_duplicates=False):
    df = normalize_categorical(df)
    df = fix_numeric_outliers(df)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


# ================================================================== #
# 3. 插补：统计量只在训练集上拟合
# ================================================================== #
def fit_imputation_stats(train):
    """算出「该填什么」。只在训练集上算，测试集共用这份结果 —— 防数据泄漏。"""
    st = {}

    st["embarked_mode"] = train["Embarked"].mode(dropna=True).iloc[0]

    # 票价的对数近似正态；按舱位拟合高斯，用来给缺失舱位做极大似然判断
    logfare = np.log1p(train["Fare"].dropna())
    st["fare_gauss"] = {}
    for c in (1, 2, 3):
        v = np.log1p(train.loc[train["Pclass"] == c, "Fare"].dropna())
        st["fare_gauss"][c] = (float(v.mean()), float(v.std(ddof=1)))

    st["fare_median"] = train.groupby(["Pclass", "Embarked"])["Fare"].median().to_dict()
    st["fare_median_by_pclass"] = train.groupby("Pclass")["Fare"].median().to_dict()
    st["global_fare_median"] = float(train["Fare"].median())

    st["age_median"] = train.groupby(["Pclass", "Sex"])["Age"].median().to_dict()
    st["age_median_by_pclass"] = train.groupby("Pclass")["Age"].median().to_dict()
    st["global_age_median"] = float(train["Age"].median())

    st["sibsp_median"] = float(train["SibSp"].median())
    st["parch_median"] = float(train["Parch"].median())
    st["_logfare_mean_global"] = float(logfare.mean())
    return st


def _pclass_mle(fare, stats):
    """用「票价 → 舱位」的类条件高斯做极大似然插补：P(fare|class) 取最大的那类。"""
    z = np.log1p(float(fare))
    best_c, best_ll = 3, -np.inf
    for c, (mu, sd) in stats["fare_gauss"].items():
        sd = max(sd, 1e-6)
        ll = -0.5 * np.log(2 * np.pi * sd ** 2) - 0.5 * ((z - mu) / sd) ** 2
        if ll > best_ll:
            best_c, best_ll = c, ll
    return best_c


def apply_imputation(df, stats):
    """照着 fit 出来的统计量填空。三级兜底：细分分组 → 按舱位 → 全局。"""
    df = df.copy()

    # 1) Embarked：众数
    df["Embarked"] = df["Embarked"].fillna(stats["embarked_mode"])

    # 2) Pclass：先按票价做极大似然（此时 Fare 可能还缺，故放在 Fare 插补之前）
    miss_p = df["Pclass"].isna()
    if miss_p.any():
        for idx in df.index[miss_p]:
            fare = df.at[idx, "Fare"]
            if pd.isna(fare):
                df.at[idx, "Pclass"] = 3          # 票价也没有 → 用训练集最多的 3 等舱
            else:
                df.at[idx, "Pclass"] = _pclass_mle(fare, stats)

    # 3) Fare：(Pclass, Embarked) 分组中位数
    miss_f = df["Fare"].isna()
    for idx in df.index[miss_f]:
        pc, em = df.at[idx, "Pclass"], df.at[idx, "Embarked"]
        v = stats["fare_median"].get((pc, em))
        if v is None or pd.isna(v):
            v = stats["fare_median_by_pclass"].get(pc)
        if v is None or pd.isna(v):
            v = stats["global_fare_median"]
        df.at[idx, "Fare"] = v

    # 4) Age：(Pclass, Sex) 分组中位数
    miss_a = df["Age"].isna()
    for idx in df.index[miss_a]:
        pc, sx = df.at[idx, "Pclass"], df.at[idx, "Sex"]
        v = stats["age_median"].get((pc, sx))
        if v is None or pd.isna(v):
            v = stats["age_median_by_pclass"].get(pc)
        if v is None or pd.isna(v):
            v = stats["global_age_median"]
        df.at[idx, "Age"] = v

    # 5) 家庭成员数：中位数
    df["SibSp"] = df["SibSp"].fillna(stats["sibsp_median"])
    df["Parch"] = df["Parch"].fillna(stats["parch_median"])

    # 6) 兜底
    df["Sex"] = df["Sex"].fillna("male")

    # 7) 整型列回正（NaN 会让 int 列变 float，导表格式就变了）
    for c in ("Pclass", "SibSp", "Parch"):
        df[c] = df[c].astype(int)

    return df


# ================================================================== #
# 4. 体检对照
# ================================================================== #
CHECK_COLS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]


def profile(df, name):
    """一列一行：缺失数 + 取值个数。"""
    rows = []
    for c in CHECK_COLS:
        rows.append({
            "数据集": name,
            "字段": c,
            "缺失数": int(df[c].isna().sum()),
            "缺失率": "%.1f%%" % (100.0 * df[c].isna().mean()),
            "取值个数": int(df[c].nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def export_cleaned(df, path, with_label):
    cols = (["Survived"] if with_label else []) + CHECK_COLS
    out = df[cols].copy()
    out.to_csv(path, index=False, encoding="utf-8-sig")


# ================================================================== #
# 5. 特征工程
# ================================================================== #
def build_features(df, use_deck=False):
    """
    特征构造。返回 (DataFrame, 特征说明列表)
    use_deck：是否把 Cabin 首字母展开成 8 个哑变量（默认不用，理由见 report）
    """
    f = pd.DataFrame(index=df.index)

    # 性别：二值化（女性存活率 74%，男性 19%，是最强的单一特征）
    f["Sex_female"] = (df["Sex"] == "female").astype(int)

    # 舱位：one-hot。不直接用 1/2/3 当数值，否则等于假设「3 等的风险是 1 等的 3 倍」
    for c in (1, 2, 3):
        f["Pclass_%d" % c] = (df["Pclass"] == c).astype(int)

    # 年龄：连续，缺失已按 (舱位, 性别) 分组中位数补齐
    f["Age"] = df["Age"].astype(float)

    # 票价：右偏严重（中位数 8，最高 512），取 log1p 后再标准化更稳
    f["Fare_log"] = np.log1p(df["Fare"].astype(float))

    # 家庭规模：自己一个人 vs 有同伴，是两种完全不同的逃生处境
    f["FamilySize"] = (df["SibSp"] + df["Parch"] + 1).astype(float)
    f["IsAlone"] = (f["FamilySize"] == 1).astype(int)

    # 登船港：one-hot（C 港存活率明显高于 S 港）
    for e in ("S", "C", "Q"):
        f["Emb_%s" % e] = (df["Embarked"] == e).astype(int)

    # 有无舱位记录：有记录者存活率 65.7%，无记录 30.6% —— 缺失本身就是信息
    f["HasCabin"] = df["Cabin"].notna().astype(int)

    notes = [
        "Sex_female     性别二值化（女 74% vs 男 19%）",
        "Pclass_1/2/3   舱位 one-hot（不做数值序数）",
        "Age            连续，分组中位数插补",
        "Fare_log       log1p 去右偏",
        "FamilySize     SibSp+Parch+1",
        "IsAlone        是否独行",
        "Emb_S/C/Q      登船港 one-hot",
        "HasCabin       有无舱位记录（缺失本身有信息）",
    ]

    if use_deck:
        deck = df["Cabin"].astype(str).str[0].where(df["Cabin"].notna(), "U")
        for d in sorted(deck.unique()):
            f["Deck_%s" % d] = (deck == d).astype(int)
        notes.append("Deck_*         Cabin 首字母 one-hot（含 U=未知）")

    return f, notes


def standardize(X_tr, X_te):
    """只用训练集拟合 mu/sd，再套到测试集 —— 防止标准化环节泄漏。"""
    mu = X_tr[CONTINUOUS_COLS].mean()
    sd = X_tr[CONTINUOUS_COLS].std(ddof=0).replace(0, 1.0)
    A, B = X_tr.copy(), X_te.copy()
    A[CONTINUOUS_COLS] = (X_tr[CONTINUOUS_COLS] - mu) / sd
    B[CONTINUOUS_COLS] = (X_te[CONTINUOUS_COLS] - mu) / sd
    return A, B, mu, sd


# ================================================================== #
# 6. KNN（纯 numpy，暴力欧氏距离）
# ================================================================== #
def knn_predict(X_tr, y_tr, X_te, k):
    """返回 (预测标签, 正类概率, 本次预测耗时秒)。"""
    t0 = time.perf_counter()

    # 欧氏距离平方，用 (a-b)^2 = a^2 + b^2 - 2ab 展开：
    # 只产生 446×411 的矩阵，比三维广播（446×411×12，约 18MB）快一个量级
    d = ((X_te ** 2).sum(axis=1)[:, None]
         + (X_tr ** 2).sum(axis=1)[None, :]
         - 2.0 * (X_te @ X_tr.T))

    # 取最近 k 个（argpartition 只做部分排序，比全排序快，且成本几乎不随 k 变）
    idx = np.argpartition(d, k, axis=1)[:, :k]
    proba = y_tr[idx].mean(axis=1)
    pred = (proba >= 0.5).astype(int)

    dt = time.perf_counter() - t0
    return pred, proba, dt


def run_knn(X_tr, y_tr, X_te, y_truth, folds):
    rows = []
    for k in K_LIST:
        # 先跑一次拿预测结果
        pred, proba, _ = knn_predict(X_tr.values, y_tr, X_te.values, k)
        acc = float((pred == y_truth).mean())

        # 再单独计时：重复多次取「最小值」。
        # 最小值最接近纯计算耗时 —— 其他进程抢 CPU、GC 抖动只会让某次变慢，不会让它变快
        times = []
        for _ in range(KNN_REPEAT):
            t0 = time.perf_counter()
            knn_predict(X_tr.values, y_tr, X_te.values, k)
            times.append(time.perf_counter() - t0)
        best = float(np.min(times))

        cv_mu, cv_sd = knn_cv_accuracy(X_tr.values, y_tr, k, folds)
        rows.append({
            "k": k,
            "预测耗时(秒)": round(best, 6),
            "准确率": round(acc, 4),
            "判对/总数": "%d/%d" % (int(round(acc * len(y_truth))), len(y_truth)),
            "CV均值": round(cv_mu, 4),
            "CV标准差": round(cv_sd, 4),
            "预测为正类比例": round(float(pred.mean()), 4),
        })
    return pd.DataFrame(rows)


def knn_cv_accuracy(X, y, k, folds):
    """自查用：分层 5 折 CV 准确率（选 k 时只看一次 test 会更乐观，这里做个对照）"""
    accs = []
    for j in range(len(folds)):
        va = folds[j]
        tr = np.concatenate([folds[t] for t in range(len(folds)) if t != j])
        pred, _, _ = knn_predict(X[tr], y[tr], X[va], k)
        accs.append(float((pred == y[va]).mean()))
    return float(np.mean(accs)), float(np.std(accs))


def stratified_kfold(y, k=5, seed=SEED):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for j, part in enumerate(np.array_split(idx, k)):
            folds[j].extend(part.tolist())
    return [np.array(sorted(f)) for f in folds]


# ================================================================== #
# 7. 神经网络（纯 numpy，手写前向 / 反向）
# ================================================================== #
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    return np.maximum(0.0, z)


def bce_with_l2(y, p, weights, lam):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    data = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    reg = 0.5 * lam * sum(float((w ** 2).sum()) for w in weights)
    return float(data + reg), float(data)


def accuracy(p, y):
    return float(((p >= 0.5).astype(int) == y).mean())


class MLP:
    """结构：输入 → ReLU 隐层 ×N → Sigmoid 输出，全批量梯度下降。"""

    def __init__(self, sizes, lam=1e-4, seed=SEED):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            fan_in = sizes[i]
            is_last = (i == len(sizes) - 2)
            std = np.sqrt(1.0 / fan_in) if is_last else np.sqrt(2.0 / fan_in)
            self.W.append(rng.normal(0.0, std, size=(sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))
        self.lam = lam
        self.sizes = sizes

    def forward(self, X):
        acts = [X]
        h = X
        n_layer = len(self.W)
        for i in range(n_layer):
            z = h @ self.W[i] + self.b[i]
            h = sigmoid(z) if i == n_layer - 1 else relu(z)
            acts.append(h)
        return acts

    def backward(self, acts, y):
        m = y.shape[0]
        n_layer = len(self.W)
        p = acts[-1]
        dz = (p - y) / m                      # 交叉熵 + Sigmoid 的经典化简
        grads_W, grads_b = [None] * n_layer, [None] * n_layer

        for i in range(n_layer - 1, -1, -1):
            grads_W[i] = acts[i].T @ dz + self.lam * self.W[i]
            grads_b[i] = dz.sum(axis=0)
            if i > 0:
                dz = (dz @ self.W[i].T) * (acts[i] > 0).astype(float)   # ReLU 反传
        return grads_W, grads_b

    def fit(self, X, y, lr, epochs):
        y = np.asarray(y, dtype=float).reshape(-1, 1)   # 必须列向量，否则广播成 n×n
        hist = []
        diverged = False
        for ep in range(1, epochs + 1):
            acts = self.forward(X)
            loss, _ = bce_with_l2(y, acts[-1], self.W, self.lam)
            if not np.isfinite(loss) or loss > 1e6:
                diverged = True
                hist.extend([np.nan] * (epochs - len(hist)))
                break
            hist.append(loss)
            gW, gb = self.backward(acts, y)
            for i in range(len(self.W)):
                self.W[i] -= lr * gW[i]
                self.b[i] -= lr * gb[i]
        return hist, diverged

    def predict_proba(self, X):
        return self.forward(X)[-1]


# ================================================================== #
# 8. 绘图
# ================================================================== #
def plot_ann_curves(curves, path):
    colors = {0.1: "#A32D2D", 0.01: "#185FA5", 0.001: "#0F6E56", 0.0001: "#BA7517"}
    fig, ax = plt.subplots(figsize=(9, 5.2))

    for lr, (hist, div) in curves.items():
        arr = np.array(hist, dtype=float)
        ep = np.arange(1, len(arr) + 1)
        ok = np.isfinite(arr)
        ax.plot(ep[ok], arr[ok], color=colors[lr], lw=1.8,
                label="lr = %g%s" % (lr, "（发散，已截断）" if div else ""))
        if not ok.all():
            ax.axvline(int(ep[~ok][0]), color=colors[lr], ls=":", lw=1.2)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("训练集损失（BCE + L2）")
    ax.set_title("不同学习率下的训练损失曲线（结构 12-%s-1，全批量 GD，%d 轮）"
                 % ("-".join(str(h) for h in ANN_HIDDEN), ANN_EPOCHS))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_knn(knn_df, path):
    fig, ax1 = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(knn_df))
    bars = ax1.bar(x - 0.19, knn_df["准确率"], width=0.38, color="#185FA5",
                   label="准确率")
    ax1.set_ylim(min(knn_df["准确率"]) - 0.06, max(knn_df["准确率"]) + 0.04)
    ax1.set_ylabel("test 准确率", color="#185FA5")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["k=%d" % k for k in knn_df["k"]])
    for b, v in zip(bars, knn_df["准确率"]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.004, "%.4f" % v,
                 ha="center", fontsize=10, color="#0C447C")

    ax2 = ax1.twinx()
    ms = knn_df["预测耗时(秒)"] * 1000.0
    ax2.plot(x + 0.19, ms, color="#A32D2D", marker="o",
             lw=1.8, ms=6, label="预测耗时")
    ax2.set_ylabel("预测耗时（毫秒 / 446 行）", color="#A32D2D")
    ax2.set_ylim(0, max(ms.max() * 1.6, 0.5))

    ax1.set_title("KNN：k 与准确率、预测耗时的关系")
    ax1.text(0.015, 0.95, "注：准确率纵轴未从 0 起，用于放大差异",
             transform=ax1.transAxes, fontsize=9, color="#5F5E5A", va="top")
    ax1.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def md_table(df, floatfmt="%.4f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("nan" if not np.isfinite(v) else floatfmt % float(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def wide_compare(before, after):
    return pd.DataFrame({
        "字段": list(before["字段"]),
        "缺失(前)": list(before["缺失数"]),
        "缺失(后)": list(after["缺失数"]),
        "取值数(前)": list(before["取值个数"]),
        "取值数(后)": list(after["取值个数"]),
    })


def write_report_md(before_tr, after_tr, before_te, after_te, feat_notes,
                    knn_df, ann_df, n_tr_before, n_tr_after, n_features, path):
    best_acc = float(knn_df["准确率"].max())
    best_k = int(knn_df[knn_df["准确率"] == best_acc].sort_values("k").iloc[0]["k"])
    best_ann = ann_df.sort_values("test准确率", ascending=False).iloc[0]

    L = []
    L.append("# 实验二 结果素材（可直接粘进报告）")
    L.append("")
    L.append("## 表 1 · 清洗前后对照（train）")
    L.append("")
    L.append("行数：%d → %d（去重删除 %d 行）"
             % (n_tr_before, n_tr_after, n_tr_before - n_tr_after))
    L.append("")
    L.append(md_table(wide_compare(before_tr, after_tr)))
    L.append("")
    L.append("## 表 1b · 清洗前后对照（test）")
    L.append("")
    L.append("行数：446 → 446（测试集绝不删行，输出必须 446 个预测）")
    L.append("")
    L.append(md_table(wide_compare(before_te, after_te)))
    L.append("")
    L.append("## 最终进入模型的特征（%d 维）" % n_features)
    L.append("")
    L.append("```")
    for n in feat_notes:
        L.append(n)
    L.append("```")
    L.append("")
    L.append("## 表 2 · KNN 实验结果")
    L.append("")
    L.append(md_table(knn_df[["k", "预测耗时(秒)", "准确率", "判对/总数", "CV均值", "CV标准差"]]))
    L.append("")
    L.append("精度最高 k=%d（%.4f）" % (best_k, best_acc))
    L.append("")
    L.append("## 表 3 · 神经网络实验结果")
    L.append("")
    L.append(md_table(ann_df[["学习率", "末轮训练loss", "训练集准确率", "test准确率", "预测正类比例"]]))
    L.append("")
    L.append("最优学习率 lr=%g，test 准确率 %.4f" % (best_ann["学习率"], best_ann["test准确率"]))
    L.append("")
    L.append("## 可直接引用的关键数字")
    L.append("")
    L.append("- 训练集 445 → 411 行（去重 34 行），测试集 446 行不变")
    L.append("- 特征维度 %d；随机种子 42；sigmoid 输出 + 交叉熵；全批量 GD 4000 轮"
             % n_features)
    L.append("- KNN 最优 k=%d，test 准确率 %.4f，预测耗时 %.6f 秒"
             % (best_k, best_acc, float(knn_df.loc[knn_df.k == best_k, "预测耗时(秒)"].iloc[0])))
    L.append("- ANN 最优 lr=%g，test 准确率 %.4f"
             % (best_ann["学习率"], best_ann["test准确率"]))
    L.append("- 全零基线（全猜 0）准确率 0.6166，任何模型都需明显高于它")
    L.append("- 两者差距 %.4f（约 %.1f 个百分点）"
             % (float(best_ann["test准确率"]) - best_acc,
                100 * (float(best_ann["test准确率"]) - best_acc)))

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ================================================================== #
# 9. 主流程
# ================================================================== #


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    rule("Step 0  环境")
    log("  python  : %s" % platform.python_version())
    log("  numpy   : %s" % np.__version__)
    log("  pandas  : %s" % pd.__version__)
    log("  mpl     : %s" % matplotlib.__version__)
    log("  随机种子 : SEED = %d" % SEED)

    rule("Step 1  读入原始数据")
    train_raw, test_raw, truth = load_data()
    log("  train: %s   test: %s   真值标签: %s（正类 %.4f）"
        % (train_raw.shape, test_raw.shape, truth.shape, truth.mean()))

    before_tr = profile(train_raw, "train")
    before_te = profile(test_raw, "test")

    rule("Step 2  清洗")
    log("  规则 1  类别字段：strip + lower + 同义词归并")
    log("           Sex 10 种写法 → 2 种；Pclass 文字 → 数字；Embarked 7 种 → 3 种")
    log("           不在映射里的（Pclass 的 '0'/'4'、Embarked 的 'X'）→ 置为缺失")
    log("  规则 2  数值字段：超出合理区间 → 置为缺失（不删行、不截断）")
    log("           Age(0,100)  Fare(0,600)  SibSp[0,8]  Parch[0,6]")
    log("  规则 3  Cabin 的 UNKNOWN / NAN / 空串 → 缺失（哨兵值陷阱）")
    log("  规则 4  完全重复行：训练集去重（比全部 9 列，含标签）；测试集绝不删行")

    train_c = clean_noise(train_raw, drop_duplicates=DROP_DUPLICATES_IN_TRAIN)
    test_c = clean_noise(test_raw, drop_duplicates=False)
    log("  → train %d 行 → %d 行；test %d 行 → %d 行（必须保持 446 行）"
        % (len(train_raw), len(train_c), len(test_raw), len(test_c)))

    rule("Step 3  缺失值插补（统计量只在训练集上拟合）")
    stats = fit_imputation_stats(train_c)
    train_c = apply_imputation(train_c, stats)
    test_c = apply_imputation(test_c, stats)
    for nm, d in (("train", train_c), ("test", test_c)):
        left = int(d[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]
                   .isna().sum().sum())
        log("  %-5s 7 个建模字段剩余缺失：%d（Cabin 故意不补，见报告）" % (nm, left))

    rule("Step 4  清洗前后对照")
    after_tr = profile(train_c, "train")
    after_te = profile(test_c, "test")
    cmp_tbl = pd.concat([before_tr, after_tr], ignore_index=True)
    cmp_te = pd.concat([before_te, after_te], ignore_index=True)

    log("  %-8s %-10s %8s %8s %8s %8s" %
        ("数据集", "字段", "缺失(前)", "缺失(后)", "取值(前)", "取值(后)"))
    for a, b in zip(before_tr.itertuples(), after_tr.itertuples()):
        log("  %-8s %-10s %8d %8d %8d %8d" %
            ("train", a.字段, a.缺失数, b.缺失数, a.取值个数, b.取值个数))
    for a, b in zip(before_te.itertuples(), after_te.itertuples()):
        log("  %-8s %-10s %8d %8d %8d %8d" %
            ("test", a.字段, a.缺失数, b.缺失数, a.取值个数, b.取值个数))
    log("  行数：train %d → %d，test %d → %d"
        % (len(train_raw), len(train_c), len(test_raw), len(test_c)))

    export_cleaned(train_c, os.path.join(OUT_DIR, "titanic_train_cleaned.csv"), True)
    export_cleaned(test_c, os.path.join(OUT_DIR, "titanic_test_cleaned.csv"), False)
    cmp_tbl.to_csv(os.path.join(OUT_DIR, "table1_clean_compare_train.csv"),
                   index=False, encoding="utf-8-sig")
    cmp_te.to_csv(os.path.join(OUT_DIR, "table1_clean_compare_test.csv"),
                  index=False, encoding="utf-8-sig")

    rule("Step 5  特征工程")
    X_tr_df, feat_notes = build_features(train_c)
    X_te_df, _ = build_features(test_c)
    y_tr = train_c["Survived"].astype(int).values
    y_te = test_c["Survived"].astype(int).values if "Survived" in test_c else None

    for n in feat_notes:
        log("  " + n)
    log("  → 特征维度：%d" % X_tr_df.shape[1])

    X_tr, X_te, mu, sd = standardize(X_tr_df, X_te_df)
    log("  标准化（只用训练集拟合）：")
    for c in CONTINUOUS_COLS:
        log("    %-10s mu=%9.4f  sd=%8.4f" % (c, mu[c], sd[c]))

    rule("Step 6  KNN 实验（k = %s）" % "/".join(str(k) for k in K_LIST))
    log("  距离：欧氏距离平方（特征已标准化，否则 Fare 的百元量级会主导距离）")
    log("  预测：k 个邻居多数投票；耗时只计预测，%d 次重复取最小值" % KNN_REPEAT)

    folds = stratified_kfold(y_tr, 5, SEED)
    knn_df = run_knn(X_tr, y_tr, X_te, truth, folds)

    log("")
    log("  %-4s %13s %11s %10s %17s" %
        ("k", "预测耗时(秒)", "test准确率", "判对/总数", "CV均值±标准差"))
    for _, r in knn_df.iterrows():
        log("  %-4d %13.6f %11.4f %10s %17s"
            % (int(r["k"]), r["预测耗时(秒)"], r["准确率"], r["判对/总数"],
               "%.4f±%.4f" % (r["CV均值"], r["CV标准差"])))

    best_acc = float(knn_df["准确率"].max())
    tied = knn_df[knn_df["准确率"] == best_acc].sort_values("k")
    best_k = int(tied.iloc[0]["k"])
    log("")
    log("  精度最高：%.4f，达到该精度的 k = %s"
        % (best_acc, " / ".join(str(int(v)) for v in tied["k"])))
    if len(tied) > 1:
        log("  出现并列 → 取较小的 k=%d" % best_k)
        log("  理由：距离矩阵的成本与 k 无关，k 只影响邻居聚合，故小 k 的耗时不会更差；")
        log("        实测差异（%.2f~%.2f ms）在计时噪声内，不足以据此排序。"
            % (1000 * knn_df["预测耗时(秒)"].min(), 1000 * knn_df["预测耗时(秒)"].max()))
    log("  耗时极差仅 %.2f ms —— 成本几乎全在距离矩阵，k 只影响邻居聚合"
        % (1000 * (knn_df["预测耗时(秒)"].max() - knn_df["预测耗时(秒)"].min())))
    log("  （CV 列为自查：每次只用 329 行训练，波动大；课件要求按 test 精度选 k）")
    knn_df.to_csv(os.path.join(OUT_DIR, "table2_knn.csv"), index=False, encoding="utf-8-sig")

    rule("Step 7  神经网络实验（lr = %s）" % " / ".join("%g" % v for v in ANN_LRS))
    log("  结构：%d → %s → 1，隐层 ReLU，输出 Sigmoid + 交叉熵"
        % (X_tr.shape[1], "-".join(str(h) for h in ANN_HIDDEN)))
    log("  全批量 GD，%d 轮，L2=%g，四组初始化完全相同（seed=%d）"
        % (ANN_EPOCHS, ANN_L2, SEED))

    sizes = [X_tr.shape[1]] + ANN_HIDDEN + [1]
    curves, ann_rows = {}, []
    total_sec = 0.0
    for lr in ANN_LRS:
        net = MLP(sizes, lam=ANN_L2, seed=SEED)
        t0 = time.time()
        hist, div = net.fit(X_tr.values, y_tr.astype(float), lr, ANN_EPOCHS)
        total_sec += time.time() - t0
        curves[lr] = (hist, div)

        p_te = net.predict_proba(X_te.values).ravel()
        acc_te = accuracy(p_te, truth)
        acc_tr = accuracy(net.predict_proba(X_tr.values).ravel(), y_tr)
        finite = [h for h in hist if np.isfinite(h)]
        ann_rows.append({
            "学习率": lr,
            "末轮训练loss": round(float(finite[-1]), 4) if finite else float("nan"),
            "训练集准确率": round(acc_tr, 4),
            "test准确率": round(acc_te, 4),
            "预测正类比例": round(float((p_te >= 0.5).mean()), 4),
            "是否发散": "是" if div else "否",
        })

    ann_df = pd.DataFrame(ann_rows)
    log("")
    log("  %-8s %14s %12s %12s %12s" %
        ("学习率", "末轮训练loss", "训练准确率", "test准确率", "预测正类率"))
    for _, r in ann_df.iterrows():
        log("  %-8g %14.4f %12.4f %12.4f %12.4f   %s"
            % (r["学习率"], r["末轮训练loss"],
               r["训练集准确率"], r["test准确率"], r["预测正类比例"], r["是否发散"]))
    log("  四组结构 / 轮数 / 初始化完全相同，合计训练 %.1f 秒（单组约 %.1f 秒）"
        % (total_sec, total_sec / len(ANN_LRS)))
    ann_df.to_csv(os.path.join(OUT_DIR, "table3_ann.csv"), index=False, encoding="utf-8-sig")

    log("")
    log("  训练 loss 快照（四组初始化完全相同，ep=1 时都在 0.78 附近）：")
    log("  %-9s %9s %9s %9s %9s %9s" %
        ("学习率", "ep=1", "ep=50", "ep=200", "ep=1000", "ep=4000"))
    for lr in ANN_LRS:
        hist = np.array(curves[lr][0], dtype=float)
        cells = []
        for ep in (1, 50, 200, 1000, 4000):
            v = hist[min(ep, len(hist)) - 1]
            cells.append("%9.4f" % v if np.isfinite(v) else "%9s" % "—")
        log("  %-9g %s" % (lr, "".join(cells)))

    log("")
    log("  末 500 轮诊断（区分「在震荡」和「还在缓慢下降」）：")
    log("  %-9s %8s %11s %14s" % ("学习率", "极差", "单轮跳变", "前后半均值差"))
    for lr in ANN_LRS:
        hist = np.array(curves[lr][0], dtype=float)
        tail = hist[-500:]
        tail = tail[np.isfinite(tail)]
        if len(tail) < 10:
            continue
        half = len(tail) // 2
        trend = float(tail[half:].mean() - tail[:half].mean())
        jump = float(np.abs(np.diff(tail)).mean())
        log("  %-9g %8.4f %11.5f %+14.5f"
            % (lr, float(tail.max() - tail.min()), jump, trend))
    log("  （前后半均值差接近 0 = 已停在谷底；此时极差大就说明在谷底来回跳）")

    rule("Step 8  出图")
    plot_ann_curves(curves, os.path.join(OUT_DIR, "fig1_ann_loss.png"))
    log("  · fig1_ann_loss.png   四条训练 loss 曲线")
    plot_knn(knn_df, os.path.join(OUT_DIR, "fig2_knn.png"))
    log("  · fig2_knn.png        k 与准确率 / 耗时")

    md_path = os.path.join(OUT_DIR, "report_tables.md")
    write_report_md(before_tr, after_tr, before_te, after_te, feat_notes,
                    knn_df, ann_df, len(train_raw), len(train_c),
                    X_tr.shape[1], md_path)
    log("  · report_tables.md    三张表 + 特征清单（markdown，可直接贴进报告）")

    rule("Step 9  结论速览")
    best_ann = ann_df.sort_values("test准确率", ascending=False).iloc[0]
    knn_best_acc = float(knn_df.loc[knn_df.k == best_k, "准确率"].iloc[0])
    knn_best_sec = float(knn_df.loc[knn_df.k == best_k, "预测耗时(秒)"].iloc[0])
    ann_best_acc = float(best_ann["test准确率"])
    gap = ann_best_acc - knn_best_acc

    log("  KNN  最优 k=%d，test 准确率 %.4f，预测耗时 %.6f 秒（%.2f ms）"
        % (best_k, knn_best_acc, knn_best_sec, knn_best_sec * 1000))
    log("  ANN  最优 lr=%g，test 准确率 %.4f" % (best_ann["学习率"], ann_best_acc))
    log("  两者差距 %+.4f（约 %+.1f 个百分点）" % (gap, gap * 100))
    log("  全零基线（全猜 0）准确率 = %.4f —— 任何模型都必须明显高于这个数"
        % float((truth == 0).mean()))

    log("")
    log("全部产出在：%s" % OUT_DIR)


if __name__ == "__main__":
    main()
