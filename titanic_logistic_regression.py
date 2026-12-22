# -*- coding: utf-8 -*-
"""
================================================================================
 Titanic 生存预测：数据清洗 + 逻辑回归（BGD / SGD / Mini-batch GD 三种梯度下降）
================================================================================
 作业要求对照：
   ① 数据清洗与处理：异常值 / 噪声（拼写、大小写、空格、非法取值）修正，
      缺失值插补，去重；归一化/标准化按需使用。
   ② 算法：自己实现「逻辑回归」，分别用 **批量梯度下降 BGD**、
      **随机梯度下降 SGD**、**小批量梯度下降 mini-batch GD** 训练，
      并绘制 loss 随训练进程下降的曲线。
   ③ 产出：与 titanic_student_train_polluted.csv 同格式的清洗后表格；
      test 集预测结果（446 行，每行一个类别 0/1）。

 运行环境：python 3.8+，依赖 numpy / pandas / matplotlib
    pip install numpy pandas matplotlib
 运行方式：把本文件放到与两个 csv 同一目录，直接
    python titanic_logistic_regression.py
 输出目录：./output/
    - titanic_train_cleaned.csv   清洗后的训练集（与原文件同格式）
    - titanic_test_cleaned.csv    清洗后的测试集
    - loss_curves.png             三种梯度下降的 loss 下降曲线
    - loss_history.csv            各方法每个 epoch 的 loss 数值（便于查看/重绘）
    - submit.txt                  首选提交文件：446 行，每行一个 0/1
    - submit_BGD/SGD/MBGD.txt     三种梯度下降各自的预测（对应 3 次提交机会）
    - submit_vote.txt             三种方法多数投票的预测（备选）
    - prediction_*.csv            带行号与存活概率的预测结果（便于自查）
================================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Windows 控制台默认用 GBK，中文容易乱码；统一切到 UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ------------------------------------------------------------------ #
# 0. 全局配置
# ------------------------------------------------------------------ #
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "titanic_student_train_polluted.csv")
TEST_PATH  = os.path.join(BASE_DIR, "titanic_student_test_polluted.csv")
OUT_DIR    = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42

# 若担心「完全重复行」是真实存在的不同乘客，可把此项改为 False
DROP_DUPLICATES_IN_TRAIN = True

# 各方法的超参数（特征已标准化，因此学习率可以取大一些）
# lr_decay：学习率衰减系数，lr_t = lr / (1 + lr_decay * t)，可让 SGD 后期更平稳
HP = {
    "BGD":  dict(lr=0.50, epochs=400, batch_size=None, lr_decay=0.0),
    "SGD":  dict(lr=0.10, epochs=150, batch_size=1,    lr_decay=2e-4),
    "MBGD": dict(lr=0.30, epochs=200, batch_size=32,   lr_decay=0.0),
}
REG_LAMBDA = 1e-3          # L2 正则强度，防止小样本过拟合
VAL_RATIO  = 0.2           # 从训练集切出的验证集比例（用于挑选最优方法）

# 中文显示（Windows 一般自带 微软雅黑 / 黑体；缺失时自动回落，不影响运行）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def log(msg=""):
    print(msg, flush=True)


# ================================================================== #
# 1. 数据读入
# ================================================================== #
def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    log("读入数据：train %s，test %s" % (train.shape, test.shape))
    return train, test


# ================================================================== #
# 2. 数据清洗（第一步：修正噪声与非法取值）
# ================================================================== #
# 合法取值范围（依据泰坦尼克号真实数据的常识范围）
AGE_MIN, AGE_MAX = 0.0, 100.0      # 真实最小 0.17 岁、最大 80 岁
FARE_MIN, FARE_MAX = 0.0, 600.0    # 真实最高票价 512.3292
SIBSP_MAX = 8                      # 真实最多 8 位兄弟姐妹/配偶
PARCH_MAX = 6                      # 真实最多 6 位父母/子女


def _normalize_categorical(df):
    """修正类别型字段的大小写、前后空格、同义词、拼写错误。"""
    df = df.copy()

    # ---- Sex：male / m / man / MALE / ' male '  → male；female / f / woman → female
    sex_map = {
        "male": "male", "m": "male", "man": "male",
        "female": "female", "f": "female", "woman": "female",
    }
    df["Sex"] = df["Sex"].astype(str).str.strip().str.lower().map(sex_map)

    # ---- Pclass：First/Second/Third、1st/2nd/3rd → 1 / 2 / 3（0、4 属非法值，置为缺失）
    pclass_map = {
        "1": 1, "first": 1, "1st": 1,
        "2": 2, "second": 2, "2nd": 2,
        "3": 3, "third": 3, "3rd": 3,
    }
    df["Pclass"] = df["Pclass"].astype(str).str.strip().str.lower().map(pclass_map)

    # ---- Embarked：'s' / ' S' / Southampton → S；c / Cherbourg → C；q / Queenstown → Q
    #      X 为非法值，置为缺失
    emb_map = {
        "s": "S", "southampton": "S",
        "c": "C", "cherbourg": "C",
        "q": "Q", "queenstown": "Q",
    }
    df["Embarked"] = df["Embarked"].astype(str).str.strip().str.lower().map(emb_map)

    # ---- Cabin：统一大写去空格；UNKNOWN / 空串等视为缺失；保留原始舱位串
    cabin = df["Cabin"].astype(str).str.strip().str.upper()
    cabin = cabin.where(~cabin.isin(["NAN", "", "UNKNOWN", "NONE", "NA"]))
    df["Cabin"] = cabin

    # ---- 由 Cabin 提取「甲板」首字母（A~G / T），用于后续特征
    df["Deck"] = df["Cabin"].str.split().str[0].str[0]
    return df


def _fix_numeric_outliers(df):
    """把不可能的数值视为「缺失」：负年龄、999/150 岁、负票价、9999 票价、超大 SibSp/Parch。"""
    df = df.copy()
    age = pd.to_numeric(df["Age"], errors="coerce")
    fare = pd.to_numeric(df["Fare"], errors="coerce")
    sibsp = pd.to_numeric(df["SibSp"], errors="coerce")
    parch = pd.to_numeric(df["Parch"], errors="coerce")

    df["Age"] = age.where((age > AGE_MIN) & (age < AGE_MAX))
    df["Fare"] = fare.where((fare > FARE_MIN) & (fare < FARE_MAX))
    df["SibSp"] = sibsp.where((sibsp >= 0) & (sibsp <= SIBSP_MAX))
    df["Parch"] = parch.where((parch >= 0) & (parch <= PARCH_MAX))
    return df


def clean_noise(df, drop_duplicates=False):
    """噪声修正总入口（不涉及跨行统计的缺失值插补）。"""
    df = _normalize_categorical(df)
    df = _fix_numeric_outliers(df)
    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        log("  · 去除完全重复行：%d → %d（删除 %d 行）" % (before, len(df), before - len(df)))
    return df


# ================================================================== #
# 3. 缺失值插补：先用「训练集」拟合统计量，再套用到 train / test
# ================================================================== #
def fit_imputation_stats(df):
    """在训练集上统计插补所需的量（中位数 / 众数 / 票价分布）。"""
    stats = {}
    stats["embarked_mode"] = (df["Embarked"].dropna().mode().iloc[0]
                              if df["Embarked"].notna().any() else "S")
    stats["pclass_mode"] = int(df["Pclass"].dropna().mode().iloc[0])
    stats["global_age_median"] = float(df["Age"].median())
    stats["global_fare_median"] = float(df["Fare"].median())

    # Age：按 (Pclass, Sex) 分组中位数
    stats["age_median"] = (df.dropna(subset=["Age"])
                             .groupby(["Pclass", "Sex"])["Age"].median().to_dict())
    # Age 兜底：按 Pclass 中位数
    stats["age_median_by_pclass"] = (df.dropna(subset=["Age"])
                                       .groupby("Pclass")["Age"].median().to_dict())

    # Fare：按 (Pclass, Embarked) 分组中位数
    stats["fare_median"] = (df.dropna(subset=["Fare"])
                              .groupby(["Pclass", "Embarked"])["Fare"].median().to_dict())
    stats["fare_median_by_pclass"] = (df.dropna(subset=["Fare"])
                                        .groupby("Pclass")["Fare"].median().to_dict())

    # Pclass 缺失时用「票价分布」做极大似然插补：
    #   对每一等舱，拟合 log(1+Fare) 的高斯分布，取概率最大者
    gauss = {}
    sub = df[df["Pclass"].isin([1, 2, 3]) & df["Fare"].notna()]
    for c in (1, 2, 3):
        v = np.log1p(sub.loc[sub["Pclass"] == c, "Fare"].values.astype(float))
        gauss[c] = (float(v.mean()), float(v.std() + 1e-6)) if len(v) else (0.0, 1.0)
    stats["fare_gauss"] = gauss

    # SibSp / Parch：全局中位数
    stats["sibsp_median"] = float(df["SibSp"].median())
    stats["parch_median"] = float(df["Parch"].median())
    return stats


def apply_imputation(df, stats):
    """按训练集统计量插补缺失值。"""
    df = df.copy()

    # ---- 1) Embarked：众数
    df["Embarked"] = df["Embarked"].fillna(stats["embarked_mode"])

    # ---- 2) Pclass：票据价格分布极大似然（票价为缺失时用众数）
    need = df["Pclass"].isna()
    if need.any():
        filled = []
        for fare in df.loc[need, "Fare"].values:
            if np.isnan(fare):
                filled.append(stats["pclass_mode"])
                continue
            z = np.log1p(float(fare))
            best, best_ll = stats["pclass_mode"], -np.inf
            for c, (mu, sd) in stats["fare_gauss"].items():
                ll = -0.5 * np.log(2 * np.pi * sd ** 2) - 0.5 * ((z - mu) / sd) ** 2
                if ll > best_ll:
                    best_ll, best = ll, c
            filled.append(best)
        df.loc[need, "Pclass"] = filled

    # ---- 3) Fare：按 (Pclass, Embarked) 分组中位数 → 按 Pclass → 全局
    fare_na = df["Fare"].isna()
    for idx in df.index[fare_na]:
        key = (df.at[idx, "Pclass"], df.at[idx, "Embarked"])
        v = stats["fare_median"].get(key)
        if v is None or np.isnan(v):
            v = stats["fare_median_by_pclass"].get(df.at[idx, "Pclass"])
        if v is None or np.isnan(v):
            v = stats["global_fare_median"]
        df.at[idx, "Fare"] = float(v)

    # ---- 4) Age：按 (Pclass, Sex) 分组中位数 → 按 Pclass → 全局
    age_na = df["Age"].isna()
    for idx in df.index[age_na]:
        key = (df.at[idx, "Pclass"], df.at[idx, "Sex"])
        v = stats["age_median"].get(key)
        if v is None or np.isnan(v):
            v = stats["age_median_by_pclass"].get(df.at[idx, "Pclass"])
        if v is None or np.isnan(v):
            v = stats["global_age_median"]
        df.at[idx, "Age"] = float(v)

    # ---- 5) SibSp / Parch：中位数
    df["SibSp"] = df["SibSp"].fillna(stats["sibsp_median"])
    df["Parch"] = df["Parch"].fillna(stats["parch_median"])

    # ---- 6) Sex：理论上无需插补，兜底为 male（训练集中占比最高）
    df["Sex"] = df["Sex"].fillna("male")

    # ---- 7) 收尾：类型整理
    df["Pclass"] = df["Pclass"].astype(int)
    df["SibSp"] = df["SibSp"].astype(int)
    df["Parch"] = df["Parch"].astype(int)
    return df


# ================================================================== #
# 4. 导出「与原文件同格式」的清洗后表格
# ================================================================== #
def _fmt_num(x, nd=4):
    """整数显示为整数，小数保留 nd 位并去掉多余的 0。"""
    if pd.isna(x):
        return ""
    x = float(x)
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    s = ("%." + str(nd) + "f") % x
    return s.rstrip("0").rstrip(".")


def export_cleaned_table(df, path, has_label):
    """按原始列顺序导出清洗后的表格。"""
    cols = (["Survived"] if has_label else []) + \
           ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
    out = pd.DataFrame(index=df.index)
    if has_label:
        out["Survived"] = df["Survived"].astype(int)
    out["Pclass"] = df["Pclass"].astype(int).astype(str)
    out["Sex"] = df["Sex"].astype(str)
    out["Age"] = df["Age"].map(lambda v: _fmt_num(v, 2))
    out["SibSp"] = df["SibSp"].astype(int).astype(str)
    out["Parch"] = df["Parch"].astype(int).astype(str)
    out["Fare"] = df["Fare"].map(lambda v: _fmt_num(v, 4))
    out["Cabin"] = df["Cabin"].fillna("").astype(str)
    out["Embarked"] = df["Embarked"].astype(str)
    out[cols].to_csv(path, index=False, encoding="utf-8-sig")
    log("  · 已导出 %s（%d 行 × %d 列）" % (os.path.basename(path), len(out), len(cols)))


# ================================================================== #
# 5. 特征工程
# ================================================================== #
DECK_LEVELS = ["A", "B", "C", "D", "E", "F", "G", "T"]


def build_features(df):
    """把清洗后的表格转成模型可用的数值特征矩阵（全部数值化）。"""
    X = pd.DataFrame(index=df.index)
    X["Sex_female"] = (df["Sex"] == "female").astype(int)
    # Pclass 独热（避免把 1/2/3 当成等距数值）
    for c in (1, 2, 3):
        X["Pclass_%d" % c] = (df["Pclass"] == c).astype(int)
    X["Age"] = df["Age"].astype(float)
    X["Fare_log"] = np.log1p(df["Fare"].astype(float))          # 票价右偏，取对数
    X["FamilySize"] = (df["SibSp"] + df["Parch"] + 1).astype(float)
    X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
    # Embarked 独热（S 为基准类，可省，但保留更直观）
    for e in ("S", "C", "Q"):
        X["Emb_%s" % e] = (df["Embarked"] == e).astype(int)
    X["HasCabin"] = df["Cabin"].notna().astype(int)
    for d in DECK_LEVELS:
        X["Deck_%s" % d] = (df["Deck"] == d).astype(int)
    return X


CONTINUOUS_COLS = ["Age", "Fare_log", "FamilySize"]


def standardize(X_fit, X_apply=None):
    """标准化：均值/标准差只用训练集拟合，避免数据泄漏。"""
    mu = X_fit[CONTINUOUS_COLS].mean()
    sd = X_fit[CONTINUOUS_COLS].std(ddof=0).replace(0, 1.0)
    X_fit = X_fit.copy()
    X_fit[CONTINUOUS_COLS] = (X_fit[CONTINUOUS_COLS] - mu) / sd
    if X_apply is None:
        return X_fit, mu, sd
    X_apply = X_apply.copy()
    X_apply[CONTINUOUS_COLS] = (X_apply[CONTINUOUS_COLS] - mu) / sd
    return X_fit, X_apply, mu, sd


# ================================================================== #
# 6. 逻辑回归（numpy 手写，含三种梯度下降）
# ================================================================== #
def sigmoid(z):
    """数值稳定的 sigmoid。"""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(X, y, w, b, lam=0.0):
    """带 L2 正则的二元交叉熵（对样本取平均）。"""
    p = sigmoid(X @ w + b)
    eps = 1e-12
    ce = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return float(ce + 0.5 * lam * float(w @ w))


def accuracy(X, y, w, b):
    return float(np.mean((sigmoid(X @ w + b) >= 0.5).astype(int) == y.astype(int)))


class LogisticRegressionGD:
    """
    手写逻辑回归。method 取 'BGD' / 'SGD' / 'MBGD'。
    返回训练过程中的 loss 记录，用于绘制下降曲线。
    """

    def __init__(self, lr=0.1, epochs=200, batch_size=32, lam=1e-3,
                 lr_decay=0.0, seed=SEED):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.lam = lam
        self.lr_decay = lr_decay
        self.seed = seed
        self.w = None
        self.b = 0.0
        self.hist_epoch = []   # [(epoch, 全量训练集 loss)]
        self.hist_step = []    # [(累计梯度更新次数, 全量训练集 loss)]
        self.time_sec = 0.0

    def fit(self, X, y, method="BGD"):
        import time
        t0 = time.time()
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        rng = np.random.default_rng(self.seed)
        self.w = np.zeros(d)
        self.b = 0.0

        if method == "BGD":
            bs = n
        elif method == "SGD":
            bs = 1
        else:
            bs = min(self.batch_size, n)
        n_batch = int(np.ceil(n / bs))
        # 采样间隔：让每条曲线大约记录 400 个点，便于对比
        record_every = max(1, (n_batch * self.epochs) // 400)

        step = 0
        for ep in range(1, self.epochs + 1):
            idx = rng.permutation(n)
            Xs, ys = X[idx], y[idx]
            for k in range(n_batch):
                sl = slice(k * bs, min((k + 1) * bs, n))
                xb, yb = Xs[sl], ys[sl]
                if len(yb) == 0:
                    continue
                m = len(yb)
                # 当前学习率（可带衰减）
                lr_t = self.lr / (1.0 + self.lr_decay * step)
                p = sigmoid(xb @ self.w + self.b)
                err = p - yb
                # 梯度（对 m 个样本取平均）+ L2 正则项
                gw = (xb.T @ err) / m + self.lam * self.w
                gb = float(np.mean(err))
                self.w -= lr_t * gw
                self.b -= lr_t * gb
                step += 1
                if step % record_every == 0:
                    self.hist_step.append((step, bce_loss(X, y, self.w, self.b, self.lam)))
            self.hist_epoch.append((ep, bce_loss(X, y, self.w, self.b, self.lam)))

        self.time_sec = time.time() - t0
        return self

    def predict_proba(self, X):
        return sigmoid(np.asarray(X, dtype=float) @ self.w + self.b)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# ================================================================== #
# 7. 主流程
# ================================================================== #
def stratified_split(y, val_ratio=0.2, seed=SEED):
    """分层切分，保证训练/验证集的正负比例一致。"""
    rng = np.random.default_rng(seed)
    idx_tr, idx_va = [], []
    y = np.asarray(y)
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        k = int(round(len(idx) * val_ratio))
        idx_va.extend(idx[:k].tolist())
        idx_tr.extend(idx[k:].tolist())
    return np.array(sorted(idx_tr)), np.array(sorted(idx_va))


def stratified_kfold(y, k=5, seed=SEED):
    """分层 K 折：每一折里的正负样本比例都与整体一致。"""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    folds = [[] for _ in range(k)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for j, part in enumerate(np.array_split(idx, k)):
            folds[j].extend(part.tolist())
    return [np.array(sorted(f)) for f in folds]


def cross_val_accuracy(X, y, method, cfg, k=5, seed=SEED):
    """K 折交叉验证的平均准确率（每一折内部独立标准化，避免数据泄漏）。"""
    folds = stratified_kfold(y, k, seed)
    accs = []
    for j in range(k):
        va = folds[j]
        tr = np.concatenate([folds[t] for t in range(k) if t != j])
        X_tr, X_va, _, _ = standardize(X.iloc[tr], X.iloc[va])
        mdl = LogisticRegressionGD(lr=cfg["lr"], epochs=cfg["epochs"],
                                   batch_size=cfg["batch_size"] or 32,
                                   lam=REG_LAMBDA, lr_decay=cfg["lr_decay"], seed=seed)
        mdl.fit(X_tr.values, y[tr], method=method)
        accs.append(accuracy(X_va.values, y[va], mdl.w, mdl.b))
    return float(np.mean(accs)), float(np.std(accs))


def main():
    log("=" * 78)
    log("Step 1  读入原始数据")
    log("=" * 78)
    train_raw, test_raw = load_data()

    log("")
    log("=" * 78)
    log("Step 2  数据清洗（噪声修正 + 去重）")
    log("=" * 78)
    train_c = clean_noise(train_raw, drop_duplicates=DROP_DUPLICATES_IN_TRAIN)
    test_c = clean_noise(test_raw, drop_duplicates=False)   # 测试集绝不能删行
    log("  清洗项：类别字段统一大小写/空格/同义词、Pclass 文字→数字、")
    log("          年龄/票价/家庭成员数非法值置缺失、完全重复行去重")

    log("")
    log("=" * 78)
    log("Step 3  缺失值插补（统计量只用训练集拟合）")
    log("=" * 78)
    stats = fit_imputation_stats(train_c)
    train_c = apply_imputation(train_c, stats)
    test_c = apply_imputation(test_c, stats)
    for nm, d in (("train", train_c), ("test", test_c)):
        left = d[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]].isna().sum().sum()
        log("  · %s 剩余缺失值（不含 Cabin）：%d" % (nm, left))

    log("")
    log("=" * 78)
    log("Step 4  导出清洗后的表格（与原文件同格式）")
    log("=" * 78)
    export_cleaned_table(train_c, os.path.join(OUT_DIR, "titanic_train_cleaned.csv"), True)
    export_cleaned_table(test_c, os.path.join(OUT_DIR, "titanic_test_cleaned.csv"), False)

    log("")
    log("=" * 78)
    log("Step 5  特征工程 + 标准化")
    log("=" * 78)
    X_all = build_features(train_c)
    X_test = build_features(test_c)
    y_all = train_c["Survived"].astype(int).values
    log("  特征维度：%d（%s）" % (X_all.shape[1], ", ".join(X_all.columns)))

    tr_idx, va_idx = stratified_split(y_all, VAL_RATIO, SEED)
    X_tr, X_va = X_all.iloc[tr_idx], X_all.iloc[va_idx]
    y_tr, y_va = y_all[tr_idx], y_all[va_idx]
    X_tr, X_va, mu, sd = standardize(X_tr, X_va)
    X_all_std = X_all.copy()
    X_all_std[CONTINUOUS_COLS] = (X_all[CONTINUOUS_COLS] - mu) / sd
    X_test_std = X_test.copy()
    X_test_std[CONTINUOUS_COLS] = (X_test[CONTINUOUS_COLS] - mu) / sd
    log("  训练 %d / 验证 %d（标准化参数仅由训练子集拟合）" % (len(tr_idx), len(va_idx)))

    log("")
    log("=" * 78)
    log("Step 6  用 BGD / SGD / Mini-batch GD 训练逻辑回归")
    log("=" * 78)
    results = {}
    for method in ("BGD", "SGD", "MBGD"):
        cfg = HP[method]
        model = LogisticRegressionGD(lr=cfg["lr"], epochs=cfg["epochs"],
                                     batch_size=cfg["batch_size"] or 32,
                                     lam=REG_LAMBDA, lr_decay=cfg["lr_decay"], seed=SEED)
        model.fit(X_tr.values, y_tr, method=method)
        acc_tr = accuracy(X_tr.values, y_tr, model.w, model.b)
        acc_va = accuracy(X_va.values, y_va, model.w, model.b)
        cv_mean, cv_std = cross_val_accuracy(X_all, y_all, method, cfg, k=5, seed=SEED)
        results[method] = dict(model=model, acc_tr=acc_tr, acc_va=acc_va,
                               cv_mean=cv_mean, cv_std=cv_std)
        log("  %-5s lr=%.2f epochs=%3d batch=%-4s | 用时%5.2fs | 训练 %.4f | 单次验证 %.4f | "
            "5折CV %.4f±%.4f"
            % (method, cfg["lr"], cfg["epochs"], cfg["batch_size"], model.time_sec,
               acc_tr, acc_va, cv_mean, cv_std))

    log("")
    log("=" * 78)
    log("Step 7  绘制 loss 下降曲线")
    log("=" * 78)
    plot_loss_curves(results, os.path.join(OUT_DIR, "loss_curves.png"))
    save_loss_history(results, os.path.join(OUT_DIR, "loss_history.csv"))

    log("")
    log("=" * 78)
    log("Step 8  在全量训练集上重训并预测 test")
    log("=" * 78)
    # 作业有 3 次提交机会，因此三种方法各出一份预测文件；
    # 交叉验证平均准确率最高的那份再另存为 submit.txt 作为首选提交。
    best = max(results, key=lambda m: results[m]["cv_mean"])
    log("  按 5 折交叉验证平均准确率选出的最优方法：%s（CV %.4f±%.4f）"
        % (best, results[best]["cv_mean"], results[best]["cv_std"]))
    log("")

    preds = {}
    for method in ("BGD", "SGD", "MBGD"):
        cfg = HP[method]
        final = LogisticRegressionGD(lr=cfg["lr"], epochs=cfg["epochs"],
                                     batch_size=cfg["batch_size"] or 32,
                                     lam=REG_LAMBDA, lr_decay=cfg["lr_decay"], seed=SEED)
        final.fit(X_all_std.values, y_all, method=method)
        proba = final.predict_proba(X_test_std.values)
        pred = (proba >= 0.5).astype(int)
        preds[method] = (pred, proba)

        path = os.path.join(OUT_DIR, "submit_%s.txt" % method)
        with open(path, "w", encoding="utf-8") as f:
            for v in pred:
                f.write("%d\n" % v)
        pd.DataFrame({
            "row_id": np.arange(1, len(pred) + 1),
            "Predicted": pred,
            "P_survived": np.round(proba, 6),
        }).to_csv(os.path.join(OUT_DIR, "prediction_%s.csv" % method),
                  index=False, encoding="utf-8-sig")
        log("  %-5s 全量训练准确率 %.4f | 预测存活比例 %.4f | → submit_%s.txt"
            % (method, accuracy(X_all_std.values, y_all, final.w, final.b),
               pred.mean(), method))

    # 主提交文件 = 交叉验证最优方法
    main_pred = preds[best][0]
    with open(os.path.join(OUT_DIR, "submit.txt"), "w", encoding="utf-8") as f:
        for v in main_pred:
            f.write("%d\n" % v)
    log("")
    log("  · 首选提交文件 submit.txt 来自 %s（%d 行，每行一个类别 0/1）"
        % (best, len(main_pred)))

    # 附赠：三种方法多数投票（往往比单一模型略稳），可作为额外候选
    votes = np.vstack([preds[m][0] for m in ("BGD", "SGD", "MBGD")])
    vote_pred = (votes.mean(axis=0) >= 0.5).astype(int)
    with open(os.path.join(OUT_DIR, "submit_vote.txt"), "w", encoding="utf-8") as f:
        for v in vote_pred:
            f.write("%d\n" % v)
    log("  · 另附 submit_vote.txt（三模型多数投票，可作为备选）")

    log("")
    log("=" * 78)
    log("全部完成，结果在：%s" % OUT_DIR)
    log("=" * 78)


# ================================================================== #
# 8. 绘图与记录
# ================================================================== #
def _smooth(arr, w):
    """滑动平均，仅用于画图时让 SGD 的噪声曲线更易读。"""
    arr = np.asarray(arr, dtype=float)
    if len(arr) < 3:
        return arr
    w = max(3, min(w, len(arr) // 3 + 1))
    return pd.Series(arr).rolling(w, center=True, min_periods=1).mean().values


def plot_loss_curves(results, path):
    colors = {"BGD": "#c0392b", "SGD": "#2471a3", "MBGD": "#1e8449"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # ---- 左图：loss vs epoch（三条曲线直接对比下降速度）
    ax = axes[0]
    for m, r in results.items():
        ep = np.array([e for e, _ in r["model"].hist_epoch])
        ls = np.array([l for _, l in r["model"].hist_epoch])
        ax.plot(ep, ls, color=colors[m], lw=1.9,
                label="%s （5折CV准确率 %.3f）" % (m, r["cv_mean"]))
    ax.set_xlabel("迭代轮数 Epoch")
    ax.set_ylabel("损失值 Loss（交叉熵）")
    ax.set_title("三种梯度下降的 Loss-Epoch 曲线")
    ax.grid(alpha=0.3)
    ax.legend()

    # ---- 右图：loss vs 梯度更新次数（横轴为真正的"时间"，对数刻度）
    ax = axes[1]
    for m, r in results.items():
        st = np.array([s for s, _ in r["model"].hist_step])
        ls = np.array([l for _, l in r["model"].hist_step])
        if len(st) <= 1:
            continue
        ax.plot(st, ls, color=colors[m], lw=0.8, alpha=0.30)            # 原始轨迹
        ax.plot(st, _smooth(ls, 25), color=colors[m], lw=1.9, label=m)  # 平滑后
    ax.set_xscale("log")
    ax.set_xlabel("梯度更新次数 Gradient update step（对数刻度）")
    ax.set_ylabel("损失值 Loss（交叉熵）")
    ax.set_title("Loss-更新次数曲线（细线为原始值，粗线为平滑值）")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    fig.suptitle("逻辑回归损失下降曲线：BGD / SGD / Mini-batch GD", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log("  · 已保存 %s" % os.path.basename(path))


def save_loss_history(results, path):
    frames = []
    for m, r in results.items():
        hist = r["model"].hist_epoch
        frames.append(pd.DataFrame({
            "method": m,
            "epoch": [e for e, _ in hist],
            "loss": [l for _, l in hist],
            "val_acc": r["acc_va"],
            "cv_mean": r["cv_mean"],
        }))
    pd.concat(frames, ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")
    log("  · 已保存 %s" % os.path.basename(path))


if __name__ == "__main__":
    main()
