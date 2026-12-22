# -*- coding: utf-8 -*-
"""
实验四  根据调度计划预测变压器油温

单文件实现，仅依赖 numpy / pandas / matplotlib / scikit-learn / torch。
不读取任何外部数据，不使用预训练权重，每个样本的预测只由该样本自身的
168 x 6 个计划值决定，符合课件与 README 的独立性约束。

运行方式
    python oil_temp_prediction.py

输出目录
    output/   版本指标、图表、折外预测、提交文件与运行摘要
"""
import os
import sys
import time
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

# ----------------------------------------------------------------------------
# 配置区
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
N_FOLDS = 5
EPOCHS = 12
BATCH = 4096
LR = 1e-3
HIDDEN = [256, 128, 64]
RIDGE_ALPHA = 100.0
TAUS = [2, 4, 8, 16, 32, 64]
WINS = [4, 12, 24, 48]
N_STEPS = 96
N_PLAN = 168

COL_NAMES = ["负荷水平", "冷却强度", "负荷扰动", "环境温度", "辅助热负荷", "运行模式"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10

np.random.seed(SEED)

# 版本配置：每版只在前一版基础上改动一处，便于逐条归因
VERSIONS = [
    ("v0", "常数基线，训练集逐步均值", "const", None, "none", None),
    ("v1", "对齐位置计划值，共享系数岭回归", "ridge", "point", "none", None),
    ("v2", "引入多尺度低通与窗口均值特征", "ridge", "multi", "none", None),
    ("v3", "补充模式交互与样本级统计特征", "ridge", "full", "none", None),
    ("v4", "换共享 MLP，平方误差损失", "mlp", "full", "none", "mse"),
    ("v5", "换绝对值损失，与 MAE 指标对齐", "mlp", "full", "none", "l1"),
    ("v6", "双损失模型预测平均", "blend", None, "v4+v5", None),
    ("v7", "三步移动平均后处理", "smooth", None, "v6", None),
]


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ----------------------------------------------------------------------------
# 数据加载与运行模式展开
# ----------------------------------------------------------------------------
def load_data():
    x = np.load(os.path.join(BASE_DIR, "train_x.npy")).astype(np.float32)
    y = np.load(os.path.join(BASE_DIR, "train_y.npy")).astype(np.float32)
    xt = np.load(os.path.join(BASE_DIR, "test_x.npy")).astype(np.float32)
    sub = pd.read_csv(os.path.join(BASE_DIR, "sample_submission.csv"))
    assert x.shape == (13673, 168, 6), x.shape
    assert y.shape == (13673, 96), y.shape
    assert xt.shape == (3389, 168, 6), xt.shape
    assert list(sub.columns) == ["sample_id"] + ["y_step_%d" % j for j in range(1, 97)]
    assert list(sub.sample_id.values) == list(range(3389))
    return x, y, xt, sub


def expand_mode(x):
    """把 v5 的稀疏指令展开为逐步生效的运行模式序列。

    首行给出初始模式，之后遇到 +1 或 -1 切换，0 表示沿用。
    """
    n = x.shape[0]
    cmd = x[:, :, 4]
    mode = np.zeros((n, N_PLAN), dtype=np.float32)
    mode[:, 0] = x[:, 0, 4]
    cur = x[:, 0, 4].copy()
    for t in range(1, N_PLAN):
        cur = np.where(cmd[:, t] != 0, cmd[:, t], cur)
        mode[:, t] = cur
    # 前 4 列与第 6 列为连续相对量，最后一列换成展开后的模式
    return np.concatenate([x[:, :, :4], x[:, :, 5:6], mode[:, :, None]], axis=2)


# ----------------------------------------------------------------------------
# 特征工程：三个层级，逐步叠加
# ----------------------------------------------------------------------------
def lowpass(a, tau):
    """沿计划轴做因果指数低通，tau 为时间常数。"""
    al = 1.0 / tau
    out = np.empty_like(a)
    s = np.zeros(a.shape[0], dtype=np.float32)
    for t in range(a.shape[1]):
        s = s * (1 - al) + a[:, t] * al
        out[:, t] = s
    return out


def winmean(a, w):
    """沿计划轴做因果窗口均值，结果对齐到 t = w-1 ... 167。"""
    cs = np.concatenate([np.zeros((a.shape[0], 1), dtype=np.float32),
                         np.cumsum(a, axis=1)], axis=1)
    return (cs[:, w:] - cs[:, :-w]) / w


def build_features(d, level):
    """返回逐位置特征张量 (N, 96, F)。

    level = point  只用对齐位置的原始值与一阶差分
    level = multi  再加 6 个时间常数的低通、4 个窗口均值与样本级统计
    level = full   再加模式交互、指令切换计数与模式步号交互
    """
    n = d.shape[0]
    per_col = []
    feats = []
    for c in range(6):
        a = d[:, :, c]
        align = a[:, 72:]
        fs = [align,
              np.diff(np.concatenate([a[:, 71:72], align], axis=1), axis=1)]
        if level in ("multi", "full"):
            for tau in TAUS:
                fs.append(lowpass(a, tau)[:, 72:])
            for w in WINS:
                wm = winmean(a, w)
                lo = 72 - (w - 1)
                fs.append(wm[:, lo:lo + N_STEPS])
        per_col.append(fs)
        feats += fs

    step = np.arange(N_STEPS, dtype=np.float32) / N_STEPS
    if level in ("multi", "full"):
        glob = []
        for c in range(6):
            a = d[:, :, c]
            glob += [a.mean(1), a.std(1), a[:, 0], a[:, -1], a[:, 72:].mean(1)]
        g = np.stack(glob, axis=1)                # N, 30
        for k in range(g.shape[1]):
            feats.append(np.broadcast_to(g[:, k][:, None], (n, N_STEPS)))

    if level == "full":
        m = per_col[5][0]                         # 对齐位置的模式值
        for c in (0, 3, 4):                      # 负荷、环温、辅热与模式交互
            for k in (2, 4, 6, 8):               # tau = 2, 4, 8, 16 的低通
                feats.append(per_col[c][k] * m)
        sw = np.cumsum((np.abs(np.diff(
            np.concatenate([np.zeros((n, 1), np.float32), d[:, :, 5]], axis=1),
            axis=1)) > 0).astype(np.float32), axis=1)
        feats.append(sw[:, 72:] - sw[:, 71:72])
        feats.append(d[:, 0, 5][:, None] * step[None, :])

    feats.append(np.broadcast_to(step[None, :], (n, N_STEPS)))
    return np.stack(feats, axis=2)


def standardize(tr, va):
    mu = tr.reshape(-1, tr.shape[2]).mean(0)
    sd = tr.reshape(-1, tr.shape[2]).std(0) + 1e-6
    return (tr - mu) / sd, (va - mu) / sd, mu, sd


# ----------------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------------
def fit_ridge(ftr, ytr, fva, alpha=RIDGE_ALPHA):
    a = ftr.reshape(-1, ftr.shape[2])
    b = fva.reshape(-1, fva.shape[2])
    r = Ridge(alpha=alpha).fit(a, ytr.ravel())
    return (b @ r.coef_ + r.intercept_).reshape(fva.shape[0], N_STEPS), r


def fit_mlp(ftr, ytr, fva, loss_name, seed=SEED):
    """共享 MLP：把 (N,96,F) 展平成 N*96 条样本，逐步共享同一组权重。"""
    import torch
    import torch.nn as nn
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    a, b, _, _ = standardize(ftr, fva)
    a = a.reshape(-1, a.shape[2])
    b = b.reshape(-1, b.shape[2])
    layers = []
    dim = a.shape[1]
    for h in HIDDEN:
        layers += [nn.Linear(dim, h), nn.ReLU()]
        dim = h
    layers += [nn.Linear(dim, 1)]
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.7)
    xt = torch.from_numpy(np.ascontiguousarray(a))
    yt = torch.from_numpy(ytr.ravel()[:, None].copy())
    xv = torch.from_numpy(np.ascontiguousarray(b))
    for ep in range(EPOCHS):
        net.train()
        idx = torch.randperm(len(xt))
        for s in range(0, len(xt), BATCH):
            k = idx[s:s + BATCH]
            p = net(xt[k])
            loss = torch.abs(p - yt[k]).mean() if loss_name == "l1" \
                else ((p - yt[k]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        out = torch.cat([net(xv[s:s + 30000]) for s in range(0, len(xv), 30000)])
    return out.numpy().ravel().reshape(fva.shape[0], N_STEPS), net


def moving_average(p, w):
    if w <= 1:
        return p
    ker = np.ones(w, dtype=np.float32) / w
    pad = np.pad(p, ((0, 0), (w // 2, w // 2)), mode="edge")
    return np.stack([np.convolve(row, ker, mode="valid") for row in pad])


# ----------------------------------------------------------------------------
# 评估与输出
# ----------------------------------------------------------------------------
def metrics(pred, true):
    err = pred - true
    return dict(MAE=float(np.abs(err).mean()),
                RMSE=float(np.sqrt((err ** 2).mean())),
                R2=float(1 - (err ** 2).mean() / true.var()))


def main():
    t0 = time.time()
    log("加载数据")
    X, Y, XT, SUB = load_data()
    DX, DT = expand_mode(X), expand_mode(XT)
    log("展开运行模式完成，训练集 %s 测试集 %s" % (DX.shape, DT.shape))

    log("构建三层级特征")
    cache = {}
    for lv in ("point", "multi", "full"):
        fp = os.path.join(OUT_DIR, "features_%s_train.npy" % lv)
        fq = os.path.join(OUT_DIR, "features_%s_test.npy" % lv)
        if os.path.exists(fp) and os.path.exists(fq):
            ftr, fte = np.load(fp), np.load(fq)
        else:
            ftr, fte = build_features(DX, lv), build_features(DT, lv)
            np.save(fp, ftr)
            np.save(fq, fte)
        cache[lv] = (ftr, fte)
        log("  %-6s 训练 %s 测试 %s" % (lv, ftr.shape, fte.shape))

    folds = list(KFold(n_splits=N_FOLDS, shuffle=True,
                       random_state=SEED).split(np.arange(len(Y))))
    oof = {}
    fold_mae = {}

    for ver, desc, kind, level, blend, loss_name in VERSIONS:
        vt = time.time()
        if kind == "blend":
            src = blend.split("+")
            p = np.mean([oof[s] for s in src], axis=0)
        elif kind == "smooth":
            p = moving_average(oof[blend], 3)
        else:
            p = np.zeros_like(Y)
            ftr, _ = cache[level] if level else (None, None)
            for fi, (tr, va) in enumerate(folds):
                if kind == "const":
                    pv = np.broadcast_to(Y[tr].mean(0)[None, :],
                                         (len(va), N_STEPS))
                elif kind == "ridge":
                    a, b, _, _ = standardize(ftr[tr], ftr[va])
                    pv, _ = fit_ridge(a, Y[tr], b)
                elif kind == "mlp":
                    pv, _ = fit_mlp(ftr[tr], Y[tr], ftr[va], loss_name)
                else:
                    raise ValueError(kind)
                p[va] = pv
                if kind == "mlp":
                    log("    %s 折 %d/%d 完成，折内 MAE %.4f，累计 %.0f 秒"
                        % (ver, fi + 1, N_FOLDS,
                           np.abs(pv - Y[va]).mean(), time.time() - vt))
        oof[ver] = p
        m = metrics(p, Y)
        fold_mae[ver] = [float(np.abs(p[va] - Y[va]).mean()) for _, va in folds]
        m["折间标准差"] = float(np.std(fold_mae[ver]))
        log("%-3s %-30s MAE %.4f  RMSE %.4f  R2 %.4f  用时 %.0f 秒"
            % (ver, desc, m["MAE"], m["RMSE"], m["R2"], time.time() - vt))

    # 结果表
    rows = []
    for ver, desc, *_ in VERSIONS:
        m = metrics(oof[ver], Y)
        rows.append(dict(版本=ver, 改进=desc, MAE=round(m["MAE"], 4),
                         RMSE=round(m["RMSE"], 4), R2=round(m["R2"], 4),
                         折间标准差=round(float(np.std(fold_mae[ver])), 4),
                         **{"折%d" % (i + 1): round(v, 4)
                            for i, v in enumerate(fold_mae[ver])}))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "version_results.csv"),
               index=False, encoding="utf-8-sig")

    best = res.loc[res.MAE.idxmin(), "版本"]
    log("最佳版本 %s，折外 MAE %.4f" % (best, res.MAE.min()))

    # 逐步 MAE
    steps = pd.DataFrame({"步": np.arange(1, 97)})
    for ver in ("v0", "v2", "v3", "v5", best):
        steps[ver] = np.abs(oof[ver] - Y).mean(0)
    steps.to_csv(os.path.join(OUT_DIR, "per_step_mae.csv"),
                 index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 图表
    # ------------------------------------------------------------------
    log("绘制图表")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xx = np.arange(len(res))
    ax.plot(xx, res.MAE, "-o", color="#c0392b", lw=2, label="折外 MAE")
    ax.plot(xx, res.RMSE, "-s", color="#2c6fbb", lw=1.6, alpha=.8, label="折外 RMSE")
    for i, v in enumerate(res.MAE):
        ax.annotate("%.3f" % v, (i, v), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels(res.版本)
    ax.set_xlabel("版本")
    ax.set_ylabel("误差")
    ax.set_title("图 1  八个版本的折外误差变化")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "iteration_metrics.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for ver, col in [("v0", "#999999"), ("v2", "#e39a3b"),
                     ("v5", "#2c6fbb"), (best, "#c0392b")]:
        ax.plot(steps.步, steps[ver], lw=1.8 if ver == best else 1.3,
                alpha=1 if ver == best else .8, label=ver)
    ax.set_xlabel("预测小时")
    ax.set_ylabel("逐步 MAE")
    ax.set_title("图 2  逐步预测误差")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "per_step_mae.png"), dpi=140)
    plt.close(fig)

    # 相关系数图
    d = DX
    corr = np.zeros((6, 6))
    ym = Y.mean(1)
    for c in range(6):
        corr[c, 0] = np.corrcoef(d[:, :, c].mean(1), ym)[0, 1]
        corr[c, 1] = np.corrcoef(d[:, 72:, c].ravel(), Y.ravel())[0, 1]
        corr[c, 2] = np.corrcoef(lowpass(d[:, :, c], 24)[:, 72:].ravel(),
                                 Y.ravel())[0, 1]
        corr[c, 3] = np.corrcoef(np.diff(d[:, 72:, c], axis=1).ravel(),
                                 np.diff(Y, axis=1).ravel())[0, 1]
        corr[c, 4] = float(d[:, :, c].std())
        corr[c, 5] = float(np.corrcoef(d[:, :-1, c].ravel(),
                                       d[:, 1:, c].ravel())[0, 1])
    cdf = pd.DataFrame(corr, index=COL_NAMES,
                       columns=["样本均值相关", "对齐值相关", "低通值相关",
                                "差分相关", "列标准差", "相邻行自相关"])
    cdf.to_csv(os.path.join(OUT_DIR, "column_analysis.csv"),
               encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(corr[:, :4].T, cmap="RdBu_r", vmin=-.7, vmax=.7,
                   aspect="auto")
    ax.set_xticks(range(6))
    ax.set_xticklabels(COL_NAMES, rotation=25, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(["样本均值", "对齐值", "低通值", "一阶差分"])
    for i in range(6):
        for j in range(4):
            ax.text(i, j, "%.2f" % corr[i, j], ha="center", va="center",
                    fontsize=9)
    ax.set_title("图 3  六个输入列与油温的四种相关性")
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "column_correlation.png"), dpi=140)
    plt.close(fig)

    # 残差分布与样例曲线
    err = (oof[best] - Y).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(err, bins=80, color="#2c6fbb", alpha=.85)
    axes[0].set_xlabel("预测误差")
    axes[0].set_ylabel("位置数")
    axes[0].set_title("图 4  最佳版本误差分布")
    axes[0].grid(alpha=.3)
    axes[1].plot(np.arange(1, 97), Y[0], color="#333333", lw=1.8, label="真实")
    axes[1].plot(np.arange(1, 97), oof[best][0], color="#c0392b", lw=1.5,
                 label="预测")
    axes[1].set_xlabel("预测小时")
    axes[1].set_ylabel("油温")
    axes[1].set_title("图 5  首个样本的 96 小时曲线")
    axes[1].grid(alpha=.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "residual_and_curve.png"), dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 全量重训与提交
    # ------------------------------------------------------------------
    log("全量重训最佳版本并生成提交文件")
    ftr, fte = cache["full"]
    final = {}
    for loss_name, tag in [("mse", "mse"), ("l1", "l1")]:
        _, net = fit_mlp(ftr, Y, fte, loss_name)
        import torch
        a, b, _, _ = standardize(ftr, fte)
        with torch.no_grad():
            p = torch.cat([net(torch.from_numpy(
                np.ascontiguousarray(b.reshape(-1, b.shape[2])))[s:s + 30000])
                for s in range(0, len(b) * N_STEPS, 30000)])
        final[tag] = p.numpy().ravel().reshape(fte.shape[0], N_STEPS)
        log("  全量 %s 完成" % tag)
    test_pred = (final["mse"] + final["l1"]) / 2
    if best == "v7":
        test_pred = moving_average(test_pred, 3)

    out = SUB.copy()
    out.iloc[:, 1:] = test_pred
    out.to_csv(os.path.join(OUT_DIR, "submission.csv"), index=False,
               encoding="utf-8", float_format="%.5f")
    alt = SUB.copy()
    alt.iloc[:, 1:] = final["l1"]
    alt.to_csv(os.path.join(OUT_DIR, "submission_alt.csv"), index=False,
               encoding="utf-8", float_format="%.5f")

    chk = pd.read_csv(os.path.join(OUT_DIR, "submission.csv"))
    assert chk.shape == (3389, 97)
    assert list(chk.columns) == list(SUB.columns)
    assert list(chk.sample_id) == list(range(3389))
    assert np.isfinite(chk.iloc[:, 1:].values).all()
    log("提交文件校验通过，3389 行 96 列，全部为有限数值")

    # 运行摘要
    summary = {
        "随机种子": SEED,
        "折数": N_FOLDS,
        "训练样本": int(len(Y)),
        "测试样本": int(len(DT)),
        "特征层级": {k: int(v[0].shape[2]) for k, v in cache.items()},
        "MLP 结构": HIDDEN,
        "训练轮数": EPOCHS,
        "批大小": BATCH,
        "学习率": LR,
        "岭回归正则": RIDGE_ALPHA,
        "时间常数": TAUS,
        "窗口宽度": WINS,
        "最佳版本": best,
        "最佳折外 MAE": float(res.MAE.min()),
        "提交预测范围": [float(test_pred.min()), float(test_pred.max())],
        "总用时秒": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "run_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log("全部完成，总用时 %.1f 秒" % (time.time() - t0))
    print("\n" + res.to_string(index=False))


if __name__ == "__main__":
    main()
