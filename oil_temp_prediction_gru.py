"""实验四 变压器油温预测 —— 改进版主代码（GRU 序列模型）。

与前版手工多尺度特征方案的差别：
  原方案把每个预测位置当成独立样本，用固定滤波特征加共享 MLP 回归；
  本方案把 168 小时计划当作一条序列，用 GRU 逐时递推维护隐状态，
  能够表达随工况变化的非线性热惯性和模式切换，末 96 步输出油温。

运行方式：
  python oil_temp_prediction_gru.py            # 有检查点则直接预测，无则训练
  python oil_temp_prediction_gru.py --retrain  # 强制从头训练 55 轮
输出：
  output/submission.csv                        # 3389 行 × 96 列，UTF-8
  output/gru_metrics.json                      # 验证集指标与配置
依赖：numpy、pandas、torch（CPU 即可）。
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(OUT_DIR, "model")
CKPT = os.path.join(MODEL_DIR, "gru128_state.pt")

SEED = 42
HIDDEN = 128
EPOCHS = 55
LR = 2e-3
BATCH = 512
SPLIT = 11000        # 前 11000 条训练、后 2673 条做固定验证
N_STEPS = 96


def build_channels(x):
    """把原始 168x6 计划展开为 7 个通道：负荷、冷却、扰动、环温、辅助热、模式、指令标志。"""
    n = x.shape[0]
    nz = x[:, :, 4]
    mode = np.zeros((n, 168), np.float32)
    mode[:, 0] = x[:, 0, 4]
    cur = x[:, 0, 4].copy()
    for t in range(1, 168):
        cur = np.where(nz[:, t] != 0, nz[:, t], cur)
        mode[:, t] = cur
    return np.concatenate(
        [x[:, :, :4], x[:, :, 5:6], mode[:, :, None],
         (nz != 0).astype(np.float32)[:, :, None]], axis=2).astype(np.float32)


class GRUNet(nn.Module):
    def __init__(self, cin=7, hidden=HIDDEN):
        super().__init__()
        self.gru = nn.GRU(cin, hidden, 1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        z, _ = self.gru(x)
        return self.head(z[:, 72:, :]).squeeze(-1)   # 第 73~168 行对应未来 96 小时


def train_model(dtr, ytrn, dva, yva, ys, ym, seed=SEED):
    torch.manual_seed(seed)
    net = GRUNet()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=8e-5)
    t0 = time.time()
    best = 1e9
    best_state = None
    best_pred = None
    for ep in range(EPOCHS):
        net.train()
        idx = torch.randperm(len(dtr))
        for s in range(0, len(dtr), BATCH):
            k = idx[s:s + BATCH]
            loss = (net(dtr[k]) - ytrn[k]).abs().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sch.step()
        if ep % 5 == 0 or ep == EPOCHS - 1:
            net.eval()
            with torch.no_grad():
                pv = net(dva).numpy() * ys + ym
            v = float(np.abs(pv - yva).mean())
            if v < best:
                best = v
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                best_pred = pv
            print("ep %2d  val MAE %.4f  best %.4f  %.0fs"
                  % (ep + 1, v, best, time.time() - t0), flush=True)
    return net, best_state, best_pred, best


def predict(net, arr, ym, ys):
    net.eval()
    xt = torch.from_numpy(arr)
    outs = []
    with torch.no_grad():
        for s in range(0, len(xt), 256):
            outs.append(net(xt[s:s + 256]).numpy())
    return np.concatenate(outs) * ys + ym


def main():
    retrain = "--retrain" in sys.argv
    os.makedirs(MODEL_DIR, exist_ok=True)

    x_tr = np.load(os.path.join(BASE_DIR, "train_x.npy")).astype(np.float32)
    y_tr = np.load(os.path.join(BASE_DIR, "train_y.npy")).astype(np.float32)
    x_te = np.load(os.path.join(BASE_DIR, "test_x.npy")).astype(np.float32)

    d_tr = build_channels(x_tr)
    mu = d_tr[:SPLIT].reshape(-1, 7).mean(0)
    sd = d_tr[:SPLIT].reshape(-1, 7).std(0) + 1e-6
    d_tr = ((d_tr - mu) / sd).astype(np.float32)
    d_te = ((build_channels(x_te) - mu) / sd).astype(np.float32)
    ym = float(y_tr[:SPLIT].mean())
    ys = float(y_tr[:SPLIT].std())
    y_n = ((y_tr - ym) / ys).astype(np.float32)

    dtr = torch.from_numpy(d_tr[:SPLIT])
    ytrn = torch.from_numpy(y_n[:SPLIT])
    dva = torch.from_numpy(d_tr[SPLIT:])
    yva = y_tr[SPLIT:]

    metrics_path = os.path.join(OUT_DIR, "gru_metrics.json")
    if os.path.exists(CKPT) and not retrain:
        net = GRUNet()
        net.load_state_dict(torch.load(CKPT))
        pv = predict(net, d_tr[SPLIT:], ym, ys)
        val_mae = float(np.abs(pv - yva).mean())
        print("载入已有模型 %s" % CKPT)
        print("验证集 MAE %.4f" % val_mae)
        best = val_mae
    else:
        net, best_state, pv, best = train_model(dtr, ytrn, dva, yva, ys, ym)
        net.load_state_dict(best_state)
        torch.save(best_state, CKPT)
        np.save(os.path.join(MODEL_DIR, "gru128_valpred.npy"), pv)
        print("训练完成，验证集 MAE %.4f，模型已保存" % best)

    # 误差分解
    pv = predict(net, d_tr[SPLIT:], ym, ys)
    resid = pv - yva
    by_step = np.abs(resid).mean(0)
    print("验证集逐步 MAE 首步 %.3f 末步 %.3f 最大 %.3f"
          % (by_step[0], by_step[-1], by_step.max()))
    print("样本均值偏差 std %.4f  相邻步残差相关 %.3f"
          % (resid.mean(1).std(), np.corrcoef(resid[:, :-1].ravel(), resid[:, 1:].ravel())[0, 1]))

    # 预测测试集并写提交
    pred = predict(net, d_te, ym, ys)
    pred = np.clip(pred, 0.0, 150.0)
    assert pred.shape == (len(x_te), N_STEPS) and np.isfinite(pred).all()

    sample = pd.read_csv(os.path.join(BASE_DIR, "sample_submission.csv"), dtype={"sample_id": str})
    sub = sample.copy()
    cols = list(sample.columns[1:])
    sub[cols] = pred
    out_path = os.path.join(OUT_DIR, "submission.csv")
    sub.to_csv(out_path, index=False, encoding="utf-8")
    print("已写入", out_path, "形状", sub.shape)

    info = {
        "model": "GRU hidden=%d epochs=%d lr=%g batch=%d split=%d seed=%d" %
                 (HIDDEN, EPOCHS, LR, BATCH, SPLIT, SEED),
        "val_mae": round(best, 4),
        "val_mae_by_step_first_last": [round(float(by_step[0]), 4), round(float(by_step[-1]), 4)],
        "sample_bias_std": round(float(resid.mean(1).std()), 4),
        "resid_lag1_corr": round(float(np.corrcoef(resid[:, :-1].ravel(), resid[:, 1:].ravel())[0, 1]), 4),
        "pred_range": [round(float(pred.min()), 3), round(float(pred.max()), 3)],
        "train_rows": int(SPLIT), "val_rows": int(len(x_tr) - SPLIT), "test_rows": int(len(x_te)),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
