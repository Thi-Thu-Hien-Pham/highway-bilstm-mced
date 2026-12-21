"""Benchmark leakage-free tabular baselines, 5-fold CV, and matched Highway-BiLSTM control on GSE211692.

Reproduces the direct tabular baseline comparisons reported in Table 3 of the revised manuscript:
- Task 1 (binary pan-cancer screening, N = 12,952 train / 3,238 test)
- Task 2 (13-class tissue-of-origin localization, N = 7,936 train / 1,985 test)
- Models: XGBoost, LightGBM, CatBoost, TabNet, Stream-B-only Tabular MLP, and optional
  matched Highway-BiLSTM control (d_h = 128, 8-head MHA, 35 epochs)
- Internal 5-fold stratified CV on Task 2 training split with ANOVA + StandardScaler fitted
  strictly inside each fold.

If the parsed NPZ archive is not present, the script downloads and parses the official
GSE211692 series matrix and processed expression matrix from NCBI GEO into ``--cache-dir``.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from highway_bilstm.constants import CANCER_CLASSES, SEED, set_seed
from highway_bilstm.data.gse211692 import download_discovery_cohort, extract_processed_mirnome
from highway_bilstm.models.highway_bilstm import HighwayBiLSTM
from highway_bilstm.models.tabular_mlp import StreamBHighwayMLP


def _select_anova_top_k(X_train: np.ndarray, y_train: np.ndarray, top_k: int = 150) -> np.ndarray:
    f_vals, _ = f_classif(X_train, y_train)
    f_vals = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
    return np.argsort(f_vals)[::-1][:top_k]


def _eval_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    is_healthy: np.ndarray,
    is_benign: np.ndarray,
) -> dict[str, float]:
    ctrl = y_true == 0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "sensitivity": round(float(recall_score(y_true, y_pred)) * 100.0, 2),
        "specificity_combined": round(float((y_pred[ctrl] == 0).mean()) * 100.0, 2),
        "specificity_healthy": round(float((y_pred[is_healthy] == 0).mean()) * 100.0, 2),
        "specificity_benign": round(float((y_pred[is_benign] == 0).mean()) * 100.0, 2),
        "precision": round(float(precision_score(y_true, y_pred)) * 100.0, 2),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def _eval_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    stages_test: np.ndarray,
) -> dict[str, float | int | None]:
    early_mask = np.isin(stages_test, ["Stage 0", "Stage I", "Stage II"])
    early_acc = float(accuracy_score(y_true[early_mask], y_pred[early_mask])) * 100.0 if early_mask.any() else None
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "macro_ovr_auc": round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")), 4),
        "early_stage_0_2_acc": round(early_acc, 2) if early_acc is not None else None,
        "early_stage_n": int(early_mask.sum()),
    }


def _train_torch_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    seed: int = SEED,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    wd: float = 1e-4,
    label_smoothing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dim = 1 if n_classes == 2 else n_classes
    model = StreamBHighwayMLP(X_tr.shape[1], out_dim, hidden_dim=256, dropout=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.BCEWithLogitsLoss() if n_classes == 2 else nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    ds_tr = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32 if n_classes == 2 else torch.long),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)

    best_score = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits.squeeze(-1), yb) if n_classes == 2 else criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vl = model(X_val_t)
            if n_classes == 2:
                vpred = (torch.sigmoid(vl.squeeze(-1)).cpu().numpy() >= 0.5).astype(int)
                score = f1_score(y_val, vpred)
            else:
                vpred = vl.argmax(dim=1).cpu().numpy()
                score = f1_score(y_val, vpred, average="weighted")
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        tl = model(X_te_t)
        if n_classes == 2:
            probs = torch.sigmoid(tl.squeeze(-1)).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
        else:
            probs = torch.softmax(tl, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
    return preds, probs


def _train_matched_hbilstm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    st_te: np.ndarray,
    seed: int = SEED,
    epochs: int = 35,
    batch_size: int = 64,
) -> dict[str, float | int]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HighwayBiLSTM(
        step_dim=5,
        flat_dim=X_tr.shape[1],
        hidden_dim=128,
        num_layers=2,
        attn_type="multihead",
        num_heads=8,
        highway_dim=256,
        highway_layers=2,
        fused_dim=256,
        dropout=0.20,
        num_classes=len(CANCER_CLASSES),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    dl_tr = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)

    best_f1 = -1.0
    best_state = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb.view(-1, 30, 5), xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vl, _ = model(X_val_t.view(-1, 30, 5), X_val_t)
            wf1 = f1_score(y_val, vl.argmax(dim=1).cpu().numpy(), average="weighted")
            if wf1 > best_f1:
                best_f1 = wf1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 7 == 0 or ep == epochs:
            print(f"  [Matched Highway-BiLSTM] Ep {ep:2d}/{epochs} ({time.time()-t0:.1f}s) val_wF1={wf1:.4f} (best={best_f1:.4f})")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        tl, _ = model(X_te_t.view(-1, 30, 5), X_te_t)
        probs = torch.softmax(tl, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

    metrics = _eval_multiclass(y_te, preds, probs, st_te)
    metrics["best_val_wf1"] = round(float(best_f1), 4)
    metrics["elapsed_s"] = round(time.time() - t0, 1)
    return metrics


def _write_table3_csv(results: dict, out_csv: Path) -> None:
    rows = []
    t1 = results["task1_binary"]
    t2 = results["task2_too"]
    cv = results.get("task2_5fold_cv", {})
    for name in ("XGBoost", "LightGBM", "CatBoost", "TabNet", "Tabular_MLP"):
        b = t1.get(name, {})
        m = t2.get(name, {})
        c = cv.get(name, {})
        rows.append(
            {
                "Model": name,
                "Task1_Accuracy_Pct": b.get("accuracy"),
                "Task1_Sensitivity_Pct": b.get("sensitivity"),
                "Task1_Specificity_Combined_Pct": b.get("specificity_combined"),
                "Task1_Specificity_Healthy_Pct": b.get("specificity_healthy"),
                "Task1_Specificity_Benign_Pct": b.get("specificity_benign"),
                "Task1_ROC_AUC": b.get("roc_auc"),
                "Task2_TOO_Accuracy_Pct": m.get("accuracy"),
                "Task2_Weighted_F1": m.get("weighted_f1"),
                "Task2_Macro_F1": m.get("macro_f1"),
                "Task2_Macro_OvR_AUC": m.get("macro_ovr_auc"),
                "Task2_Stage0_2_Acc_Pct": m.get("early_stage_0_2_acc"),
                "Task2_5Fold_CV_Mean_Pct": c.get("mean_acc"),
                "Task2_5Fold_CV_Std_Pct": c.get("std_acc"),
            }
        )
    mh = results.get("matched_highway_bilstm")
    if mh:
        rows.append(
            {
                "Model": "Highway_BiLSTM_Matched_Ctrl",
                "Task2_TOO_Accuracy_Pct": mh.get("accuracy"),
                "Task2_Weighted_F1": mh.get("weighted_f1"),
                "Task2_Macro_F1": mh.get("macro_f1"),
                "Task2_Macro_OvR_AUC": mh.get("macro_ovr_auc"),
                "Task2_Stage0_2_Acc_Pct": mh.get("early_stage_0_2_acc"),
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark leakage-free tabular baselines on GSE211692.")
    parser.add_argument("--npz", default="data_cache/gse211692_processed.npz", help="Parsed processed GSE211692 NPZ.")
    parser.add_argument("--series-matrix", default="data_cache/GSE211692_series_matrix.txt.gz")
    parser.add_argument("--processed-matrix", default="data_cache/GSE211692_processed_data_matrix.txt.gz")
    parser.add_argument("--cache-dir", default="data_cache", help="Directory for GEO downloads if NPZ is missing.")
    parser.add_argument("--output-dir", default="outputs/tabular_baselines", help="Output directory.")
    parser.add_argument("--top-k", type=int, default=150, help="Number of ANOVA-selected miRNAs.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--mlp-epochs", type=int, default=50)
    parser.add_argument("--matched-epochs", type=int, default=35)
    parser.add_argument("--skip-cv", action="store_true", help="Skip 5-fold stratified CV on Task 2 train split.")
    parser.add_argument("--skip-matched-hbilstm", action="store_true", help="Skip matched Highway-BiLSTM control.")
    args = parser.parse_args()

    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from pytorch_tabnet.tab_model import TabNetClassifier
    from xgboost import XGBClassifier

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = Path(args.npz)

    if not npz_path.exists():
        print(f"{npz_path} not found — downloading and parsing official GEO GSE211692 processed matrix...")
        downloaded = download_discovery_cohort(args.cache_dir, download_processed_matrix=True)
        sm_path = Path(args.series_matrix) if Path(args.series_matrix).exists() else downloaded["series_matrix"]
        pm_path = Path(args.processed_matrix) if Path(args.processed_matrix).exists() else downloaded["processed_matrix"]
        extract_processed_mirnome(sm_path, pm_path, npz_path)

    data = np.load(npz_path, allow_pickle=True)
    X_all = data["matrix"].astype(np.float32)
    organs = data["organs"]
    binary_classes = data["binary_classes"]
    stages = data["stages"]

    results: dict = {
        "task1_binary": {},
        "task2_too": {},
        "task2_5fold_cv": {},
        "matched_highway_bilstm": None,
        "meta": {
            "seed": args.seed,
            "n_total": int(len(X_all)),
            "n_features": int(X_all.shape[1]),
            "top_k_anova": args.top_k,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
    }

    # --- Task 1: Binary screening ---
    print("\n=== TASK 1: BINARY PAN-CANCER SCREENING ===")
    tr_idx, te_idx = train_test_split(np.arange(len(organs)), test_size=0.20, random_state=args.seed, stratify=organs)
    y_bin = (binary_classes == "cancer").astype(np.int64)
    is_healthy_te = ((binary_classes == "non_cancer") & (organs == "VOL"))[te_idx]
    is_benign_te = ((binary_classes == "non_cancer") & (organs != "VOL"))[te_idx]
    tr_sub_r, val_r = train_test_split(np.arange(len(tr_idx)), test_size=0.15, random_state=args.seed, stratify=organs[tr_idx])

    top_t1 = _select_anova_top_k(X_all[tr_idx], y_bin[tr_idx], top_k=args.top_k)
    sc_t1 = StandardScaler()
    X_tr_s = sc_t1.fit_transform(X_all[tr_idx][:, top_t1]).astype(np.float32)
    X_te_s = sc_t1.transform(X_all[te_idx][:, top_t1]).astype(np.float32)
    y_tr, y_te = y_bin[tr_idx], y_bin[te_idx]

    xgb_b = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", random_state=args.seed, eval_metric="logloss", n_jobs=-1)
    xgb_b.fit(X_tr_s, y_tr)
    p = xgb_b.predict_proba(X_te_s)[:, 1]
    results["task1_binary"]["XGBoost"] = _eval_binary(y_te, (p >= 0.5).astype(int), p, is_healthy_te, is_benign_te)

    lgb_b = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                           random_state=args.seed, verbosity=-1, n_jobs=-1)
    lgb_b.fit(X_tr_s, y_tr)
    p = lgb_b.predict_proba(X_te_s)[:, 1]
    results["task1_binary"]["LightGBM"] = _eval_binary(y_te, (p >= 0.5).astype(int), p, is_healthy_te, is_benign_te)

    cb_b = CatBoostClassifier(iterations=800, depth=6, learning_rate=0.05, random_seed=args.seed, verbose=0, thread_count=-1)
    cb_b.fit(X_tr_s, y_tr)
    p = cb_b.predict_proba(X_te_s)[:, 1]
    results["task1_binary"]["CatBoost"] = _eval_binary(y_te, (p >= 0.5).astype(int), p, is_healthy_te, is_benign_te)

    tab_b = TabNetClassifier(n_d=32, n_a=32, n_steps=4, gamma=1.3, lambda_sparse=1e-4,
                             optimizer_fn=torch.optim.Adam, optimizer_params={"lr": 2e-2},
                             scheduler_params={"step_size": 15, "gamma": 0.9},
                             scheduler_fn=torch.optim.lr_scheduler.StepLR,
                             mask_type="entmax", seed=args.seed, verbose=0)
    tab_b.fit(X_tr_s[tr_sub_r], y_tr[tr_sub_r], eval_set=[(X_tr_s[val_r], y_tr[val_r])],
              eval_metric=["auc"], max_epochs=80, patience=15, batch_size=256, virtual_batch_size=128)
    p = tab_b.predict_proba(X_te_s)[:, 1]
    results["task1_binary"]["TabNet"] = _eval_binary(y_te, (p >= 0.5).astype(int), p, is_healthy_te, is_benign_te)

    pred_m, p = _train_torch_mlp(X_tr_s[tr_sub_r], y_tr[tr_sub_r], X_tr_s[val_r], y_tr[val_r], X_te_s,
                                 n_classes=2, seed=args.seed, epochs=args.mlp_epochs)
    results["task1_binary"]["Tabular_MLP"] = _eval_binary(y_te, pred_m, p, is_healthy_te, is_benign_te)
    for k, v in results["task1_binary"].items():
        print(f"  {k:12s}: acc={v['accuracy']:.2f}% auc={v['roc_auc']:.4f} healthy={v['specificity_healthy']:.2f}% benign={v['specificity_benign']:.2f}%")

    # --- Task 2: 13-class TOO ---
    print("\n=== TASK 2: 13-CLASS TOO LOCALIZATION ===")
    c2i = {c: i for i, c in enumerate(CANCER_CLASSES)}
    cmask = (binary_classes == "cancer") & np.isin(organs, CANCER_CLASSES)
    Xc = X_all[cmask]
    yc = np.array([c2i[c] for c in organs[cmask]], dtype=np.int64)
    sc_c = stages[cmask]

    tr_c, te_c = train_test_split(np.arange(len(Xc)), test_size=0.20, random_state=args.seed, stratify=yc)
    X_tr_raw, X_te_raw = Xc[tr_c], Xc[te_c]
    y_tr, y_te = yc[tr_c], yc[te_c]
    st_te = sc_c[te_c]

    top_t2 = _select_anova_top_k(X_tr_raw, y_tr, top_k=args.top_k)
    sc_t2 = StandardScaler()
    X_tr_s = sc_t2.fit_transform(X_tr_raw[:, top_t2]).astype(np.float32)
    X_te_s = sc_t2.transform(X_te_raw[:, top_t2]).astype(np.float32)
    tr_sub_r, val_r = train_test_split(np.arange(len(y_tr)), test_size=0.15, random_state=args.seed, stratify=y_tr)

    xgb_m = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", objective="multi:softprob", num_class=13, random_state=args.seed,
                          eval_metric="mlogloss", n_jobs=-1)
    xgb_m.fit(X_tr_s, y_tr)
    pm = xgb_m.predict_proba(X_te_s)
    results["task2_too"]["XGBoost"] = _eval_multiclass(y_te, pm.argmax(axis=1), pm, st_te)

    lgb_m = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                           objective="multiclass", num_class=13, random_state=args.seed, verbosity=-1, n_jobs=-1)
    lgb_m.fit(X_tr_s, y_tr)
    pm = lgb_m.predict_proba(X_te_s)
    results["task2_too"]["LightGBM"] = _eval_multiclass(y_te, pm.argmax(axis=1), pm, st_te)

    cb_m = CatBoostClassifier(iterations=800, depth=6, learning_rate=0.05, loss_function="MultiClass",
                              random_seed=args.seed, verbose=0, thread_count=-1)
    cb_m.fit(X_tr_s, y_tr)
    pm = cb_m.predict_proba(X_te_s)
    results["task2_too"]["CatBoost"] = _eval_multiclass(y_te, pm.argmax(axis=1), pm, st_te)

    tab_m = TabNetClassifier(n_d=32, n_a=32, n_steps=4, gamma=1.3, lambda_sparse=1e-4,
                             optimizer_fn=torch.optim.Adam, optimizer_params={"lr": 2e-2},
                             scheduler_params={"step_size": 15, "gamma": 0.9},
                             scheduler_fn=torch.optim.lr_scheduler.StepLR,
                             mask_type="entmax", seed=args.seed, verbose=0)
    tab_m.fit(X_tr_s[tr_sub_r], y_tr[tr_sub_r], eval_set=[(X_tr_s[val_r], y_tr[val_r])],
              eval_metric=["accuracy"], max_epochs=100, patience=18, batch_size=256, virtual_batch_size=128)
    pm = tab_m.predict_proba(X_te_s)
    results["task2_too"]["TabNet"] = _eval_multiclass(y_te, pm.argmax(axis=1), pm, st_te)

    pred_m, pm = _train_torch_mlp(X_tr_s[tr_sub_r], y_tr[tr_sub_r], X_tr_s[val_r], y_tr[val_r], X_te_s,
                                  n_classes=13, seed=args.seed, epochs=args.mlp_epochs, label_smoothing=0.03)
    results["task2_too"]["Tabular_MLP"] = _eval_multiclass(y_te, pred_m, pm, st_te)
    for k, v in results["task2_too"].items():
        print(f"  {k:12s}: acc={v['accuracy']:.2f}% wF1={v['weighted_f1']:.4f} mF1={v['macro_f1']:.4f} auc={v['macro_ovr_auc']:.4f}")

    # --- Optional: 5-fold stratified CV with strict in-fold preprocessing ---
    if not args.skip_cv:
        print("\n=== TASK 2: 5-FOLD CV (STRICT IN-FOLD PREPROCESSING) ===")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        cv_scores: dict[str, list[float]] = {"XGBoost": [], "LightGBM": [], "Tabular_MLP": []}
        for ftr, fva in skf.split(X_tr_raw, y_tr):
            top_f = _select_anova_top_k(X_tr_raw[ftr], y_tr[ftr], top_k=args.top_k)
            sc_f = StandardScaler()
            Xf_tr = sc_f.fit_transform(X_tr_raw[ftr][:, top_f]).astype(np.float32)
            Xf_va = sc_f.transform(X_tr_raw[fva][:, top_f]).astype(np.float32)

            mx = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                               tree_method="hist", objective="multi:softprob", num_class=13, random_state=args.seed, n_jobs=-1)
            mx.fit(Xf_tr, y_tr[ftr])
            cv_scores["XGBoost"].append(float(accuracy_score(y_tr[fva], mx.predict(Xf_va)) * 100.0))

            ml = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                                objective="multiclass", num_class=13, random_state=args.seed, verbosity=-1, n_jobs=-1)
            ml.fit(Xf_tr, y_tr[ftr])
            cv_scores["LightGBM"].append(float(accuracy_score(y_tr[fva], ml.predict(Xf_va)) * 100.0))

            pm_f, _ = _train_torch_mlp(Xf_tr, y_tr[ftr], Xf_va, y_tr[fva], Xf_va,
                                       n_classes=13, seed=args.seed, epochs=45, label_smoothing=0.03)
            cv_scores["Tabular_MLP"].append(float(accuracy_score(y_tr[fva], pm_f) * 100.0))

        for name, vals in cv_scores.items():
            results["task2_5fold_cv"][name] = {
                "mean_acc": round(float(np.mean(vals)), 2),
                "std_acc": round(float(np.std(vals, ddof=1)), 2),
                "folds": [round(float(v), 2) for v in vals],
            }
            print(f"  {name:12s}: {np.mean(vals):.2f}% +/- {np.std(vals, ddof=1):.2f}%")

    # --- Optional: Matched Highway-BiLSTM preprocessing control ---
    if not args.skip_matched_hbilstm:
        print("\n=== TASK 2: MATCHED HIGHWAY-BILSTM CONTROL ===")
        results["matched_highway_bilstm"] = _train_matched_hbilstm(
            X_tr_s[tr_sub_r], y_tr[tr_sub_r], X_tr_s[val_r], y_tr[val_r],
            X_te_s, y_te, st_te, seed=args.seed, epochs=args.matched_epochs,
        )
        print(f"  Matched Highway-BiLSTM: {results['matched_highway_bilstm']}")

    json_out = out_dir / "tabular_baselines_results.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    csv_out = out_dir / "table3_tabular_baselines.csv"
    _write_table3_csv(results, csv_out)
    print(f"\nSaved {json_out} and {csv_out}")


if __name__ == "__main__":
    main()
