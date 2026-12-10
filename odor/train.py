# -*- coding: utf-8 -*-
"""
学習ツール

使い方:  python3 train.py            （data/features.csv を使う）
        python3 train.py ファイル名   （別のCSVを使う）

・品質が ok の測定だけを使う
・評価は「人単位」で分ける（学習に使っていない人で当たるかを見る）
・ランダムフォレストとロジスティック回帰を比べ、良い方を models/odor_model.pkl に保存
"""
import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from odor_core import LABELS, LABELS_JA, feature_columns, features_path, load_config


def main():
    cfg = load_config()
    path = sys.argv[1] if len(sys.argv) > 1 else features_path(cfg)
    if not os.path.exists(path):
        print(f"{path} がありません。先に collect.py でデータを集めてください。")
        return
    df = pd.read_csv(path)
    feats = feature_columns(cfg["heater_profiles"])
    missing = [c for c in feats if c not in df.columns]
    if missing:
        print("このCSVは今のヒーター設定と列が合いません:", missing[:4], "...")
        return

    n_all = len(df)
    df = df[(df["quality"] == "ok") & (df["label"].isin(LABELS))].dropna(subset=feats)
    if "warming_up" in df.columns:
        df = df[df["warming_up"].fillna(0).astype(int) == 0]
    print(f"全 {n_all} 件のうち、学習に使える（品質ok・ラベルあり・温まった後）: {len(df)} 件\n")

    summary = df.groupby("label").agg(件数=("session_id", "count"), 人数=("participant", "nunique"))
    summary.index = [f"{i}（{LABELS_JA.get(i, i)}）" for i in summary.index]
    print(summary.to_string(), "\n")

    classes = sorted(df["label"].unique())
    if len(classes) < 2:
        print("ラベルが2種類以上そろってから学習してください。")
        return
    small = summary[summary["件数"] < 10]
    if len(small):
        print("⚠ 件数が10件未満のラベルがあります。結果はまだ参考程度です。\n")

    X = df[feats].astype(float)
    y = df["label"].values
    groups = df["participant"].astype(str).values
    n_groups = len(set(groups))
    if n_groups >= 3:
        cv = GroupKFold(n_splits=min(5, n_groups))
        split_note = f"人単位で{cv.n_splits}分割（学習に使っていない人でテスト）"
        cv_kwargs = {"groups": groups}
    else:
        min_count = int(pd.Series(y).value_counts().min())
        cv = StratifiedKFold(n_splits=max(2, min(5, min_count)), shuffle=True, random_state=0)
        split_note = "⚠ 参加者が3人未満のため測定単位で分割（実際より良く見えます）"
        cv_kwargs = {}
    print("評価方法:", split_note, "\n")

    candidates = {
        "ランダムフォレスト": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                   class_weight="balanced", random_state=0),
        "ロジスティック回帰": make_pipeline(StandardScaler(),
                                          LogisticRegression(max_iter=2000, class_weight="balanced")),
    }
    best = None
    lines = []
    for name, model in candidates.items():
        try:
            pred = cross_val_predict(model, X, y, cv=cv, **cv_kwargs)
        except ValueError as e:
            print(f"{name}: 評価できませんでした（{e}）")
            continue
        f1 = f1_score(y, pred, average="macro")
        acc = (pred == y).mean()
        print(f"■ {name}　正解率 {acc*100:.1f}%　マクロF1 {f1:.3f}")
        rep = classification_report(y, pred, labels=classes, zero_division=0)
        cm = pd.DataFrame(confusion_matrix(y, pred, labels=classes),
                          index=[f"正解:{c}" for c in classes], columns=[f"予測:{c}" for c in classes])
        print(rep)
        print("混同行列（行=正解、列=予測）")
        print(cm.to_string(), "\n")
        lines += [f"## {name}  acc={acc:.3f}  macroF1={f1:.3f}", rep, cm.to_string(), ""]
        if best is None or f1 > best[1]:
            best = (name, f1, model)

    if best is None:
        return
    name, f1, model = best
    model.fit(X, y)
    os.makedirs(os.path.dirname(cfg["model_path"]), exist_ok=True)
    bundle = {"model": model, "features": feats, "labels": classes, "model_name": name,
              "macro_f1_cv": f1, "trained_at": datetime.now().isoformat(timespec="seconds"),
              "n_samples": int(len(df)), "n_participants": int(n_groups),
              "heater_profiles": cfg["heater_profiles"]}
    joblib.dump(bundle, cfg["model_path"])
    report = os.path.join(os.path.dirname(cfg["model_path"]), "train_report.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write(f"{bundle['trained_at']}  {path}\n{split_note}\n\n" + "\n".join(lines))
    print(f"→ 「{name}」を採用して {cfg['model_path']} に保存しました（評価の詳細: {report}）")
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
        print("\nよく効いている特徴（上位8）")
        print(imp.head(8).round(3).to_string())
    print("\nserver.py を再起動すると新しいモデルが使われます（sudo systemctl restart odor-sensor）")


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()
