# -*- coding: utf-8 -*-
"""
データ収集ツール（対話式）

使い方:  python3 collect.py
  ※ server.py（odor-sensor サービス）が動いているときは先に止める:
     sudo systemctl stop odor-sensor

1回ごとに「参加者ID・ラベル・簡単な質問」を入力し、合図に合わせて吹いてもらう。
結果は data/features.csv（1回=1行）と data/sessions/<ID>.csv（生データ）に保存される。
"""
import sys
import threading
import time

from odor_core import (ADULT_ONLY_LABELS, LABELS, LABELS_JA, Station, load_config)

MENU = [("normal", "1"), ("alcohol", "2"), ("tobacco", "3"), ("garlic", "4"), ("coffee", "5"),
        ("blank", "6"), ("sample", "7")]


def ask(prompt, default=None):
    v = input(prompt).strip()
    return v if v else (default or "")


def yn(prompt):
    while True:
        v = input(prompt + " (y/n) > ").strip().lower()
        if v in ("y", "n"):
            return v == "y"
        print("  y か n で答えてください")


def countdown_phase(name, dur, scale):
    label = {"purge": "換気中（ファンON）", "baseline": "基準値を測定中（そのまま待ってください）",
             "blow": "▶▶ 今です！ じょうごの2〜3cm手前から吹いてください",
             "hold": "息を閉じ込めて測定中", "recover": "換気して元に戻しています"}.get(name, name)
    print(f"\n[{name}] {label}  ({dur}秒)")
    if name == "blow":   # カウントダウンは別スレッドで（測定の時間を延ばさないため）
        def cd():
            for i in range(int(dur), 0, -1):
                print(f"   ...{i}", flush=True)
                time.sleep(scale)
        threading.Thread(target=cd, daemon=True).start()


def main():
    cfg = load_config()
    st = Station(cfg).start()
    print("=" * 56)
    print(" においデータ収集ツール（1回=約1分）")
    print("=" * 56)
    if st.warming_up():
        print(f"※ 起動直後です。センサーが温まるまで約{cfg['warmup_s']//60}分は")
        print("  値が安定しません（この間の測定には warming_up=1 が付きます）")

    last_pid = ""
    while True:
        print("\n----- 新しい測定 -----")
        pid = ask(f"参加者ID（例 P01。名前は入れない）[Enter={last_pid or 'なし'}] > ", last_pid)
        if not pid:
            print("参加者IDを入れてください")
            continue
        last_pid = pid
        names = dict(LABELS_JA, sample="見本（人以外）")
        print("ラベル: " + "  ".join(f"[{n}]{names[k]}" for k, n in MENU) + "  [9]終了")
        c = ask("番号 > ")
        if c == "9":
            break
        lab = {n: k for k, n in MENU}.get(c)
        if not lab:
            print("番号が正しくありません")
            continue

        meta = {"participant": pid, "label": lab}
        if lab in ADULT_ONLY_LABELS:
            print("\n※ 酒・たばこのデータは、成人の協力者が普段の生活の中で")
            print("   すでにその状態のときだけ記録します（データのために飲酒・喫煙をしてもらわない）。")
            if not yn("この参加者は成人で、本人の同意を得ていますか？"):
                print("→ このラベルでは記録しません。")
                continue
            meta["is_adult"] = 1
        if lab == "sample":
            meta["sample_name"] = ask("見本の名前（例 coffee_cup, garlic_slice）> ", "sample")
            meta["participant"] = "SAMPLE"
        if lab not in ("blank", "sample"):
            print("\n質問（あてはまるものに y）")
            meta["q_garlic_2h"] = int(yn("  2時間以内に、にんにく・キムチ・ニラなどを食べた"))
            meta["q_coffee_30m"] = int(yn("  30分以内にコーヒーを飲んだ"))
            meta["q_meal_1h"] = int(yn("  1時間以内に食事をした"))
            meta["q_brush_30m"] = int(yn("  30分以内に歯みがきをした"))
            meta["q_mouthwash_30m"] = int(yn("  30分以内にマウスウォッシュ・アルコール除菌を使った"))
            if lab == "garlic" and not meta["q_garlic_2h"]:
                print("  ⚠ ラベルは「にんにく」ですが、質問では食べていない答えです。確認してください。")
            if lab == "coffee" and not meta["q_coffee_30m"]:
                print("  ⚠ ラベルは「コーヒー」ですが、質問では飲んでいない答えです。確認してください。")
            if lab == "normal" and (meta["q_garlic_2h"] or meta["q_coffee_30m"]):
                print("  ⚠ ラベルは「普通の息」ですが、にんにく・コーヒーの答えが y です。確認してください。")
        meta["note"] = ask("メモ（任意）> ")

        if lab == "blank":
            print("\n今回は【吹かずに】そのまま待ってください。")
        else:
            print("\n合図が出たら、じょうごに口を付けず2〜3cm手前から4秒吹いてください。")
        input("準備ができたら Enter > ")

        st.start_session(meta, on_phase=lambda n, d: countdown_phase(n, d, cfg["time_scale"]), wait=True)
        r = st.last_result
        q = r["quality"]
        print("\n===== 結果 =====")
        print(f"  ID: {r['session_id']}   品質: {q}")
        for why in r["reasons"]:
            print(f"  理由: {why}")
        f = r.get("features") or {}
        if f:
            t_mid = int(cfg["heater_profiles"][len(cfg["heater_profiles"]) // 2][0])
            print(f"  湿度の上昇: {f['d_rh']:.1f}%RH   {t_mid}℃での下がり具合: {f[f'lr_min_{t_mid}']:+.3f}")
        if r.get("label"):
            print(f"  （参考）今のモデルの判定: {LABELS_JA.get(r['label'], r['label'])}  確信度 {r['confidence']:.2f}")
        if q == "no_breath" and lab != "blank":
            print("  → 息が入っていないようです。距離と吹く長さを確認して、もう一度測ってください。")
        print("  保存しました（品質に関係なく保存。学習では quality=ok だけを使います）")

    st.stop()
    print("終了しました。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n中断しました。")
        sys.exit(0)
