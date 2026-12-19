"""
사례 10: 2026 MLB 정규시즌 완전 블라인드 검증 (모델·규칙·구간 보정 재학습 없이 그대로 시험)

핵심 발견:
  2026 MLB ABS 챌린지 도입으로 Statcast `sz_top`/`sz_bot` 정의가 바뀌며 존 높이가
  평균 1.831ft → 1.593ft(−13.0%)로 축소 → `z_norm`이 +14.3% 늘어나 2024~2025 모델에 스키마 드리프트 발생.
  이 스크립트는 ① 원본 2026(미보정)과 ② `sz_top`/`sz_bot` 단위 보정 후 2026 결과를 나란히 검증한다.

검증 3종 (2025 검증과 동일한 지표·절차, 2026 결과 누수 0%):
  1. 볼배합 코스 추천 백테스트: matchup_model.pkl (2024 학습) → 2026 투구 8,000구
  2. 계층 베이즈 90% 예측 구간·정확도: 2024+2025 학습 + 2024 전반기→후반기 δ² 고정 → 2026 전체
  3. 타자 스윙 모델 & 유형별 어택 앵글 규칙: batter_swing.pkl (2024+2025 학습) → 2025→2026 실제 스윙을 바꾼 타자들

실행:
  python validate_2026.py
  python validate_2026.py --only hier
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import backtest as BT
import build_batter_swing as BS
import build_hier as H
import build_matchup as B

D24_NAME = "statcast_2024-04-01_2024-09-30.csv"
D25_NAME = "statcast_2025-03-27_2025-09-28.csv"
D26_NAME = "statcast_2026-03-25_2026-09-27.csv"


def find_data_root(explicit=None):
    cands = [explicit, os.getcwd(), REPO, os.path.dirname(REPO)]
    for d in cands:
        if d and os.path.exists(os.path.join(d, D26_NAME)):
            return d
    raise FileNotFoundError(f"Could not find {D26_NAME} in {cands}")


def load_season_df(path):
    for c in list(BS.RAW) + ["estimated_woba_using_speedangle"]:
        if c not in B.COLS:
            B.COLS.append(c)
    df = B.load(path)
    df["grp"] = df["grp"].astype(int).clip(0, 2)
    return df


def align_2026_zone(d24, d25, d26, log):
    """2026 ABS `sz_top`/`sz_bot` 정의를 2024~2025 스트라이크존 좌표 단위로 정합 (투구 결과 미사용)"""
    pre_sz = pd.concat(
        [d24[["batter", "sz_top", "sz_bot"]], d25[["batter", "sz_top", "sz_bot"]]],
        ignore_index=True,
    ).groupby("batter")[["sz_top", "sz_bot"]].mean()
    b26_sz = d26.groupby("batter")[["sz_top", "sz_bot"]].mean()
    both_b = pre_sz.join(b26_sz, lsuffix="_pre", rsuffix="_26", how="inner")
    a_top, b_top = np.polyfit(both_b["sz_top_26"], both_b["sz_top_pre"], 1)
    a_bot, b_bot = np.polyfit(both_b["sz_bot_26"], both_b["sz_bot_pre"], 1)

    h25 = float((d25["sz_top"] - d25["sz_bot"]).mean())
    h26 = float((d26["sz_top"] - d26["sz_bot"]).mean())
    log("\n[스키마 진단] 2026 ABS 스트라이크존 정의 변화")
    log(f"  존 높이 평균: 2025 {h25:.3f}ft (sz_top {d25['sz_top'].mean():.3f}±{d25['sz_top'].std():.3f}) "
        f"→ 2026 {h26:.3f}ft (sz_top {d26['sz_top'].mean():.3f}±{d26['sz_top'].std():.3f}, {(h26/h25-1)*100:+.1f}%)")
    log(f"  z_norm 표준편차: 2025 {d25['z_norm'].std():.3f} → 2026 원본 {d26['z_norm'].std():.3f} "
        f"(실제 plate_z 표준편차: 2025 {d25['plate_z'].std():.3f} vs 2026 {d26['plate_z'].std():.3f})")

    adj = d26.copy()
    adj["sz_top"] = adj["batter"].map(pre_sz["sz_top"]).fillna(a_top * adj["sz_top"] + b_top)
    adj["sz_bot"] = adj["batter"].map(pre_sz["sz_bot"]).fillna(a_bot * adj["sz_bot"] + b_bot)
    adj["z_norm"] = (adj["plate_z"] - adj["sz_bot"]) / (adj["sz_top"] - adj["sz_bot"])
    adj = adj.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    same_ab = (adj["game_pk"] == adj["game_pk"].shift(1)) & (adj["at_bat_number"] == adj["at_bat_number"].shift(1))
    adj["prev_z"] = np.where(same_ab, adj["z_norm"].shift(1), np.nan)
    adj["d_z"] = adj["z_norm"] - adj["prev_z"]
    log(f"  단위 보정 후 2026 z_norm: mean={adj['z_norm'].mean():.3f}, std={adj['z_norm'].std():.3f} (공통 타자 {len(both_b)}명 기준)")
    return adj


def make_swing_df(df, year):
    sw = df.rename(columns=BS.RAW)
    sw = sw[(sw["swing"] == 1) & sw["bat_speed"].notna() & (sw["bat_speed"] >= 50)
            & ~sw["description"].isin(["foul_bunt", "missed_bunt"])].copy()
    sw["contact"] = 1 - sw["whiff"]
    sw["xwoba"] = sw["estimated_woba_using_speedangle"]
    sw["season"] = year
    for c in BS.SW:
        sw["m_" + c] = sw.groupby("batter")[c].transform("mean")
    return sw


def _eval_backtest_variant(M, df_samp, rec_cache, d24, d25, tag, log):
    done = set(pd.read_csv(rec_cache)["sid"]) if os.path.exists(rec_cache) else set()
    todo = df_samp[~df_samp["sid"].isin(done)]
    if len(todo) > 0:
        t0 = time.time()
        print(f"  [{tag}] 추천 계산: 완료 {len(done):,} / {len(df_samp):,}", flush=True)
        for i in range(0, len(todo), 250):
            part = BT.recommend_batch(M, todo.iloc[i:i + 250])
            part.to_csv(rec_cache, mode="a", header=not os.path.exists(rec_cache), index=False)
            done |= set(part["sid"])
            if len(done) % 2000 < 250 or len(done) == len(df_samp):
                print(f"    {len(done):,} / {len(df_samp):,} ({time.time() - t0:.0f}초)", flush=True)

    rec = pd.read_csv(rec_cache)
    ref = pd.concat([
        d24[["pitcher", "pitch_type", "stand", "strikes", "balls", "x_in", "z_norm"]],
        d25[["pitcher", "pitch_type", "stand", "strikes", "balls", "x_in", "z_norm"]],
    ], ignore_index=True)
    ref["ahead"] = np.sign(ref["strikes"] - ref["balls"])
    cur = df_samp.copy()
    cur["ahead"] = np.sign(cur["strikes"] - cur["balls"])
    typ = (ref.groupby(["pitcher", "pitch_type", "stand", "ahead"])[["x_in", "z_norm"]].mean()
              .rename(columns={"x_in": "typ_x", "z_norm": "typ_z"}).reset_index())
    cur = cur.merge(typ, on=["pitcher", "pitch_type", "stand", "ahead"], how="left")
    cur = cur.merge(rec.rename(columns={"rec_type": "pitch_type"}), on=["sid", "pitch_type"], how="inner")
    zh = cur["sz_top"] - cur["sz_bot"]
    cur["d_rec"] = np.hypot(cur["x_in"] - cur["rec_x"], (cur["z_norm"] - cur["rec_z"]) * zh)
    cur["d_typ"] = np.hypot(cur["x_in"] - cur["typ_x"], (cur["z_norm"] - cur["typ_z"]) * zh)
    cur = cur.dropna(subset=["d_typ"])

    y = cur[B.TARGET] - cur[B.TARGET].mean()
    for _ in range(6):
        for g in [["pitcher"], ["balls", "strikes"]]:
            y = y - y.groupby([cur[k] for k in g]).transform("mean")
    cur["y"] = y * 100

    log(f"\n--- [{tag}] 2026 투구 {len(cur):,}구 (모델: 2024 학습, 평소 위치: 2024~2025) ---")
    rows = []
    for col, label in (("d_rec", "추천 코스와의 거리"), ("d_typ", "평소 위치와의 거리")):
        b = pd.cut(cur[col], [0, 0.5, 1.0, 1.5, 99], labels=["0.5피트 이내", "0.5~1", "1~1.5", "1.5피트 넘게"])
        log(f"  [{label}]")
        for k, part in cur.groupby(b, observed=True):
            lo, hi = BT.ci(part["y"])
            log(f"    {k:<12}{len(part):>6,}구   {part['y'].mean():+6.2f}   95% [{lo:+.2f}, {hi:+.2f}]")
            rows.append({"variant": tag, "section": label, "bucket": str(k), "n": len(part),
                         "mean": float(part["y"].mean()), "lo": float(lo), "hi": float(hi)})

    a = cur[(cur["d_rec"] < 0.6) & (cur["d_typ"] > 0.9)]["y"]
    b_ = cur[(cur["d_typ"] < 0.6) & (cur["d_rec"] > 0.9)]["y"]
    diff = float(a.mean() - b_.mean())
    rng = np.random.default_rng(1)
    bs = [a.sample(frac=1, replace=True, random_state=rng.integers(1e9)).mean()
          - b_.sample(frac=1, replace=True, random_state=rng.integers(1e9)).mean() for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    log(f"  [정면 비교] 추천 쪽 {len(a):,}구 {a.mean():+.2f} / 평소 쪽 {len(b_):,}구 {b_.mean():+.2f} → 차이 {diff:+.2f} 95% [{lo:+.2f}, {hi:+.2f}]")
    rows.append({"variant": tag, "section": "정면 비교", "bucket": "추천 쪽 - 평소 쪽", "n": len(a) + len(b_),
                 "mean": diff, "lo": float(lo), "hi": float(hi)})

    rank = rec.copy()
    rank["rank"] = rank.groupby("sid")["best_rv"].rank(method="first")
    cur = cur.merge(rank[["sid", "rec_type", "rank"]].rename(columns={"rec_type": "pitch_type"}), on=["sid", "pitch_type"])
    log("  [구종 선택]")
    for k, part in cur.groupby(np.where(cur["rank"] == 1, "1순위", np.where(cur["rank"] == 2, "2순위", "3순위 이하"))):
        lo, hi = BT.ci(part["y"])
        log(f"    {k:<10}{len(part):>6,}구   {part['y'].mean():+6.2f}   95% [{lo:+.2f}, {hi:+.2f}]")
        rows.append({"variant": tag, "section": "구종 선택", "bucket": str(k), "n": len(part),
                     "mean": float(part["y"].mean()), "lo": float(lo), "hi": float(hi)})
    return rows


def run_backtest_2026(data_root, d24, d25, d26_raw, d26_adj, log):
    log("\n" + "=" * 72)
    log("[1] 2026 볼배합 코스 추천 블라인드 백테스트 (matchup_model.pkl = 2024 학습)")
    log("=" * 72)
    M = pickle.load(open(os.path.join(data_root, "matchup_model.pkl"), "rb"))
    p_cache = os.path.join(data_root, "backtest_pitches_2026.pkl")
    if os.path.exists(p_cache):
        df_raw = pd.read_pickle(p_cache)
    else:
        ars = M["arsenal"]
        known = set(zip(ars["pitcher"], ars["pitch_type"]))
        sub = d26_raw[[(p, t) in known for p, t in zip(d26_raw["pitcher"], d26_raw["pitch_type"])]]
        df_raw = sub.sample(min(BT.N_PITCH, len(sub)), random_state=7).reset_index(drop=True)
        df_raw["sid"] = np.arange(len(df_raw))
        df_raw.to_pickle(p_cache)

    key_cols = ["game_pk", "at_bat_number", "pitch_number"]
    df_adj = df_raw.drop(columns=["sz_top", "sz_bot", "z_norm", "prev_z", "d_z"]).merge(
        d26_adj[key_cols + ["sz_top", "sz_bot", "z_norm", "prev_z", "d_z"]], on=key_cols, how="left")

    rows = []
    rows.extend(_eval_backtest_variant(M, df_raw, os.path.join(data_root, "backtest_reco_2026.csv"), d24, d25, "2026 원본(ABS 미보정)", log))
    rows.extend(_eval_backtest_variant(M, df_adj, os.path.join(data_root, "backtest_reco_2026_adj.csv"), d24, d25, "2026 존 단위 보정", log))
    pd.DataFrame(rows).to_csv(os.path.join(REPO, "val_2026_backtest.csv"), index=False, encoding="utf-8-sig")


def run_hier_2026(data_root, d24, d25, d26_raw, d26_adj, log):
    log("\n" + "=" * 72)
    log("[2] 2026 계층 베이즈 정확도 및 90% 구간 정직성 검증 (2024+2025 학습, 2024 δ² 고정)")
    log("=" * 72)
    hm_lite = pickle.load(open(os.path.join(data_root, "hier_model.pkl"), "rb"))
    drifts = {t: float(hm_lite[t]["drift"]) for t in H.TARGETS}

    full_cache = os.path.join(data_root, "hier_2425_full.pkl")
    if os.path.exists(full_cache):
        M = pickle.load(open(full_cache, "rb"))
    else:
        M = H.fit_all(pd.concat([d24, d25], ignore_index=True), log=print)
        pickle.dump(M, open(full_cache, "wb"))

    acc_rows, cov_rows = [], []
    for variant, d26 in (("2026 원본(ABS 미보정)", d26_raw), ("2026 존 단위 보정", d26_adj)):
        log(f"\n--- [{variant}] ---")
        for target in H.TARGETS:
            s = H.subset(d26, target).copy()
            o = H.logit(M[target]["offset"].predict_proba(s[H.OFF_F])[:, 1])
            res = M[target]["re"]
            dr_saved = drifts[target]
            p_off = H.sig(o)
            p_hb = H.sig(H.predict_eta(res, o, s))
            a_off, l_off = H.metrics(s[target], p_off)
            a_hb, l_hb = H.metrics(s[target], p_hb)
            bias_pp = float((p_hb.mean() - s[target].mean()) * 100)
            log(f"  [{target}] n={len(s):,} | 실제 {s[target].mean()*100:.2f}% vs 예측 {p_hb.mean()*100:.2f}% (편향 {bias_pp:+.2f}%p) "
                f"| 공 정보만 {a_off:.4f}/{l_off:.4f} → 계층 베이즈 {a_hb:.4f}/{l_hb:.4f}")
            acc_rows.append({"variant": variant, "target": target, "n": len(s), "actual": float(s[target].mean()),
                             "pred_hb": float(p_hb.mean()), "bias_pp": bias_pp, "auc_off": a_off, "ll_off": l_off,
                             "auc_hb": a_hb, "ll_hb": l_hb})
            for drift_lab, dr in (("미보정", 0.0), ("구간 보정 (2024 δ²)", dr_saved)):
                cv = H.coverage(res, o, s, target, drift=dr)
                for lab, g in (("전체", cv), ("기존 타자(2024~25)", cv[cv["known"]]), ("신인(2026)", cv[~cv["known"]])):
                    if len(g) == 0:
                        continue
                    log(f"    90% 포함률 [{drift_lab}] {lab:14s} ({len(g):>4}개): 계층 베이즈 {g['in'].mean():.0%} "
                        f"| 점 추정 {g['in_naive'].mean():.0%} | 폭 {(g['hi'] - g['lo']).median() * 100:.1f}%p")
                    cov_rows.append({
                        "variant": variant, "target": target, "drift": drift_lab, "group": lab, "n": len(g),
                        "cover_hb": float(g["in"].mean()), "cover_naive": float(g["in_naive"].mean()),
                        "width": float((g["hi"] - g["lo"]).median()),
                    })

    pd.DataFrame(acc_rows).to_csv(os.path.join(REPO, "val_2026_hier.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(cov_rows).to_csv(os.path.join(REPO, "val_2026_hier_coverage.csv"), index=False, encoding="utf-8-sig")


def run_batter_2026(data_root, d25, d26, log):
    log("\n" + "=" * 72)
    log("[3] 2025→2026 타자 스윙 자연실험 & 유형별 어택 앵글 규칙 검증 (batter_swing.pkl = 2024+2025 학습)")
    log("=" * 72)
    BS_obj = BS.unpack(pickle.load(open(os.path.join(data_root, "batter_swing.pkl"), "rb")))
    Fm = BS_obj["model"]

    s25 = make_swing_df(d25, 2025)
    s26 = make_swing_df(d26, 2026)
    a, b = BS.batter_summary(s25), BS.batter_summary(s26)
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j["n_a"] >= BS.MIN_SW) & (j["n_b"] >= BS.MIN_SW)].copy()
    for c in BS.SW + ["whiff", "xwcon", "xw_sw", "bip_rate"]:
        j["d_" + c] = j[c + "_b"] - j[c + "_a"]
        j["d_" + c] -= j["d_" + c].median()
    log(f"풀시즌 배트 트래킹 스윙: 2025 {len(s25):,} / 2026 {len(s26):,} | 두 시즌 모두 {BS.MIN_SW}스윙+ 타자: {len(j)}명")

    smp = s25[s25["batter"].isin(j.index)].groupby("batter", group_keys=False).sample(frac=1, random_state=0)
    smp = smp.groupby("batter").head(250)
    shift = j[["d_" + c for c in BS.SW]].rename(columns=lambda c: c[2:])
    base_F = BS.predict(Fm, smp)
    x = smp.copy()
    for c in BS.SW:
        add = x["batter"].map(shift[c])
        x[c] = x[c] + add
        x["m_" + c] = x["m_" + c] + add
    new_F = BS.predict(Fm, x)
    dlt = (new_F - base_F).groupby(smp["batter"]).mean()
    dlt = dlt - dlt.median()

    sum_rows = []
    for tgt, lab, col in (("whiff", "헛스윙%(스윙당)", "miss"), ("xwcon", "인플레이 xwOBA", "xwcon"),
                          ("xw_sw", "스윙당 xwOBA", "xw_sw"), ("bip_rate", "맞혔을 때 인플레이%", "bip")):
        act = j["d_" + tgt].to_numpy()
        p = dlt[col].reindex(j.index).to_numpy()
        r, ci = BS.corr_ci(p, act)
        slope = float(np.polyfit(p, act, 1)[0])
        log(f"  [F 스타일+조합] {lab:14s}: 상관 {r:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  기울기 {slope:+.2f}")
        sum_rows.append({"target": tgt, "label": lab, "method": "F 스타일+조합 (24+25→25→26)", "n": len(j),
                         "r": float(r), "lo": float(ci[0]), "hi": float(ci[1]), "slope": slope})

    j["grp"] = pd.qcut(j["bat_speed_a"], 3, labels=["컨택형(느린 배트)", "중간", "파워형(빠른 배트)"])
    sm2 = smp.copy()
    sm2["m_attack_angle"] = sm2["m_attack_angle"] + 1
    eff_F = (BS.predict(Fm, sm2) - base_F).groupby(smp["batter"]).mean()

    log("\n[타자 유형별] 어택 앵글 1° 올리면 — 2025→2026 실제 vs F 모델")
    grows = []
    rng = np.random.default_rng(0)
    for g, d in j.groupby("grp", observed=True):
        line = f"  {str(g):14s} (n={len(d):>3})"
        for tgt, col, sc in (("d_whiff", "miss", 100), ("d_xwcon", "xwcon", 1000), ("d_xw_sw", "xw_sw", 1000)):
            xx, yy = d["d_attack_angle"].to_numpy(), d[tgt].to_numpy()
            b_val = float(np.polyfit(xx, yy, 1)[0] * sc)
            bs = [np.polyfit(xx[i], yy[i], 1)[0] * sc for i in (rng.integers(0, len(xx), len(xx)) for _ in range(1000))]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            pF = float(eff_F[col].reindex(d.index).mean() * sc)
            line += f" | {col} 실제 {b_val:+.2f}[{lo:+.1f},{hi:+.1f}] F {pF:+.2f}"
            grows.append({"group": str(g), "target": col, "actual": b_val, "lo": float(lo), "hi": float(hi), "F": pF, "n": len(d)})
        log(line)

    k_len = float(np.polyfit(j["d_bat_speed"], j["d_swing_length"], 1)[0])
    k_aa = float(np.polyfit(j["d_contact_y"], j["d_attack_angle"], 1)[0])
    k_dir = float(np.polyfit(j["d_contact_y"], j["d_attack_direction"], 1)[0])
    log(f"\n[스윙 물리 연동 2025→2026] 배트 스피드 +1mph → 스윙 길이 {k_len:+.3f}ft | 컨택 +1in 앞 → 어택 앵글 {k_aa:+.2f}°, 방향 {k_dir:+.2f}°")

    pd.DataFrame(sum_rows).to_csv(os.path.join(REPO, "val_2026_batter_summary.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(grows).to_csv(os.path.join(REPO, "val_2026_batter_groups.csv"), index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--only", choices=["backtest", "hier", "batter"], default=None)
    a = ap.parse_args()

    data_root = find_data_root(a.data_dir)
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.time()
    log("=== Baseball_AI 2026 시즌 완전 블라인드 검증 ===")
    d26_raw = load_season_df(os.path.join(data_root, D26_NAME))
    d25 = load_season_df(os.path.join(data_root, D25_NAME))
    d24 = load_season_df(os.path.join(data_root, D24_NAME))
    log(f"투구 수: 2026={len(d26_raw):,} | 2025={len(d25):,} | 2024={len(d24):,}")
    d26_adj = align_2026_zone(d24, d25, d26_raw, log)

    if a.only in (None, "backtest"):
        run_backtest_2026(data_root, d24, d25, d26_raw, d26_adj, log)
    if a.only in (None, "hier"):
        run_hier_2026(data_root, d24, d25, d26_raw, d26_adj, log)
    if a.only in (None, "batter"):
        run_batter_2026(data_root, d25, d26_raw, log)

    log(f"\n총 소요 시간: {time.time() - t0:.1f}초")
    if a.only is None:
        os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
        with open(os.path.join(REPO, "results", "val_2026_summary.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("저장 완료: results/val_2026_summary.txt 및 val_2026_*.csv")


if __name__ == "__main__":
    main()
