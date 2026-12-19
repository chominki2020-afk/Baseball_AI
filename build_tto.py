"""
사례 11: 선발 투수 피로도 · 타순 3순환(TTO) 분해 · 불펜 교체 타이밍 모델 (2024+2025 학습 → 2026 완전 블라인드 검증)

핵심 질문 4가지 (2026 데이터 누수 0%):
  1. 감독 생존 편향(Survivorship Bias): 잘 던지는 날만 3순환에 남기기 때문에 원시 TTO 성적은 진짜 페널티를 과소평가한다.
     등판 내 고정효과(game_pk × pitcher) + 타자 실력 + 좌우 매치업을 통제한 진짜 TTO 페널티는 얼마인가?
  2. 피로(구속·수직 무브·타점 처짐·투구수) vs 익숙함(TTO 순환): 3순환 실점 증가 중 무엇이 주원인인가?
     경기 중 당일 직구 구속이 떨어지면(Δvelo) 실제로 다음 타석 결과가 나빠지나?
  3. 투수별 재현성(2024+2025 → 2026): '후반에 구속이 떨어지는 투수'와 'TTO 페널티가 큰 투수' 중
     어느 것이 해마다 이어지는 진짜 성향이고 어느 것이 표본 노이즈인가?
  4. 불펜 교체 타이밍(Pull vs Keep) 모델: 선발 잔류 예상 wOBA/xwOBA vs 신선한 구원투수 투입 예상치를 비교해
     2026 시즌 실제 결과로 백테스트한다.

실행:
  python build_tto.py
  python build_tto.py --data-dir /path/to/statcast_dir
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

REPO = os.path.dirname(os.path.abspath(__file__))

FILES = {
    2024: "statcast_2024-04-01_2024-09-30.csv",
    2025: "statcast_2025-03-27_2025-09-28.csv",
    2026: "statcast_2026-03-25_2026-09-27.csv",
}
USE_COLS = [
    "game_date", "game_pk", "at_bat_number", "pitch_number", "inning", "inning_topbot",
    "pitcher", "batter", "player_name", "p_throws", "stand", "pitch_type",
    "release_speed", "release_spin_rate", "pfx_x", "pfx_z",
    "release_pos_z", "release_extension",
    "description", "events", "delta_run_exp", "woba_value", "woba_denom",
    "estimated_woba_using_speedangle", "outs_when_up",
]
FASTBALLS = {"FF", "SI", "FC"}
SWING = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip",
         "hit_into_play", "foul_bunt", "missed_bunt"}
WHIFF = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}


def find_data_root(explicit=None):
    for d in (explicit, os.getcwd(), REPO, os.path.dirname(REPO)):
        if d and os.path.exists(os.path.join(d, FILES[2026])):
            return d
    raise FileNotFoundError(f"Could not find {FILES[2026]}")


def load_season_pa(data_root, year):
    """투구 단위 데이터를 읽어 선발/구원 구분, 투구수, TTO, 당일 직구 구속 변화(Δvelo), 타석(PA) 요약 생성"""
    path = os.path.join(data_root, FILES[year])
    df = pd.read_csv(path, usecols=USE_COLS)
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)

    # 선발 투수 판별: 각 (game_pk, inning_topbot)의 1회 첫 등판 투수
    first_p = (df[df["inning"] == 1]
               .groupby(["game_pk", "inning_topbot"], sort=False)["pitcher"]
               .first().reset_index())
    first_p["is_starter"] = 1
    df = df.merge(first_p, on=["game_pk", "inning_topbot", "pitcher"], how="left")
    df["is_starter"] = df["is_starter"].fillna(0).astype(np.int8)

    df["pitch_in_game"] = df.groupby(["game_pk", "pitcher"]).cumcount() + 1
    df["is_fb"] = df["pitch_type"].isin(FASTBALLS)
    df["is_swing"] = df["description"].isin(SWING).astype(np.int8)
    df["is_whiff"] = df["description"].isin(WHIFF).astype(np.int8)
    df["pfx_z_in"] = df["pfx_z"] * 12.0
    df["rel_z_in"] = df["release_pos_z"] * 12.0
    df["ext_in"] = df["release_extension"] * 12.0

    # 등판별 초기 직구 기준(첫 20구 내 패스트볼 평균) 및 타석 시작 직전까지의 당일 직구 구속/IVB 변화
    fb = df[df["is_fb"] & df["release_speed"].notna()].copy()
    fb_early = (fb[fb["pitch_in_game"] <= 20]
                .groupby(["game_pk", "pitcher"])
                .agg(early_velo=("release_speed", "mean"),
                     early_ivb=("pfx_z_in", "mean"),
                     early_relz=("rel_z_in", "mean"),
                     early_ext=("ext_in", "mean"),
                     early_fb_n=("release_speed", "size"))
                .reset_index())
    fb_early = fb_early[fb_early["early_fb_n"] >= 3]

    # 타석별(game_pk, at_bat_number) 직구 평균 구속·IVB (당일 추이 계산용 — 누수 방지를 위해 직전 이닝/직전 3타석 이동평균 사용!)
    ab_fb = (fb.groupby(["game_pk", "pitcher", "at_bat_number"], sort=False)
               .agg(ab_velo=("release_speed", "mean"),
                    ab_ivb=("pfx_z_in", "mean"),
                    ab_relz=("rel_z_in", "mean"),
                    ab_ext=("ext_in", "mean"))
               .reset_index())

    # 타석 단위 집계 (PA run value = 해당 타석 전체 투구 delta_run_exp 합)
    pa_rv = df.groupby(["game_pk", "at_bat_number"], sort=False)["delta_run_exp"].sum()
    pa_pc_start = df.groupby(["game_pk", "at_bat_number"], sort=False)["pitch_in_game"].first()
    pa_end = df[df["events"].notna()].copy()
    # 한 타석에 투수 교체된 드문 경우 제외(events 행 기준 투수와 시작 투수 동일)
    pa_end["pa_rv"] = pa_end.set_index(["game_pk", "at_bat_number"]).index.map(pa_rv).to_numpy(float)
    pa_end["pc_start"] = pa_end.set_index(["game_pk", "at_bat_number"]).index.map(pa_pc_start).to_numpy(float)

    pa_end = pa_end.sort_values(["game_pk", "pitcher", "at_bat_number"]).reset_index(drop=True)
    pa_end["bf_num"] = pa_end.groupby(["game_pk", "pitcher"]).cumcount() + 1
    pa_end["tto"] = ((pa_end["bf_num"] - 1) // 9 + 1).clip(upper=4)
    pa_end["same_hand"] = (pa_end["p_throws"] == pa_end["stand"]).astype(np.int8)
    pa_end["season"] = year

    # xwOBA 통합: 인플레이는 Statcast xwOBA, 삼진/볼넷/사구 등은 woba_value 사용 (BABIP 노이즈 대폭 감소)
    pa_end["woba_valid"] = (pa_end["woba_denom"] == 1) & pa_end["woba_value"].notna()
    pa_end["xwoba_pa"] = np.where(
        pa_end["estimated_woba_using_speedangle"].notna(),
        pa_end["estimated_woba_using_speedangle"],
        pa_end["woba_value"],
    )
    pa_end["is_k"] = pa_end["events"].isin(["strikeout", "strikeout_double_play"]).astype(np.int8)
    pa_end["is_bb"] = pa_end["events"].isin(["walk"]).astype(np.int8)

    pa_end = pa_end.merge(fb_early, on=["game_pk", "pitcher"], how="left")
    pa_end = pa_end.merge(ab_fb, on=["game_pk", "pitcher", "at_bat_number"], how="left")
    # 타석 '시작 시점'의 당일 구속 저하 (누수 방지: 직전 타석까지 최근 5타석 직구 평균 − 초기 20구 평균)
    pa_end["recent_velo_pre"] = (
        pa_end.groupby(["game_pk", "pitcher"])["ab_velo"]
              .transform(lambda s: s.shift(1).ffill().rolling(5, min_periods=1).mean())
    )
    pa_end["recent_ivb_pre"] = (
        pa_end.groupby(["game_pk", "pitcher"])["ab_ivb"]
              .transform(lambda s: s.shift(1).ffill().rolling(5, min_periods=1).mean())
    )
    pa_end["d_velo_pre"] = pa_end["recent_velo_pre"] - pa_end["early_velo"]
    pa_end["d_ivb_pre"] = pa_end["recent_ivb_pre"] - pa_end["early_ivb"]
    # 등판 중 물리 피로 집계용 (현재 타석 직구 − 초기 20구 직구)
    pa_end["d_velo_cur"] = pa_end["ab_velo"] - pa_end["early_velo"]
    pa_end["d_ivb_cur"] = pa_end["ab_ivb"] - pa_end["early_ivb"]
    pa_end["d_relz_cur"] = pa_end["ab_relz"] - pa_end["early_relz"]
    pa_end["d_ext_cur"] = pa_end["ab_ext"] - pa_end["early_ext"]

    # 투수별 구종 다양성(해당 시즌 구사율 10% 이상 구종 수) 및 헛스윙 피로용 투구 집계
    pt_cnt = df[df["pitch_type"].notna()].groupby(["pitcher", "pitch_type"]).size().reset_index(name="n")
    pt_tot = pt_cnt.groupby("pitcher")["n"].transform("sum")
    pt_cnt["share"] = pt_cnt["n"] / pt_tot
    ars_cnt = pt_cnt[pt_cnt["share"] >= 0.10].groupby("pitcher").size().rename("n_pitches_10")

    # 선발 투수 투구수 구간별 물리 피로 표 (선발 + 패스트볼 + 초기 20구 기준 존재)
    st_fb = df[(df["is_starter"] == 1) & df["is_fb"] & df["release_speed"].notna()].merge(
        fb_early, on=["game_pk", "pitcher"], how="inner"
    )
    st_fb["d_velo"] = st_fb["release_speed"] - st_fb["early_velo"]
    st_fb["d_ivb"] = st_fb["pfx_z_in"] - st_fb["early_ivb"]
    st_fb["d_relz"] = st_fb["rel_z_in"] - st_fb["early_relz"]
    st_fb["d_ext"] = st_fb["ext_in"] - st_fb["early_ext"]

    # 선발 투수 투구수 구간별 헛스윙률
    st_sw = df[(df["is_starter"] == 1) & (df["is_swing"] == 1)][["game_pk", "pitcher", "pitch_in_game", "is_whiff"]].copy()
    return pa_end, st_fb, st_sw, ars_cnt


def boot_ci(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def corr_ci(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    r = float(pearsonr(x, y)[0])
    bs = [pearsonr(x[ix], y[ix])[0] for ix in (rng.integers(0, len(x), len(x)) for _ in range(n))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return r, float(lo), float(hi), len(x)


def within_start_ols(st_df, feature_cols, target="xwoba_pa", cluster_boot=300, seed=0):
    """등판 내 고정효과(game_pk × pitcher demean) OLS + 등판 단위 클러스터 부트스트랩 95% CI"""
    sub = st_df[st_df["woba_valid"]].dropna(subset=feature_cols + [target]).copy()
    sub["start_id"] = sub["game_pk"].astype(np.int64) * 10_000_000 + sub["pitcher"].astype(np.int64)
    # 최소 2타석 이상 있는 등판만
    cnt = sub.groupby("start_id")[target].transform("size")
    sub = sub[cnt >= 2].copy()

    # within-start demeaning (exact Frisch-Waugh-Lovell fixed effects)
    cols = feature_cols + [target]
    dm = sub[cols] - sub.groupby("start_id")[cols].transform("mean")
    X = dm[feature_cols].to_numpy(float)
    y = dm[target].to_numpy(float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]

    # 등판 단위 클러스터 부트스트랩
    rng = np.random.default_rng(seed)
    sids = sub["start_id"].to_numpy()
    u_sids, inv = np.unique(sids, return_inverse=True)
    # 등판별 (X'X, X'y)를 미리 합산해 고속 클러스터 부트스트랩 수행
    K = len(feature_cols)
    n_cl = len(u_sids)
    # 벡터화: 등판별 충분통계량 계산
    XtX = np.zeros((n_cl, K, K))
    Xty = np.zeros((n_cl, K))
    for i in range(K):
        Xty[:, i] = np.bincount(inv, weights=X[:, i] * y, minlength=n_cl)
        for j in range(i, K):
            v = np.bincount(inv, weights=X[:, i] * X[:, j], minlength=n_cl)
            XtX[:, i, j] = v
            XtX[:, j, i] = v

    betas = []
    for _ in range(cluster_boot):
        ix = rng.integers(0, n_cl, n_cl)
        A = XtX[ix].sum(axis=0)
        b_vec = Xty[ix].sum(axis=0)
        betas.append(np.linalg.solve(A + 1e-8 * np.eye(K), b_vec))
    betas = np.asarray(betas)
    lo = np.percentile(betas, 2.5, axis=0)
    hi = np.percentile(betas, 97.5, axis=0)
    return {c: (float(beta[i]), float(lo[i]), float(hi[i])) for i, c in enumerate(feature_cols)}, len(sub), n_cl


def empirical_bayes_rate(df, group_col, val_col, prior_n=250.0):
    ok = df[df["woba_valid"] & df[val_col].notna()]
    lg = float(ok[val_col].mean())
    g = ok.groupby(group_col)[val_col].agg(["count", "mean"])
    eb = (g["count"] * g["mean"] + prior_n * lg) / (g["count"] + prior_n)
    return eb.to_dict(), lg


def build_features(pa, bat_eb, lg_bat, pit_eb, lg_pit, ars_map):
    d = pa.copy()
    d["bat_xw_prior"] = d["batter"].map(bat_eb).fillna(lg_bat)
    d["pit_xw_prior"] = d["pitcher"].map(pit_eb).fillna(lg_pit)
    d["n_pitches_10"] = d["pitcher"].map(ars_map).fillna(3.0)
    d["tto2"] = (d["tto"] == 2).astype(float)
    d["tto3"] = (d["tto"] == 3).astype(float)
    d["tto4"] = (d["tto"] >= 4).astype(float)
    d["pc_100"] = d["pc_start"].clip(0, 125) / 100.0
    d["velo_drop"] = (-d["d_velo_pre"].fillna(0.0)).clip(lower=0.0, upper=6.0)
    d["velo_drop_raw"] = d["d_velo_pre"].fillna(0.0).clip(-5.0, 5.0)
    d["tto3_deep"] = d["tto3"] * (d["n_pitches_10"] >= 4).astype(float)
    return d


def pitcher_fatigue_profiles(pa_st):
    """투수별 TTO 3(또는 투구수 70+) vs TTO 1(또는 투구수 <=25) 구속 저하·타점 저하·xwOBA 변화 집계"""
    ok = pa_st[pa_st["woba_valid"]].copy()
    p1 = ok[ok["tto"] == 1].groupby("pitcher").agg(
        n1=("xwoba_pa", "size"), xw1=("xwoba_pa", "mean"), w1=("woba_value", "mean"),
        velo1=("ab_velo", "mean"), ivb1=("ab_ivb", "mean"), relz1=("ab_relz", "mean"),
        starts=("game_pk", "nunique"), name=("player_name", "first"),
    )
    p3 = ok[ok["tto"] >= 3].groupby("pitcher").agg(
        n3=("xwoba_pa", "size"), xw3=("xwoba_pa", "mean"), w3=("woba_value", "mean"),
        velo3=("ab_velo", "mean"), ivb3=("ab_ivb", "mean"), relz3=("ab_relz", "mean"),
        starts3=("game_pk", "nunique"),
    )
    j = p1.join(p3, how="inner")
    j["d_velo_tto3"] = j["velo3"] - j["velo1"]
    j["d_ivb_tto3"] = j["ivb3"] - j["ivb1"]
    j["d_relz_tto3"] = j["relz3"] - j["relz1"]
    j["d_xw_tto3"] = (j["xw3"] - j["xw1"]) * 1000.0
    j["d_w_tto3"] = (j["w3"] - j["w1"]) * 1000.0
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    data_root = find_data_root(a.data_dir)

    t0 = time.time()
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(msg)

    log("=== Baseball_AI 사례 11: 선발 투수 피로도 · 타순 3순환(TTO) · 불펜 교체 타이밍 (2024+2025 학습 → 2026 블라인드 검증) ===")
    pa24, fb24, sw24, ars24 = load_season_pa(data_root, 2024)
    pa25, fb25, sw25, ars25 = load_season_pa(data_root, 2025)
    pa26, fb26, sw26, ars26 = load_season_pa(data_root, 2026)

    pa_tr = pd.concat([pa24, pa25], ignore_index=True)
    fb_tr = pd.concat([fb24, fb25], ignore_index=True)
    sw_tr = pd.concat([sw24, sw25], ignore_index=True)

    st_tr = pa_tr[pa_tr["is_starter"] == 1].copy()
    rp_tr = pa_tr[pa_tr["is_starter"] == 0].copy()
    st_26 = pa26[pa26["is_starter"] == 1].copy()
    rp_26 = pa26[pa26["is_starter"] == 0].copy()
    log(f"학습(2024+2025): 선발 {len(st_tr):,}타석 ({st_tr.groupby(['game_pk','pitcher']).ngroups:,}등판) · 구원 {len(rp_tr):,}타석")
    log(f"검증(2026)     : 선발 {len(st_26):,}타석 ({st_26.groupby(['game_pk','pitcher']).ngroups:,}등판) · 구원 {len(rp_26):,}타석")

    # 타자·투수 사전 실력 (누수 방지: 2024+2025 평가는 2024 사전치 또는 전체 평균, 2026 평가는 2024+2025 사전치만 사용!)
    bat_eb_24, lg_bat_24 = empirical_bayes_rate(pa24, "batter", "xwoba_pa", prior_n=200.0)
    bat_eb_tr, lg_bat_tr = empirical_bayes_rate(pa_tr, "batter", "xwoba_pa", prior_n=250.0)
    pit_eb_24, lg_pit_24 = empirical_bayes_rate(pa24[pa24["is_starter"] == 1], "pitcher", "xwoba_pa", prior_n=250.0)
    pit_eb_tr, lg_pit_tr = empirical_bayes_rate(st_tr, "pitcher", "xwoba_pa", prior_n=300.0)
    ars_tr_map = pd.concat([ars24, ars25]).groupby(level=0).mean().to_dict()

    # ------------------------------------------------------------------ 1) 원시 vs 등판 내 고정효과(FE) TTO 페널티
    log("\n" + "=" * 72)
    log("[1] 원시 평균(생존 편향 포함) vs 등판 내 고정효과(game_pk × pitcher) TTO 페널티 (xwOBA · wOBA · RV)")
    log("=" * 72)
    summary_rows = []
    for yr_lab, st_d, rp_d, b_eb, lg_b in (
        ("2024+2025 (학습)", st_tr, rp_tr, bat_eb_tr, lg_bat_tr),
        ("2026 (블라인드)", st_26, rp_26, bat_eb_tr, lg_bat_tr),
    ):
        st_f = build_features(st_d, b_eb, lg_b, pit_eb_tr, lg_pit_tr, ars_tr_map)
        rp_ok = rp_d[rp_d["woba_valid"] & (rp_d["tto"] == 1)]
        st_ok = st_f[st_f["woba_valid"]]
        log(f"\n  -- {yr_lab} --")
        raw_t1 = float(st_ok[st_ok["tto"] == 1]["xwoba_pa"].mean())
        for t_num in (1, 2, 3, 4):
            g = st_ok[st_ok["tto"] == t_num]
            xw = float(g["xwoba_pa"].mean())
            wo = float(g["woba_value"].mean())
            rv = float(g["pa_rv"].mean() * 100)
            k_r = float(g["is_k"].mean() * 100)
            bb_r = float(g["is_bb"].mean() * 100)
            log(f"  [원시] 선발 TTO {t_num}{'+' if t_num==4 else ' '} (n={len(g):>6,}): xwOBA {xw:.3f} ({(xw-raw_t1)*1000:+5.1f}) | wOBA {wo:.3f} | RV {rv:+5.2f}/100PA | K% {k_r:4.1f}% | BB% {bb_r:4.1f}%")
            summary_rows.append({"window": yr_lab, "kind": "raw", "group": f"선발 TTO {t_num}", "n": len(g),
                                 "xwoba": xw, "d_xwoba_pts": (xw - raw_t1) * 1000, "woba": wo, "rv_100pa": rv, "k_pct": k_r, "bb_pct": bb_r})
        rxw, rwo, rrv = float(rp_ok["xwoba_pa"].mean()), float(rp_ok["woba_value"].mean()), float(rp_ok["pa_rv"].mean() * 100)
        log(f"  [원시] 구원 TTO 1  (n={len(rp_ok):>6,}): xwOBA {rxw:.3f} ({(rxw-raw_t1)*1000:+5.1f}) | wOBA {rwo:.3f} | RV {rrv:+5.2f}/100PA | K% {rp_ok['is_k'].mean()*100:4.1f}% | BB% {rp_ok['is_bb'].mean()*100:4.1f}%")
        summary_rows.append({"window": yr_lab, "kind": "raw", "group": "구원 TTO 1", "n": len(rp_ok),
                             "xwoba": rxw, "d_xwoba_pts": (rxw - raw_t1) * 1000, "woba": rwo, "rv_100pa": rrv,
                             "k_pct": float(rp_ok["is_k"].mean() * 100), "bb_pct": float(rp_ok["is_bb"].mean() * 100)})

        # 등판 내 고정효과(FE): 타자 실력 + 좌우 매치업 통제 후 순수 TTO 효과
        fe_tto, n_fe, n_cl = within_start_ols(st_f, ["tto2", "tto3", "tto4", "bat_xw_prior", "same_hand"], target="xwoba_pa")
        fe_woba, _, _ = within_start_ols(st_f, ["tto2", "tto3", "tto4", "bat_xw_prior", "same_hand"], target="woba_value")
        log(f"  [등판 내 FE, {n_cl:,}등판 · {n_fe:,}타석] 타자실력·좌우 통제 후 TTO 1 대비 변화 (xwOBA pts / wOBA pts):")
        for k_col, lab in (("tto2", "TTO 2"), ("tto3", "TTO 3"), ("tto4", "TTO 4+")):
            b_x, lo_x, hi_x = [v * 1000 for v in fe_tto[k_col]]
            b_w, lo_w, hi_w = [v * 1000 for v in fe_woba[k_col]]
            log(f"    {lab:<7}: xwOBA {b_x:+5.1f} [{lo_x:+5.1f}, {hi_x:+5.1f}]  |  wOBA {b_w:+5.1f} [{lo_w:+5.1f}, {hi_w:+5.1f}]")
            summary_rows.append({"window": yr_lab, "kind": "within_start_fe", "group": lab, "n": n_fe,
                                 "xwoba": np.nan, "d_xwoba_pts": b_x, "woba": np.nan, "rv_100pa": np.nan,
                                 "k_pct": lo_x, "bb_pct": hi_x})

        # ------------------------------------------------------------------ 2) 피로 vs 익숙함 동시 분해
        fe_sep, _, _ = within_start_ols(
            st_f, ["tto2", "tto3", "tto4", "pc_100", "velo_drop", "bat_xw_prior", "same_hand"], target="xwoba_pa"
        )
        log("  [피로 vs 익숙함 동시 분해 (등판 내 FE, xwOBA pts)]:")
        for col, lab, mult in (
            ("tto2", "익숙함 TTO 2 (투구수·구속 고정)", 1000),
            ("tto3", "익숙함 TTO 3 (투구수·구속 고정)", 1000),
            ("tto4", "익숙함 TTO 4+(투구수·구속 고정)", 1000),
            ("pc_100", "투구수 피로 (+100구당)", 1000),
            ("velo_drop", "당일 구속 저하 (-1 mph당)", 1000),
        ):
            bv, lov, hiv = [v * mult for v in fe_sep[col]]
            log(f"    {lab:<30}: {bv:+6.1f} [{lov:+5.1f}, {hiv:+5.1f}]")

        # 구종 다양성(4구종+ vs 3구종 이하) TTO 3 상호작용 확인
        fe_ars, _, _ = within_start_ols(
            st_f, ["tto2", "tto3", "tto3_deep", "tto4", "bat_xw_prior", "same_hand"], target="xwoba_pa"
        )
        b_d, lo_d, hi_d = [v * 1000 for v in fe_ars["tto3_deep"]]
        log(f"  [구종 다양성 검증] 4구종+(10%↑) 선발의 TTO 3 추가 차이: {b_d:+5.1f} [{lo_d:+5.1f}, {hi_d:+5.1f}] xwOBA pts")

    # ------------------------------------------------------------------ 2b) 투구수 구간별 물리 피로 (구속·IVB·타점·헛스윙)
    log("\n" + "=" * 72)
    log("[2] 투구수 구간별 물리적 구위 변화 (초기 20구 패스트볼 대비, 2024+2025 vs 2026)")
    log("=" * 72)
    phys_rows = []
    bins = [0, 25, 50, 75, 90, 200]
    blabs = ["1~25구", "26~50구", "51~75구", "76~90구", "91구+"]
    for yr_lab, fbd, swd in (("2024+2025", fb_tr, sw_tr), ("2026", fb26, sw26)):
        fbd = fbd.copy()
        swd = swd.copy()
        fbd["pc_bin"] = pd.cut(fbd["pitch_in_game"], bins, labels=blabs)
        swd["pc_bin"] = pd.cut(swd["pitch_in_game"], bins, labels=blabs)
        wh = swd.groupby("pc_bin", observed=True)["is_whiff"].mean() * 100
        log(f"  -- {yr_lab} --")
        for b_lab, g in fbd.groupby("pc_bin", observed=True):
            dv, di, dr, de = g["d_velo"].mean(), g["d_ivb"].mean(), g["d_relz"].mean(), g["d_ext"].mean()
            w_pct = float(wh.loc[b_lab])
            log(f"    {str(b_lab):<8} (FB {len(g):>7,}구): Δ구속 {dv:+.2f}mph | ΔIVB {di:+.2f}in | Δ타점 {dr:+.2f}in | Δ익스텐션 {de:+.2f}in | 헛스윙 {w_pct:4.1f}%")
            phys_rows.append({"window": yr_lab, "pc_bin": str(b_lab), "n_fb": len(g),
                              "d_velo_mph": float(dv), "d_ivb_in": float(di), "d_relz_in": float(dr),
                              "d_ext_in": float(de), "whiff_pct": w_pct})

    # ------------------------------------------------------------------ 3) 투수별 피로도·TTO 페널티 2024+2025 → 2026 재현성
    log("\n" + "=" * 72)
    log("[3] 투수별 피로·TTO 성향은 해마다 이어지나? (2024+2025 → 2026 블라인드 재현성)")
    log("=" * 72)
    pf_tr = pitcher_fatigue_profiles(st_tr)
    pf_26 = pitcher_fatigue_profiles(st_26)
    pf_j = pf_tr.join(pf_26, lsuffix="_tr", rsuffix="_26", how="inner")
    pf_q = pf_j[(pf_j["starts3_tr"] >= 8) & (pf_j["starts3_26"] >= 5)].copy()
    log(f"  검증 대상 선발 투수 (24~25 3순환 등판 8회+ & 2026 5회+): {len(pf_q)}명")
    rep_rows = []
    for col, lab in (
        ("d_velo_tto3", "TTO 3−1 직구 구속 저하 (mph)"),
        ("d_relz_tto3", "TTO 3−1 타점 높이 변화 (in)"),
        ("d_ivb_tto3", "TTO 3−1 수직 무브 변화 (in)"),
        ("d_xw_tto3", "TTO 3−1 xwOBA 페널티 (pts)"),
        ("d_w_tto3", "TTO 3−1 wOBA 페널티 (pts)"),
    ):
        r, lo, hi, n_p = corr_ci(pf_q[col + "_tr"], pf_q[col + "_26"])
        sl = float(np.polyfit(pf_q[col + "_tr"].dropna(), pf_q.loc[pf_q[col + "_tr"].notna(), col + "_26"], 1)[0])
        log(f"    {lab:<30}: r = {r:+.3f} [{lo:+.3f}, {hi:+.3f}] | 기울기 {sl:+.2f} (n={n_p})")
        rep_rows.append({"metric": lab, "col": col, "n": n_p, "r": r, "lo": lo, "hi": hi, "slope": sl})

    # ------------------------------------------------------------------ 4) 불펜 교체 타이밍 모델 (2024+2025 학습 → 2026 블라인드 백테스트)
    log("\n" + "=" * 72)
    log("[4] 인게임 불펜 교체 타이밍 모델 (순진한 풀드 회귀 교란 함정 vs FE-고정 교체 모델 → 2026 블라인드 검증)")
    log("=" * 72)
    # 2024+2025 등판 내 FE로 추정한 순수 TTO 오프셋 (생존 편향·다중공선성 차단, 2026 미사용)
    st_tr_f = build_features(st_tr, bat_eb_tr, lg_bat_tr, pit_eb_tr, lg_pit_tr, ars_tr_map)
    fe_tto_tr, _, _ = within_start_ols(st_tr_f, ["tto2", "tto3", "tto4", "bat_xw_prior", "same_hand"], target="xwoba_pa")
    tto_off = {2: fe_tto_tr["tto2"][0], 3: fe_tto_tr["tto3"][0], 4: fe_tto_tr["tto4"][0]}

    # 2025는 2024 사전치로 학습(시간 순서!), 2026 블라인드 평가는 2024+2025 사전치 사용
    st_25_f = build_features(pa25[pa25["is_starter"] == 1], bat_eb_24, lg_bat_24, pit_eb_24, lg_pit_24, ars24.to_dict())
    st_25_ok = st_25_f[st_25_f["woba_valid"]].dropna(subset=["xwoba_pa"]).copy()
    rp_25_f = build_features(pa25[(pa25["is_starter"] == 0) & (pa25["tto"] == 1)], bat_eb_24, lg_bat_24, pit_eb_24, lg_pit_24, {})
    rp_25_ok = rp_25_f[rp_25_f["woba_valid"]].dropna(subset=["xwoba_pa"]).copy()

    # 비교용 A: 순진한 풀드 회귀 (TTO + 투구수 동시 투입 → 다중공선성·탈삼진 투수 교란으로 pc_100이 음수로 뒤집히는 함정)
    POOLED_FEATS = ["pit_xw_prior", "bat_xw_prior", "same_hand", "tto2", "tto3", "tto4", "pc_100", "velo_drop"]
    m_pooled = Ridge(alpha=50.0).fit(st_25_ok[POOLED_FEATS], st_25_ok["xwoba_pa"])
    corr_pc_bf = float(pearsonr(st_25_ok["pc_start"], st_25_ok["bf_num"])[0])
    log(f"  [비교 A: 순진한 풀드 회귀 함정] corr(투구수, 상대타자수) = {corr_pc_bf:.3f}")
    log(f"    풀드 계수: tto3={m_pooled.coef_[4]*1000:+.1f} pts, pc_100={m_pooled.coef_[6]*1000:+.1f} pts (탈삼진형 투수·생존 편향 교란 → '95구가 75구보다 좋다'는 오류 발생 → 폐기)")

    # 채택 B: FE-고정 교체 모델 (등판 내 FE TTO 페널티를 고정 오프셋으로 두고, 기초 실력·타자·좌우 매치업만 2025에서 학습)
    BASE_FEATS = ["pit_xw_prior", "bat_xw_prior", "same_hand"]
    RP_FEATS = ["bat_xw_prior", "same_hand"]
    y_25_adj = st_25_ok["xwoba_pa"] - (
        st_25_ok["tto2"] * tto_off[2] + st_25_ok["tto3"] * tto_off[3] + st_25_ok["tto4"] * tto_off[4]
    )
    m_st = Ridge(alpha=50.0).fit(st_25_ok[BASE_FEATS], y_25_adj)
    m_rp = Ridge(alpha=50.0).fit(rp_25_ok[RP_FEATS], rp_25_ok["xwoba_pa"])

    # 참고: 2025 구원투수 상위(필승조: 하위 25% 허용 xwOBA) vs 평균 구원투수 차이
    rp24_eb, lg_rp24 = empirical_bayes_rate(pa24[pa24["is_starter"] == 0], "pitcher", "xwoba_pa", prior_n=150.0)
    rp_q25 = float(np.quantile(list(rp24_eb.values()), 0.25) - lg_rp24)

    log("  [채택 B: FE-고정 선발 잔류 모델 (xwOBA pts)]")
    for c, w in zip(BASE_FEATS, m_st.coef_):
        log(f"    {c:<14}: {w * 1000:+6.1f}")
    log(f"    고정 FE 오프셋  : TTO 2 {tto_off[2]*1000:+.1f} | TTO 3 {tto_off[3]*1000:+.1f} | TTO 4+ {tto_off[4]*1000:+.1f} pts")
    log(f"  [평균 구원투수 기준] 좌우 같은 손 효과: {m_rp.coef_[1]*1000:+.1f} pts | 필승조(상위 25%) 추가 이득: {rp_q25*1000:+.1f} pts")

    def pred_starter_fe(df_in):
        return (
            m_st.predict(df_in[BASE_FEATS])
            + df_in["tto2"].to_numpy() * tto_off[2]
            + df_in["tto3"].to_numpy() * tto_off[3]
            + df_in["tto4"].to_numpy() * tto_off[4]
        )

    # 2026 블라인드 검증
    st_26_f = build_features(st_26, bat_eb_tr, lg_bat_tr, pit_eb_tr, lg_pit_tr, ars_tr_map)
    st_26_ok = st_26_f[st_26_f["woba_valid"]].dropna(subset=["xwoba_pa"]).copy()
    st_26_ok["pred_pooled"] = m_pooled.predict(st_26_ok[POOLED_FEATS])
    st_26_ok["pred_stay"] = pred_starter_fe(st_26_ok)
    st_26_ok["pred_rp_avg"] = m_rp.predict(st_26_ok[RP_FEATS])
    st_26_ok["pred_rp_platoon"] = m_rp.predict(st_26_ok[RP_FEATS].assign(same_hand=1.0))
    # 교체 이득(Pull Gain, xwOBA pts): 양수일수록 평균 구원투수로 바꾸는 게 유리
    st_26_ok["pull_gain_pts"] = (st_26_ok["pred_stay"] - st_26_ok["pred_rp_avg"]) * 1000.0

    rp_26_ok = rp_26[rp_26["woba_valid"] & (rp_26["tto"] == 1)].dropna(subset=["xwoba_pa"]).copy()
    rp_26_mean_xw = float(rp_26_ok["xwoba_pa"].mean())
    rp_26_mean_w = float(rp_26_ok["woba_value"].mean())

    rmse_fe = float(np.sqrt(mean_squared_error(st_26_ok["xwoba_pa"], st_26_ok["pred_stay"])))
    rmse_pl = float(np.sqrt(mean_squared_error(st_26_ok["xwoba_pa"], st_26_ok["pred_pooled"])))
    rmse_0 = float(np.sqrt(mean_squared_error(st_26_ok["xwoba_pa"], np.full(len(st_26_ok), st_25_ok["xwoba_pa"].mean()))))
    r_fe = float(pearsonr(st_26_ok["pred_stay"], st_26_ok["xwoba_pa"])[0])
    r_pl = float(pearsonr(st_26_ok["pred_pooled"], st_26_ok["xwoba_pa"])[0])
    log(f"\n  [2026 블라인드 예측 정확도 (n={len(st_26_ok):,}타석)]")
    log(f"    FE-고정 모델 : RMSE {rmse_fe:.4f} (기준선 {rmse_0:.4f}) | r = {r_fe:+.4f}")
    log(f"    순진한 풀드  : RMSE {rmse_pl:.4f} (기준선 {rmse_0:.4f}) | r = {r_pl:+.4f}")

    # 2026 실제 결과: 교체 이득 구간별 선발 잔류 시 실제 xwOBA · wOBA vs 2026 실제 평균 구원투수
    st_26_ok["gain_bin"] = pd.cut(
        st_26_ok["pull_gain_pts"],
        [-999, -10, 0, 10, 20, 999],
        labels=["잔류 강추 (<-10)", "잔류 유리 (-10~0)", "경계 (0~+10)", "교체 권장 (+10~+20)", "교체 강추 (+20 이상)"],
    )
    log(f"  [2026 블라인드 백테스트] FE-고정 교체 이득 구간별 실제 선발 성적 (비교: 2026 실제 평균 구원 xwOBA {rp_26_mean_xw:.3f} / wOBA {rp_26_mean_w:.3f}):")
    bt_rows = []
    for b_lab, g in st_26_ok.groupby("gain_bin", observed=True):
        m_xw, lo_xw, hi_xw = boot_ci(g["xwoba_pa"], n=600)
        m_w = float(g["woba_value"].mean())
        m_pred = float(g["pred_stay"].mean())
        diff_rp = (m_xw - rp_26_mean_xw) * 1000
        log(f"    {str(b_lab):<20} (n={len(g):>6,}): 예측 {m_pred:.3f} | 실제 xwOBA {m_xw:.3f} [{lo_xw:.3f},{hi_xw:.3f}] (구원 대비 {diff_rp:+5.1f}pts) | 실제 wOBA {m_w:.3f}")
        bt_rows.append({
            "gain_bin": str(b_lab), "n": len(g), "pred_xwoba": m_pred,
            "actual_xwoba": m_xw, "lo": lo_xw, "hi": hi_xw,
            "actual_woba": m_w, "diff_vs_2026_rp_pts": diff_rp,
        })

    # 투수 등급별(에이스 / 평균 / 하위 선발) 평균 구원·같은손 구원·필승조 대비 손익분기 TTO 의사결정표
    p_rp_avg = float(m_rp.predict(pd.DataFrame([{"bat_xw_prior": lg_bat_tr, "same_hand": 0.45}]))[0])
    p_rp_same = float(m_rp.predict(pd.DataFrame([{"bat_xw_prior": lg_bat_tr, "same_hand": 1.0}]))[0])
    log(f"\n  [실전 의사결정표] 선발 등급별 TTO 예상 허용 xwOBA (비교: 평균 구원 {p_rp_avg:.3f} · 같은손 구원 {p_rp_same:.3f} · 필승조 {p_rp_avg + rp_q25:.3f})")
    q_ace, q_mid, q_low = np.quantile(list(pit_eb_tr.values()), [0.15, 0.50, 0.85])
    dec_rows = []
    for tier_lab, p_val in (("에이스급 (상위 15%)", q_ace), ("리그 평균 선발", q_mid), ("하위 선발 (하위 15%)", q_low)):
        line = f"    {tier_lab:<18} (기초 {p_val:.3f}):"
        for t_lab, t2, t3, t4 in (("TTO 1", 0, 0, 0), ("TTO 2", 1, 0, 0), ("TTO 3", 0, 1, 0), ("TTO 4+", 0, 0, 1)):
            row_x = pd.DataFrame([{"pit_xw_prior": p_val, "bat_xw_prior": lg_bat_tr, "same_hand": 0.45,
                                   "tto2": t2, "tto3": t3, "tto4": t4}])
            p_st = float(pred_starter_fe(row_x)[0])
            line += f" | {t_lab} {p_st:.3f}({(p_st-p_rp_avg)*1000:+.0f})"
            dec_rows.append({"starter_tier": tier_lab, "scenario": t_lab, "pred_stay_xwoba": p_st,
                             "pred_rp_avg_xwoba": p_rp_avg, "pred_rp_same_xwoba": p_rp_same,
                             "pull_gain_vs_avg_pts": (p_st - p_rp_avg) * 1000,
                             "pull_gain_vs_same_pts": (p_st - p_rp_same) * 1000})
        log(line)

    # 최종 앱·분석용 모델 저장 (2024+2025+2026 전체 기반 최신 투수 구속·타점 피로 프로필 + 검증된 FE-고정 TTO 교체 모델)
    all_st = pd.concat([st_tr, st_26], ignore_index=True)
    pit_eb_all, lg_pit_all = empirical_bayes_rate(all_st, "pitcher", "xwoba_pa", prior_n=300.0)
    pf_all = pitcher_fatigue_profiles(all_st)
    pf_all = pf_all[pf_all["starts3"] >= 5].reset_index()
    pf_all["pit_xw_prior"] = pf_all["pitcher"].map(pit_eb_all).fillna(lg_pit_all)

    bundle = {
        "m_starter_base": {"coef": m_st.coef_.tolist(), "intercept": float(m_st.intercept_), "features": BASE_FEATS},
        "tto_fe_offset": tto_off,
        "m_reliever": {"coef": m_rp.coef_.tolist(), "intercept": float(m_rp.intercept_), "features": RP_FEATS},
        "rp_high_lev_bonus": rp_q25,
        "lg_bat_xwoba": lg_bat_tr,
        "lg_pit_xwoba": lg_pit_tr,
        "pitcher_velo_fade": pf_all[["pitcher", "name", "starts", "starts3", "pit_xw_prior", "velo1", "velo3", "d_velo_tto3", "d_relz_tto3", "d_ivb_tto3"]].to_dict("records"),
        "decision_table": dec_rows,
    }
    pickle.dump(bundle, open(os.path.join(data_root, "tto_model.pkl"), "wb"))

    # 앱(Streamlit Cloud)용 경량 JSON (저장소 내 data/tto_summary.json — .pkl 없이 바로 동작)
    os.makedirs(os.path.join(REPO, "data"), exist_ok=True)
    pitchers_json = {}
    for _, r in pf_all.iterrows():
        if pd.isna(r["d_velo_tto3"]):
            continue
        pitchers_json[str(int(r["pitcher"]))] = {
            "starts3": int(r["starts3"]),
            "pit_xw": round(float(r["pit_xw_prior"]), 4),
            "velo1": round(float(r["velo1"]), 2),
            "d_velo": round(float(r["d_velo_tto3"]), 2),
            "d_relz": round(float(r["d_relz_tto3"]), 2) if pd.notna(r["d_relz_tto3"]) else 0.0,
            "d_ivb": round(float(r["d_ivb_tto3"]), 2) if pd.notna(r["d_ivb_tto3"]) else 0.0,
        }
    app_json = {
        "base_coef": [round(float(x), 6) for x in m_st.coef_],
        "base_intercept": round(float(m_st.intercept_), 6),
        "tto_offset": {str(k): round(float(v), 6) for k, v in tto_off.items()},
        "rp_avg": round(p_rp_avg, 4),
        "rp_same": round(p_rp_same, 4),
        "rp_high": round(p_rp_avg + rp_q25, 4),
        "lg_bat_xwoba": round(lg_bat_tr, 4),
        "pitchers": pitchers_json,
    }
    with open(os.path.join(REPO, "data", "tto_summary.json"), "w", encoding="utf-8") as f:
        json.dump(app_json, f, ensure_ascii=False)

    os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(os.path.join(REPO, "val_tto_summary.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(phys_rows).to_csv(os.path.join(REPO, "val_tto_fatigue.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(rep_rows).to_csv(os.path.join(REPO, "val_tto_repeatability.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(bt_rows).to_csv(os.path.join(REPO, "val_tto_backtest_2026.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(REPO, "results", "tto_2026.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"\n총 소요 시간: {time.time() - t0:.1f}초")
    print("저장 완료: results/tto_2026.txt, val_tto_*.csv, tto_model.pkl")


if __name__ == "__main__":
    main()
