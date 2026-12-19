"""
사례 12: 포수 프레이밍 & 2026 ABS 챌린지 도입 전후 가치 변화 분석 (2024·2025 vs 2026)

1) 시즌별(2024·2025·2026) 2-fold 경기 단위 OOF LightGBM 기초 콜드스트라이크 확률 +
   교차 랜덤효과 계층 베이즈(build_hier.fit_re: catcher · game_pk[주심+구장] · pitcher · batter)
   → 포수별 CSAA(평균 대비 훔친 스트라이크) 및 카운트별 delta_run_exp 가중 Framing Runs + 90% 구간
2) 2026 ABS 충격 자연실험:
   - 진짜 프레이밍 실력 분산(τ_catcher), 주심·구장 분산(τ_game), 연간 득점 격차(SD·P90-P10) 비교
   - 연도 간 외표본 재현성 & 감쇠 기울기: 2024→2025 (ABS 전) vs 2025→2026 / 2024+2025→2026 (ABS 후)
   - 시즌 내 전반기→후반기 OOF LogLoss 개선폭 비교 (2024 vs 2025 vs 2026)
   - 존 4면(상단·하단·몸쪽·바깥쪽)별 스트라이크율 지형 변화 및 프레이밍 생존율 분해
3) 2026 ABS 챌린지 분석 (Statcast des 타석 종료 2,662건):
   - 타석 종료 중도절단(censoring) 함정 진단 (0-2~2-2 · 3-0~3-1 왜곡 vs 3-2 풀카운트 989건 비절단 대조)
   - 3-2 풀카운트 수비 vs 공격 번복률 · 존 경계별 번복률 · 기대 득점(EV) 분석
   - 직접 메커니즘 검증: 2024~2025 엘리트 프레이머가 2026 타자 챌린지를 더 많이 당하고 더 많이 번복당하는가?

실행:
  python build_framing.py
"""
import json
import os
import sys
import time
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from build_hier import fit_re, logit, sig

FILES = {
    2024: "statcast_2024-04-01_2024-09-30.csv",
    2025: "statcast_2025-03-27_2025-09-28.csv",
    2026: "statcast_2026-03-25_2026-09-27.csv",
}

USECOLS = [
    "game_type", "game_pk", "game_date", "at_bat_number", "pitch_number",
    "fielder_2", "pitcher", "batter", "stand", "p_throws", "pitch_type",
    "description", "events", "des",
    "plate_x", "plate_z", "sz_top", "sz_bot",
    "balls", "strikes", "inning", "inning_topbot", "bat_score_diff",
    "release_speed", "pfx_x", "pfx_z",
    "delta_run_exp", "delta_home_win_exp",
]

FASTBALLS = {"FF", "SI", "FC", "FA"}
BREAKINGS = {"SL", "CU", "KC", "ST", "SV", "CS", "KN"}

BASE_F = [
    "plate_x", "plate_z", "sz_top", "sz_bot", "z_norm",
    "dist_top", "dist_bot", "abs_x", "x_edge", "x_inside",
    "balls", "strikes", "stand_r", "throws_r", "same_hand",
    "pitch_grp", "release_speed", "pfx_x", "pfx_z",
]

EDGE_KO = {"top": "상단", "bottom": "하단", "inside": "몸쪽", "outside": "바깥쪽"}


def find_data_root():
    for cand in [os.path.dirname(HERE), HERE]:
        if os.path.exists(os.path.join(cand, FILES[2026])):
            return cand
    raise FileNotFoundError("Statcast CSV 파일을 찾을 수 없습니다.")


def fetch_catcher_names(catcher_ids, cache_path, log=print):
    names = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            names = json.load(f)
    missing = sorted({int(c) for c in catcher_ids if str(int(c)) not in names})
    if missing:
        log(f"MLB Stats API에서 포수 이름 {len(missing)}명 조회 중...")
        for i in range(0, len(missing), 50):
            chunk = missing[i:i + 50]
            url = "https://statsapi.mlb.com/api/v1/people?personIds=" + ",".join(map(str, chunk))
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "BaseballAI-Research/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                for p in payload.get("people", []):
                    names[str(int(p["id"]))] = p.get("fullName", f"Catcher {p['id']}")
            except Exception as e:
                log(f"  [경고] MLB API 조회 일부 실패 ({e}) — ID 폴백 유지")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(names, f, ensure_ascii=False, indent=2, sort_keys=True)
    return {int(k): v for k, v in names.items()}


def load_taken_pitches(data_root, year):
    path = os.path.join(data_root, FILES[year])
    raw = pd.read_csv(path, usecols=USECOLS, low_memory=False)
    reg = raw[raw["game_type"] == "R"].copy()
    taken = reg[reg["description"].isin(["called_strike", "ball"])].copy()
    req = [
        "fielder_2", "pitcher", "batter", "game_pk",
        "plate_x", "plate_z", "sz_top", "sz_bot",
        "balls", "strikes", "release_speed", "pfx_x", "pfx_z",
    ]
    taken = taken.dropna(subset=req).copy()
    for c in ["fielder_2", "pitcher", "batter", "game_pk", "balls", "strikes"]:
        taken[c] = taken[c].astype(np.int64)

    taken["cs"] = (taken["description"] == "called_strike").astype(np.float64)
    sz_h = np.clip(taken["sz_top"] - taken["sz_bot"], 0.8, 3.0)
    taken["z_norm"] = (taken["plate_z"] - taken["sz_bot"]) / sz_h
    taken["dist_top"] = taken["plate_z"] - taken["sz_top"]
    taken["dist_bot"] = taken["plate_z"] - taken["sz_bot"]
    taken["abs_x"] = taken["plate_x"].abs()
    taken["x_edge"] = taken["abs_x"] - 0.83
    # Statcast 포수 시점: +x=1루쪽(좌타 몸쪽·우타 바깥쪽), -x=3루쪽(우타 몸쪽·좌타 바깥쪽)
    taken["x_inside"] = np.where(taken["stand"] == "R", -taken["plate_x"], taken["plate_x"])
    taken["stand_r"] = (taken["stand"] == "R").astype(np.int8)
    taken["throws_r"] = (taken["p_throws"] == "R").astype(np.int8)
    taken["same_hand"] = (taken["stand"] == taken["p_throws"]).astype(np.int8)
    taken["pitch_grp"] = np.where(
        taken["pitch_type"].isin(FASTBALLS), 0,
        np.where(taken["pitch_type"].isin(BREAKINGS), 1, 2),
    ).astype(np.int8)

    # 시즌 스트라이크존 기준 경계선(shadow zone: 경계 +-0.25ft) 및 최근접 4면 태그
    in_outer = (
        (taken["abs_x"] <= 1.08)
        & (taken["plate_z"] >= taken["sz_bot"] - 0.25)
        & (taken["plate_z"] <= taken["sz_top"] + 0.25)
    )
    in_core = (
        (taken["abs_x"] <= 0.58)
        & (taken["plate_z"] >= taken["sz_bot"] + 0.25)
        & (taken["plate_z"] <= taken["sz_top"] - 0.25)
    )
    taken["is_shadow"] = (in_outer & (~in_core)).astype(np.int8)

    d_top = taken["dist_top"].abs().to_numpy()
    d_bot = taken["dist_bot"].abs().to_numpy()
    d_in = np.abs(taken["x_inside"].to_numpy() - 0.83)
    d_out = np.abs(taken["x_inside"].to_numpy() + 0.83)
    edge_idx = np.argmin(np.vstack([d_top, d_bot, d_in, d_out]), axis=0)
    edge_names = np.array(["top", "bottom", "inside", "outside"])
    taken["nearest_edge"] = edge_names[edge_idx]

    return reg, taken


def make_lgb():
    return lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def oof_base_logit(df):
    fold = (df["game_pk"].to_numpy() % 2)
    X = df[BASE_F]
    y = df["cs"].to_numpy(int)
    p = np.zeros(len(df), dtype=np.float64)
    for k in (0, 1):
        tr = fold != k
        te = ~tr
        m = make_lgb().fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return logit(p), p


def boot_corr_slope(x, y, B=2000, seed=42):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    r = float(np.corrcoef(x, y)[0, 1]) if n >= 3 else np.nan
    b = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)) if n >= 3 and np.var(x, ddof=1) > 0 else np.nan
    rng = np.random.default_rng(seed)
    rs, bs = [], []
    for _ in range(B):
        ix = rng.integers(0, n, size=n)
        xi, yi = x[ix], y[ix]
        if np.std(xi) > 0 and np.std(yi) > 0:
            rs.append(np.corrcoef(xi, yi)[0, 1])
            bs.append(np.cov(xi, yi, ddof=1)[0, 1] / np.var(xi, ddof=1))
    return {
        "n": int(n),
        "r": r,
        "r_lo": float(np.percentile(rs, 2.5)) if rs else np.nan,
        "r_hi": float(np.percentile(rs, 97.5)) if rs else np.nan,
        "slope": b,
        "slope_lo": float(np.percentile(bs, 2.5)) if bs else np.nan,
        "slope_hi": float(np.percentile(bs, 97.5)) if bs else np.nan,
    }


def boot_prop_diff(a_succ, a_n, b_succ, b_n, B=4000, seed=42):
    rng = np.random.default_rng(seed)
    pa = a_succ / a_n
    pb = b_succ / b_n
    sa = rng.binomial(a_n, pa, size=B) / a_n
    sb = rng.binomial(b_n, pb, size=B) / b_n
    diff = sa - sb
    return {
        "pa": float(pa), "pa_lo": float(np.percentile(sa, 2.5)), "pa_hi": float(np.percentile(sa, 97.5)),
        "pb": float(pb), "pb_lo": float(np.percentile(sb, 2.5)), "pb_hi": float(np.percentile(sb, 97.5)),
        "diff": float(pa - pb), "diff_lo": float(np.percentile(diff, 2.5)), "diff_hi": float(np.percentile(diff, 97.5)),
    }


def within_season_half_oof(df, o_lgb, year, log=print):
    """전반기(< YYYY-07-01) 포수 랜덤효과 학습 → 후반기 외표본 LogLoss/Brier 개선 검증"""
    cut = f"{year}-07-01"
    h1 = (df["game_date"] < cut).to_numpy()
    h2 = ~h1
    y1 = df.loc[h1, "cs"].to_numpy(float)
    y2 = df.loc[h2, "cs"].to_numpy(float)
    o1, o2 = o_lgb[h1], o_lgb[h2]
    res1 = fit_re(
        y1, o1,
        {
            "catcher": df.loc[h1, "fielder_2"].to_numpy(),
            "game": df.loc[h1, "game_pk"].to_numpy(),
            "pitcher": df.loc[h1, "pitcher"].to_numpy(),
            "batter": df.loc[h1, "batter"].to_numpy(),
        },
        outer=15, inner=3, log=None,
    )
    rc = res1["catcher"]
    u_c2 = rc.take(rc.idx(df.loc[h2, "fielder_2"].to_numpy()))
    p_base = sig(o2)
    p_with_c = sig(o2 + u_c2)
    ll_base = float(log_loss(y2, p_base))
    ll_c = float(log_loss(y2, p_with_c))
    br_base = float(brier_score_loss(y2, p_base))
    br_c = float(brier_score_loss(y2, p_with_c))
    return {
        "h1_n": int(h1.sum()),
        "h2_n": int(h2.sum()),
        "ll_base": ll_base,
        "ll_with_catcher": ll_c,
        "ll_gain_bps": float((ll_base - ll_c) * 10000.0),
        "brier_gain_bps": float((br_base - br_c) * 10000.0),
        "tau_c_h1": float(rc.tau2 ** 0.5),
    }


def fit_season(df, year, rv_map, names, log=print):
    t0 = time.time()
    o_lgb, p_oof = oof_base_logit(df)
    y = df["cs"].to_numpy(float)
    auc = float(roc_auc_score(y, p_oof))
    ll = float(log_loss(y, p_oof))
    cal_diff = float(p_oof.mean() - y.mean())

    log(f"\n[{year}] 노스윙 {len(df):,}구 (경계선 {int(df['is_shadow'].sum()):,}구) | OOF AUC={auc:.4f}, LogLoss={ll:.4f}, 편향={cal_diff:+.5f}")

    # 전반기→후반기 시즌 내 외표본 포수 예측력 확인
    half_eval = within_season_half_oof(df, o_lgb, year, log=log)
    log(f"  전반기→후반기 포수 RE 추가 OOF 개선: ΔLogLoss={half_eval['ll_gain_bps']:+.2f} bps, ΔBrier={half_eval['brier_gain_bps']:+.2f} bps (전반기 τ_c={half_eval['tau_c_h1']:.3f})")

    groups = {
        "catcher": df["fielder_2"].to_numpy(),
        "game": df["game_pk"].to_numpy(),
        "pitcher": df["pitcher"].to_numpy(),
        "batter": df["batter"].to_numpy(),
    }
    res = fit_re(y, o_lgb, groups, outer=20, inner=3, log=log)

    rc = res["catcher"]
    rg = res["game"]
    rp = res["pitcher"]
    rb = res["batter"]

    u_c = rc.take(rc.idx(groups["catcher"]))
    u_g = rg.take(rg.idx(groups["game"]))
    u_p = rp.take(rp.idx(groups["pitcher"]))
    u_b = rb.take(rb.idx(groups["batter"]))
    eta_other = o_lgb + u_g + u_p + u_b

    p_with = sig(eta_other + u_c)
    p_avg = sig(eta_other)
    rv = np.array([rv_map[(b, s)] for b, s in zip(df["balls"].to_numpy(), df["strikes"].to_numpy())], dtype=np.float64)

    # 포수별 집계 + 90% 구간
    c_ids = groups["catcher"]
    se_map = {int(k): float(np.sqrt(v)) for k, v in zip(rc.keys, rc.var)}
    mu_map = {int(k): float(v) for k, v in zip(rc.keys, rc.mu)}
    se_arr = np.array([se_map[int(c)] for c in c_ids])
    p_lo = sig(eta_other + (u_c - 1.645 * se_arr))
    p_hi = sig(eta_other + (u_c + 1.645 * se_arr))

    work = pd.DataFrame({
        "catcher_id": c_ids,
        "is_shadow": df["is_shadow"].to_numpy(),
        "nearest_edge": df["nearest_edge"].to_numpy(),
        "eb_str": p_with - p_avg,
        "eb_str_lo": p_lo - p_avg,
        "eb_str_hi": p_hi - p_avg,
        "raw_str": y - p_avg,
        "eb_runs": (p_with - p_avg) * rv,
        "eb_runs_lo": (p_lo - p_avg) * rv,
        "eb_runs_hi": (p_hi - p_avg) * rv,
        "raw_runs": (y - p_avg) * rv,
    })

    agg = work.groupby("catcher_id", as_index=False).agg(
        n_taken=("eb_str", "size"),
        n_shadow=("is_shadow", "sum"),
        eb_strikes=("eb_str", "sum"),
        eb_strikes_lo90=("eb_str_lo", "sum"),
        eb_strikes_hi90=("eb_str_hi", "sum"),
        raw_strikes=("raw_str", "sum"),
        eb_runs=("eb_runs", "sum"),
        eb_runs_lo90=("eb_runs_lo", "sum"),
        eb_runs_hi90=("eb_runs_hi", "sum"),
        raw_runs=("raw_runs", "sum"),
    )
    agg["season"] = year
    agg["catcher_name"] = agg["catcher_id"].map(lambda c: names.get(int(c), f"Catcher {int(c)}"))
    agg["mu_logodds"] = agg["catcher_id"].map(mu_map)
    agg["se_logodds"] = agg["catcher_id"].map(se_map)
    agg["eb_csaa_1k"] = agg["eb_strikes"] / agg["n_taken"] * 1000.0
    agg["raw_csaa_1k"] = agg["raw_strikes"] / agg["n_taken"] * 1000.0
    agg["eb_runs_1k"] = agg["eb_runs"] / agg["n_taken"] * 1000.0
    agg["raw_runs_1k"] = agg["raw_runs"] / agg["n_taken"] * 1000.0
    agg = agg.sort_values("eb_runs", ascending=False).reset_index(drop=True)

    # 존 4면별(경계선 투구 한정) 포수 랜덤효과 τ_catcher 분해 + 물리 좌표 기준 스트라이크율
    edge_stats = {}
    sh_mask = df["is_shadow"].to_numpy() == 1
    for edge in ["top", "bottom", "inside", "outside"]:
        em = sh_mask & (df["nearest_edge"].to_numpy() == edge)
        res_e = fit_re(y[em], eta_other[em], {"catcher": c_ids[em]}, outer=15, inner=3, log=None)
        re_c = res_e["catcher"]
        # 포수별 raw edge CSAA / 1,000구 (연도 간 경계선별 재현성용)
        ed_df = pd.DataFrame({
            "catcher_id": c_ids[em],
            "raw_str": y[em] - p_avg[em],
        }).groupby("catcher_id", as_index=False).agg(n=("raw_str", "size"), raw_str=("raw_str", "sum"))
        ed_df["mu"] = ed_df["catcher_id"].map(dict(zip(re_c.keys.astype(int), re_c.mu)))
        ed_df["raw_1k"] = ed_df["raw_str"] / ed_df["n"] * 1000.0
        edge_stats[edge] = {
            "n_shadow": int(em.sum()),
            "cs_rate": float(y[em].mean()),
            "tau_catcher": float(re_c.tau2 ** 0.5),
            "catcher_df": ed_df,
        }

    # 동일 물리 좌표 박스(연도 간 ABS 존 스키마 변화와 무관한 순수 물리 좌표 스트라이크율)
    px = df["plate_x"].to_numpy()
    pz = df["plate_z"].to_numpy()
    xin = df["x_inside"].to_numpy()
    phys_top = (np.abs(px) <= 0.83) & (pz >= 3.15) & (pz <= 3.60)
    phys_bot = (np.abs(px) <= 0.83) & (pz >= 1.40) & (pz <= 1.85)
    phys_in = (xin >= 0.70) & (xin <= 1.05) & (pz >= 1.85) & (pz <= 3.15)
    phys_out = (xin >= -1.05) & (xin <= -0.70) & (pz >= 1.85) & (pz <= 3.15)
    phys_cs = {
        "top": {"n": int(phys_top.sum()), "cs": float(y[phys_top].mean())},
        "bottom": {"n": int(phys_bot.sum()), "cs": float(y[phys_bot].mean())},
        "inside": {"n": int(phys_in.sum()), "cs": float(y[phys_in].mean())},
        "outside": {"n": int(phys_out.sum()), "cs": float(y[phys_out].mean())},
    }

    qual = agg[agg["n_taken"] >= 1500]
    summary = {
        "season": int(year),
        "n_taken": int(len(df)),
        "n_shadow": int(sh_mask.sum()),
        "n_catchers_all": int(len(agg)),
        "n_catchers_qual1500": int(len(qual)),
        "cs_rate": float(y.mean()),
        "oof_auc": auc,
        "oof_logloss": ll,
        "tau_catcher": float(rc.tau2 ** 0.5),
        "tau_game": float(rg.tau2 ** 0.5),
        "tau_pitcher": float(rp.tau2 ** 0.5),
        "tau_batter": float(rb.tau2 ** 0.5),
        "qual_eb_runs_sd": float(qual["eb_runs"].std()),
        "qual_eb_runs_p90_p10": float(np.percentile(qual["eb_runs"], 90) - np.percentile(qual["eb_runs"], 10)),
        "qual_eb_runs_max": float(qual["eb_runs"].max()),
        "qual_eb_runs_min": float(qual["eb_runs"].min()),
        "qual_eb_runs_1k_sd": float(qual["eb_runs_1k"].std()),
        "qual_raw_runs_1k_sd": float(qual["raw_runs_1k"].std()),
        "half_oof": half_eval,
        "phys_cs": phys_cs,
        "edge_tau": {k: v["tau_catcher"] for k, v in edge_stats.items()},
        "edge_cs": {k: v["cs_rate"] for k, v in edge_stats.items()},
        "edge_n": {k: v["n_shadow"] for k, v in edge_stats.items()},
    }
    log(
        f"  [{year}] 완료 ({time.time() - t0:.1f}초) | τ_catcher={summary['tau_catcher']:.4f}, τ_game={summary['tau_game']:.4f}, "
        f"τ_pitcher={summary['tau_pitcher']:.4f}, τ_batter={summary['tau_batter']:.4f} | "
        f"규정 포수({len(qual)}명) Framing Runs SD={summary['qual_eb_runs_sd']:.2f}, P90-P10={summary['qual_eb_runs_p90_p10']:.2f}"
    )
    return agg, summary, edge_stats


def analyze_abs_challenges(reg26, c24, c25, c26, names, log=print):
    ch = reg26[reg26["des"].fillna("").str.contains(r"challenged \(pitch result\)", case=False, regex=True)].copy()
    ch["overturned"] = ch["des"].str.contains("overturned", case=False)
    ch["is_k"] = ch["events"].str.contains("strikeout", na=False)
    ch["is_bb"] = ch["events"] == "walk"
    ch["side"] = np.where(
        (ch["overturned"] & ch["is_bb"]) | ((~ch["overturned"]) & ch["is_k"]),
        "offense",
        "defense",
    )
    ch["fielder_2"] = ch["fielder_2"].astype(np.int64)
    ch["abs_dre"] = ch["delta_run_exp"].abs()
    ch["abs_wpa"] = ch["delta_home_win_exp"].abs()

    # 최근접 존 경계 (2026 ABS 존 기준)
    ch["x_inside"] = np.where(ch["stand"] == "R", -ch["plate_x"], ch["plate_x"])
    d_top = (ch["plate_z"] - ch["sz_top"]).abs().to_numpy()
    d_bot = (ch["plate_z"] - ch["sz_bot"]).abs().to_numpy()
    d_in = np.abs(ch["x_inside"].to_numpy() - 0.83)
    d_out = np.abs(ch["x_inside"].to_numpy() + 0.83)
    edge_names = np.array(["top", "bottom", "inside", "outside"])
    ch["nearest_edge"] = edge_names[np.argmin(np.vstack([d_top, d_bot, d_in, d_out]), axis=0)]

    # 1) 카운트 × 진영별 중도절단 진단표
    censor_rows = []
    for (b, s, side), g in ch.groupby(["balls", "strikes", "side"]):
        censor_rows.append({
            "count": f"{int(b)}-{int(s)}",
            "side": side,
            "n": int(len(g)),
            "overturned": int(g["overturned"].sum()),
            "overturn_rate": float(g["overturned"].mean()),
            "censored": not (int(b) == 3 and int(s) == 2),
        })

    # 2) 비절단 3-2 풀카운트 심층 분석
    fc = ch[(ch["balls"] == 3) & (ch["strikes"] == 2)].copy()
    fc_def = fc[fc["side"] == "defense"]
    fc_off = fc[fc["side"] == "offense"]
    fc_cmp = boot_prop_diff(
        int(fc_def["overturned"].sum()), len(fc_def),
        int(fc_off["overturned"].sum()), len(fc_off),
    )

    # 경계선별 3-2 챌린지
    fc_edges = []
    for edge in ["top", "bottom", "inside", "outside"]:
        sub = fc[fc["nearest_edge"] == edge]
        sd = sub[sub["side"] == "defense"]
        so = sub[sub["side"] == "offense"]
        fc_edges.append({
            "edge": edge,
            "edge_ko": EDGE_KO[edge],
            "n_total": int(len(sub)),
            "overturn_all": float(sub["overturned"].mean()) if len(sub) else np.nan,
            "n_def": int(len(sd)),
            "def_overturn": float(sd["overturned"].mean()) if len(sd) else np.nan,
            "n_off": int(len(so)),
            "off_overturn": float(so["overturned"].mean()) if len(so) else np.nan,
        })

    # 이닝·점수차별 3-2 챌린지 (클러치/승부처)
    fc["inn_grp"] = np.where(fc["inning"] <= 5, "1~5회", np.where(fc["inning"] <= 7, "6~7회", "8회+"))
    fc["close_game"] = fc["bat_score_diff"].abs() <= 2
    fc_lev = []
    for grp, g in fc.groupby("inn_grp"):
        fc_lev.append({
            "inning_group": grp,
            "n": int(len(g)),
            "overturn_rate": float(g["overturned"].mean()),
            "mean_abs_dre": float(g["abs_dre"].mean()),
            "mean_abs_wpa": float(g["abs_wpa"].mean()),
        })

    # 3) 직접 메커니즘 검증: 2024~2025 프레이밍 실력 vs 2026 타자 챌린지·번복률
    pre = pd.concat([c24, c25], ignore_index=True).groupby("catcher_id", as_index=False).agg(
        n_taken_2425=("n_taken", "sum"),
        eb_runs_2425=("eb_runs", "sum"),
        eb_strikes_2425=("eb_strikes", "sum"),
    )
    pre["eb_runs_1k_2425"] = pre["eb_runs_2425"] / pre["n_taken_2425"] * 1000.0
    pre["eb_csaa_1k_2425"] = pre["eb_strikes_2425"] / pre["n_taken_2425"] * 1000.0

    # 포수별 2026 타자 챌린지(공격 측이 포수 상대로 건 챌린지) & 포수 자체 수비 챌린지
    off_all = ch[ch["side"] == "offense"].groupby("fielder_2").agg(
        off_chal_all=("overturned", "size"),
    )
    off_fc = fc[fc["side"] == "offense"].groupby("fielder_2").agg(
        off_chal_32=("overturned", "size"),
        off_over_32=("overturned", "sum"),
    )
    def_fc = fc[fc["side"] == "defense"].groupby("fielder_2").agg(
        def_chal_32=("overturned", "size"),
        def_over_32=("overturned", "sum"),
    )
    # 2026 포수별 3-2 풀카운트 노스윙 수(정규화 분모)
    taken26_32 = reg26[
        (reg26["description"].isin(["called_strike", "ball"]))
        & (reg26["balls"] == 3) & (reg26["strikes"] == 2)
    ].groupby("fielder_2").size().rename("n_taken_32")

    mech = c26[["catcher_id", "catcher_name", "n_taken", "eb_runs", "eb_runs_1k", "raw_runs_1k", "eb_csaa_1k", "raw_csaa_1k"]].merge(
        pre, on="catcher_id", how="inner"
    ).merge(off_all, left_on="catcher_id", right_index=True, how="left"
    ).merge(off_fc, left_on="catcher_id", right_index=True, how="left"
    ).merge(def_fc, left_on="catcher_id", right_index=True, how="left"
    ).merge(taken26_32, left_on="catcher_id", right_index=True, how="left")

    for col in ["off_chal_all", "off_chal_32", "off_over_32", "def_chal_32", "def_over_32", "n_taken_32"]:
        mech[col] = mech[col].fillna(0)

    mech_q = mech[(mech["n_taken_2425"] >= 1500) & (mech["n_taken"] >= 1500)].copy()
    mech_q["off_chal_per1k"] = mech_q["off_chal_all"] / mech_q["n_taken"] * 1000.0
    mech_q["off_over32_per1k"] = mech_q["off_over_32"] / mech_q["n_taken"] * 1000.0
    mech_q["def_chal32_per1k"] = mech_q["def_chal_32"] / mech_q["n_taken"] * 1000.0
    mech_q["def_over32_per1k"] = mech_q["def_over_32"] / mech_q["n_taken"] * 1000.0
    mech_q["off_chal32_rate"] = np.where(mech_q["n_taken_32"] > 0, mech_q["off_chal_32"] / mech_q["n_taken_32"], np.nan)
    mech_q["runs_1k_delta"] = mech_q["eb_runs_1k"] - mech_q["eb_runs_1k_2425"]

    mech_tests = {
        "n_catchers": int(len(mech_q)),
        "pre_framing_vs_off_chal_per1k": boot_corr_slope(mech_q["eb_csaa_1k_2425"], mech_q["off_chal_per1k"]),
        "pre_framing_vs_off_over32_per1k": boot_corr_slope(mech_q["eb_csaa_1k_2425"], mech_q["off_over32_per1k"]),
        "pre_framing_vs_def_chal32_per1k": boot_corr_slope(mech_q["eb_csaa_1k_2425"], mech_q["def_chal32_per1k"]),
        "pre_framing_vs_2026_raw_csaa_1k": boot_corr_slope(mech_q["eb_csaa_1k_2425"], mech_q["raw_csaa_1k"]),
        "pre_framing_vs_2026_raw_runs_1k": boot_corr_slope(mech_q["eb_runs_1k_2425"], mech_q["raw_runs_1k"]),
    }

    # 상위 vs 하위 24-25 프레이머 3등분 그룹별 2026 결과 비교
    mech_q["tier"] = pd.qcut(mech_q["eb_runs_1k_2425"], 3, labels=["하위 1/3", "중위 1/3", "상위 1/3"])
    tier_rows = []
    for t_lbl in ["상위 1/3", "중위 1/3", "하위 1/3"]:
        g = mech_q[mech_q["tier"] == t_lbl]
        tot_off32 = int(g["off_chal_32"].sum())
        tot_off32_ov = int(g["off_over_32"].sum())
        tot_def32 = int(g["def_chal_32"].sum())
        tot_def32_ov = int(g["def_over_32"].sum())
        tier_rows.append({
            "tier": t_lbl,
            "n": int(len(g)),
            "pre_runs_1k": float(g["eb_runs_1k_2425"].mean()),
            "y26_raw_runs_1k": float(g["raw_runs_1k"].mean()),
            "y26_eb_runs_1k": float(g["eb_runs_1k"].mean()),
            "off_chal_per1k": float(g["off_chal_all"].sum() / g["n_taken"].sum() * 1000.0),
            "off_32_overturn": float(tot_off32_ov / tot_off32) if tot_off32 > 0 else np.nan,
            "off_32_n": tot_off32,
            "def_32_overturn": float(tot_def32_ov / tot_def32) if tot_def32 > 0 else np.nan,
            "def_32_n": tot_def32,
        })

    # 3-2 포수별 수비 챌린지 표본 확인 (개인 스킬 vs 노이즈 천장)
    fc_def_c = fc_def.groupby("fielder_2")["overturned"].agg(["count", "sum", "mean"]).reset_index()
    fc_def_c["catcher_name"] = fc_def_c["fielder_2"].map(lambda c: names.get(int(c), f"Catcher {int(c)}"))
    fc_def_c = fc_def_c.sort_values(["count", "mean"], ascending=False)

    return {
        "total_terminal_challenges": int(len(ch)),
        "censor_table": censor_rows,
        "full_count_32": {
            "n_total": int(len(fc)),
            "n_def": int(len(fc_def)),
            "n_off": int(len(fc_off)),
            "def_overturned": int(fc_def["overturned"].sum()),
            "off_overturned": int(fc_off["overturned"].sum()),
            "comparison": fc_cmp,
            "mean_abs_dre_overturned": float(fc.loc[fc["overturned"], "abs_dre"].mean()),
            "mean_abs_wpa_overturned": float(fc.loc[fc["overturned"], "abs_wpa"].mean()),
            "by_edge": fc_edges,
            "by_inning": fc_lev,
        },
        "mechanism_tests": mech_tests,
        "tier_comparison": tier_rows,
        "top_def_challengers_32": fc_def_c.head(15).to_dict(orient="records"),
    }


def main():
    t_all = time.time()
    data_root = find_data_root()
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    log("=== Baseball_AI 사례 12: 포수 프레이밍 & 2026 ABS 도입 전후 가치 변화 (2024·2025 vs 2026) ===")

    # 1) 3시즌 로드 및 공통 카운트별 Run Value 계산
    regs, takens = {}, {}
    all_cids = set()
    for yr in (2024, 2025, 2026):
        reg, tk = load_taken_pitches(data_root, yr)
        regs[yr] = reg
        takens[yr] = tk
        all_cids |= set(tk["fielder_2"].unique().tolist())

    cache_path = os.path.join(HERE, "data", "catcher_names.json")
    names = fetch_catcher_names(all_cids, cache_path, log=log)

    pooled_rv = pd.concat([takens[yr][["balls", "strikes", "cs", "delta_run_exp"]] for yr in (2024, 2025, 2026)])
    g_rv = pooled_rv.groupby(["balls", "strikes", "cs"])["delta_run_exp"].mean().unstack()
    rv_diff = (g_rv[0.0] - g_rv[1.0]).to_dict()
    log("\n[공통 카운트별 콜드스트라이크−볼 득점 가치 (2024~2026 통합)]")
    log("  " + " | ".join(f"{b}-{s}: {rv_diff[(b, s)]:.3f}" for b in range(4) for s in range(3)))

    # 2) 시즌별 계층 베이즈 프레이밍 모델 학습
    catchers_by_yr, summaries, edges_by_yr = {}, {}, {}
    for yr in (2024, 2025, 2026):
        agg, summ, ed = fit_season(takens[yr], yr, rv_diff, names, log=log)
        catchers_by_yr[yr] = agg
        summaries[yr] = summ
        edges_by_yr[yr] = ed

    # 3) 시즌 비교 요약표
    log("\n" + "=" * 78)
    log("[1] 2024·2025 (ABS 전) vs 2026 (ABS 챌린지) — 진짜 프레이밍 분산 · 주심 분산 · 연간 득점 격차")
    log("=" * 78)
    for yr in (2024, 2025, 2026):
        s = summaries[yr]
        log(
            f"  {yr}: τ_catcher={s['tau_catcher']:.4f} | τ_game(주심+구장)={s['tau_game']:.4f} | "
            f"τ_pitcher={s['tau_pitcher']:.4f} | τ_batter={s['tau_batter']:.4f} | "
            f"규정포수({s['n_catchers_qual1500']}명) Runs SD={s['qual_eb_runs_sd']:.2f}, "
            f"P90-P10={s['qual_eb_runs_p90_p10']:.2f}, Max={s['qual_eb_runs_max']:+.1f}, Min={s['qual_eb_runs_min']:+.1f} | "
            f"전→후반기 OOF ΔLL={s['half_oof']['ll_gain_bps']:+.2f}bps"
        )
    tau_pre = 0.5 * (summaries[2024]["tau_catcher"] + summaries[2025]["tau_catcher"])
    tau_chg = (summaries[2026]["tau_catcher"] / tau_pre - 1.0) * 100.0
    sd_pre = 0.5 * (summaries[2024]["qual_eb_runs_sd"] + summaries[2025]["qual_eb_runs_sd"])
    sd_chg = (summaries[2026]["qual_eb_runs_sd"] / sd_pre - 1.0) * 100.0
    game_pre = 0.5 * (summaries[2024]["tau_game"] + summaries[2025]["tau_game"])
    game_chg = (summaries[2026]["tau_game"] / game_pre - 1.0) * 100.0
    log(f"  → 2024~25 평균 대비 2026 변화: τ_catcher {tau_chg:+.1f}% | τ_game(주심+구장) {game_chg:+.1f}% | 규정포수 Framing Runs SD {sd_chg:+.1f}%")

    # 4) 연도 간 외표본 재현성 & ABS 감쇠 기울기 (2024→2025 vs 2025→2026)
    log("\n" + "=" * 78)
    log("[2] 연도 간 외표본 프레이밍 재현성 & ABS 감쇠 기울기 (전년 EB 예측 → 익년 원시[비축소] 결과)")
    log("=" * 78)
    rep_res = {}
    for label, y_tr, y_te in [("2024->2025 (ABS 전)", 2024, 2025), ("2025->2026 (ABS 전환)", 2025, 2026)]:
        m = catchers_by_yr[y_tr][["catcher_id", "catcher_name", "n_taken", "eb_csaa_1k", "eb_runs_1k", "mu_logodds"]].merge(
            catchers_by_yr[y_te][["catcher_id", "n_taken", "raw_csaa_1k", "raw_runs_1k", "eb_runs_1k"]],
            on="catcher_id", suffixes=("_tr", "_te"),
        )
        mq = m[(m["n_taken_tr"] >= 1500) & (m["n_taken_te"] >= 1500)]
        st_csaa = boot_corr_slope(mq["eb_csaa_1k"], mq["raw_csaa_1k"])
        st_runs = boot_corr_slope(mq["eb_runs_1k_tr"], mq["raw_runs_1k"])
        rep_res[label] = {"csaa_1k": st_csaa, "runs_1k": st_runs}
        log(
            f"  {label:22s} (n={st_csaa['n']:2d}명): "
            f"CSAA/1k r={st_csaa['r']:+.3f} [{st_csaa['r_lo']:+.3f}, {st_csaa['r_hi']:+.3f}] 기울기={st_csaa['slope']:.2f} [{st_csaa['slope_lo']:.2f}, {st_csaa['slope_hi']:.2f}] | "
            f"Runs/1k r={st_runs['r']:+.3f} [{st_runs['r_lo']:+.3f}, {st_runs['r_hi']:+.3f}] 기울기={st_runs['slope']:.2f} [{st_runs['slope_lo']:.2f}, {st_runs['slope_hi']:.2f}]"
        )

    # 2024+2025 합산 → 2026
    pre_2425 = pd.concat([catchers_by_yr[2024], catchers_by_yr[2025]], ignore_index=True).groupby("catcher_id", as_index=False).agg(
        n_taken=("n_taken", "sum"), eb_strikes=("eb_strikes", "sum"), eb_runs=("eb_runs", "sum")
    )
    pre_2425["eb_csaa_1k"] = pre_2425["eb_strikes"] / pre_2425["n_taken"] * 1000.0
    pre_2425["eb_runs_1k"] = pre_2425["eb_runs"] / pre_2425["n_taken"] * 1000.0
    m2425_26 = pre_2425.merge(catchers_by_yr[2026][["catcher_id", "n_taken", "raw_csaa_1k", "raw_runs_1k"]], on="catcher_id", suffixes=("_pre", "_26"))
    mq_2425 = m2425_26[(m2425_26["n_taken_pre"] >= 2000) & (m2425_26["n_taken_26"] >= 1500)]
    st_2425_csaa = boot_corr_slope(mq_2425["eb_csaa_1k"], mq_2425["raw_csaa_1k"])
    st_2425_runs = boot_corr_slope(mq_2425["eb_runs_1k"], mq_2425["raw_runs_1k"])
    rep_res["2024+2025->2026 (ABS 전환)"] = {"csaa_1k": st_2425_csaa, "runs_1k": st_2425_runs}
    log(
        f"  {'2024+2025->2026':22s} (n={st_2425_csaa['n']:2d}명): "
        f"CSAA/1k r={st_2425_csaa['r']:+.3f} [{st_2425_csaa['r_lo']:+.3f}, {st_2425_csaa['r_hi']:+.3f}] 기울기={st_2425_csaa['slope']:.2f} | "
        f"Runs/1k r={st_2425_runs['r']:+.3f} [{st_2425_runs['r_lo']:+.3f}, {st_2425_runs['r_hi']:+.3f}] 기울기={st_2425_runs['slope']:.2f}"
    )

    # 5) 존 4면(상단·하단·몸쪽·바깥쪽)별 지형 변화 & 프레이밍 생존율
    log("\n" + "=" * 78)
    log("[3] 존 4면(상단·하단·몸쪽·바깥쪽)별 스트라이크율 지형 & 포수 프레이밍 분산(τ) 변화")
    log("=" * 78)
    edge_summary = []
    for edge in ["top", "bottom", "inside", "outside"]:
        t24 = summaries[2024]["edge_tau"][edge]
        t25 = summaries[2025]["edge_tau"][edge]
        t26 = summaries[2026]["edge_tau"][edge]
        p24 = summaries[2024]["phys_cs"][edge]["cs"]
        p25 = summaries[2025]["phys_cs"][edge]["cs"]
        p26 = summaries[2026]["phys_cs"][edge]["cs"]
        # 경계선별 연도 간 재현성 (24→25 vs 25→26)
        e24 = edges_by_yr[2024][edge]["catcher_df"]
        e25 = edges_by_yr[2025][edge]["catcher_df"]
        e26 = edges_by_yr[2026][edge]["catcher_df"]
        m_pre = e24[e24["n"] >= 150].merge(e25[e25["n"] >= 150], on="catcher_id", suffixes=("_tr", "_te"))
        m_abs = e25[e25["n"] >= 150].merge(e26[e26["n"] >= 150], on="catcher_id", suffixes=("_tr", "_te"))
        r_pre = boot_corr_slope(m_pre["mu_tr"], m_pre["raw_1k_te"])
        r_abs = boot_corr_slope(m_abs["mu_tr"], m_abs["raw_1k_te"])
        chg_pct = (t26 / (0.5 * (t24 + t25)) - 1.0) * 100.0
        edge_summary.append({
            "edge": edge, "edge_ko": EDGE_KO[edge],
            "phys_cs_2024": p24, "phys_cs_2025": p25, "phys_cs_2026": p26,
            "tau_2024": t24, "tau_2025": t25, "tau_2026": t26,
            "tau_chg_pct": chg_pct,
            "r_24_25": r_pre["r"], "r_25_26": r_abs["r"],
            "n_24_25": r_pre["n"], "n_25_26": r_abs["n"],
        })
        log(
            f"  {EDGE_KO[edge]:4s} | 물리 CS%: {p24:.3f} → {p25:.3f} → {p26:.3f} ({(p26 - p25)*100:+.1f}%p) | "
            f"τ_catcher: {t24:.3f} → {t25:.3f} → {t26:.3f} ({chg_pct:+.1f}%) | "
            f"재현성 r: 24→25 {r_pre['r']:+.3f}(n={r_pre['n']}) vs 25→26 {r_abs['r']:+.3f}(n={r_abs['n']})"
        )

    # 6) 2026 ABS 챌린지 분석
    log("\n" + "=" * 78)
    log("[4] 2026 ABS 챌린지 분석 — 타석 종료 중도절단 함정 & 3-2 풀카운트 비절단 대조 (n=989)")
    log("=" * 78)
    abs_res = analyze_abs_challenges(regs[2026], catchers_by_yr[2024], catchers_by_yr[2025], catchers_by_yr[2026], names, log=log)
    log(f"  Statcast des 타석 종료 투구 챌린지 총 {abs_res['total_terminal_challenges']:,}건")
    log("  [중도절단 진단] 0-2~2-2(수비 100%/공격 0%), 3-0~3-1(공격 100%/수비 0%) → 타석 종료 이벤트만 기록되므로 왜곡됨!")
    fc = abs_res["full_count_32"]
    cmp = fc["comparison"]
    log(
        f"  [비절단 3-2 풀카운트 n={fc['n_total']}] "
        f"수비(포수·투수) {fc['def_overturned']}/{fc['n_def']} = {cmp['pa']*100:.1f}% [{cmp['pa_lo']*100:.1f}, {cmp['pa_hi']*100:.1f}%] vs "
        f"공격(타자) {fc['off_overturned']}/{fc['n_off']} = {cmp['pb']*100:.1f}% [{cmp['pb_lo']*100:.1f}, {cmp['pb_hi']*100:.1f}%] | "
        f"차이 {cmp['diff']*100:+.1f}%p [{cmp['diff_lo']*100:+.1f}, {cmp['diff_hi']*100:+.1f}%p]"
    )
    log(f"  3-2 번복 시 평균 실제 득점 변동 |ΔRE|={fc['mean_abs_dre_overturned']:.3f}점 · 승률 변동 |ΔWPA|={fc['mean_abs_wpa_overturned']*100:.2f}%p")
    for er in fc["by_edge"]:
        log(f"    3-2 경계 [{er['edge_ko']:4s}] n={er['n_total']:3d} | 전체 번복 {er['overturn_all']*100:.1f}% | 수비 {er['def_overturn']*100:.1f}%(n={er['n_def']}) | 공격 {er['off_overturn']*100:.1f}%(n={er['n_off']})")

    log("\n[5] 직접 메커니즘 검증: 2024~2025 엘리트 프레이밍 포수는 2026 타자 챌린지를 더 많이 당하는가?")
    mt = abs_res["mechanism_tests"]
    for lbl, key in [
        ("24~25 CSAA/1k vs 2026 타자 챌린지 빈도(/1k)", "pre_framing_vs_off_chal_per1k"),
        ("24~25 CSAA/1k vs 2026 3-2 타자 번복 빈도(/1k)", "pre_framing_vs_off_over32_per1k"),
        ("24~25 CSAA/1k vs 2026 3-2 포수 수비 챌린지(/1k)", "pre_framing_vs_def_chal32_per1k"),
        ("24~25 Runs/1k vs 2026 원시 Framing Runs/1k", "pre_framing_vs_2026_raw_runs_1k"),
    ]:
        st = mt[key]
        log(f"  {lbl:44s} (n={st['n']}): r={st['r']:+.3f} [{st['r_lo']:+.3f}, {st['r_hi']:+.3f}] 기울기={st['slope']:+.3f}")

    log("  [24~25 프레이밍 3등분 그룹별 2026 실제 성적]")
    for tr in abs_res["tier_comparison"]:
        log(
            f"    {tr['tier']} (n={tr['n']:2d}): 24~25 EB {tr['pre_runs_1k']:+.2f}/1k → 2026 원시 {tr['y26_raw_runs_1k']:+.2f}/1k (EB {tr['y26_eb_runs_1k']:+.2f}/1k) | "
            f"타자 챌린지 {tr['off_chal_per1k']:.2f}/1k | 3-2 타자 번복률 {tr['off_32_overturn']*100:.1f}%(n={tr['off_32_n']}) | 3-2 수비 번복률 {tr['def_32_overturn']*100:.1f}%(n={tr['def_32_n']})"
        )

    # 7) 2025 vs 2026 Top / Bottom 포수 리더보드 출력
    log("\n" + "=" * 78)
    log("[6] 2026 시즌 포수 프레이밍 Top 10 & Bottom 5 (규정 1,500 노스윙 투구 이상)")
    log("=" * 78)
    q26 = catchers_by_yr[2026][catchers_by_yr[2026]["n_taken"] >= 1500].copy()
    p2425_map = pre_2425.set_index("catcher_id")["eb_runs_1k"].to_dict()
    for grp_name, sub in [("Top 10", q26.head(10)), ("Bottom 5", q26.tail(5))]:
        log(f"  -- {grp_name} --")
        for _, r in sub.iterrows():
            prev = p2425_map.get(int(r["catcher_id"]), np.nan)
            prev_s = f"{prev:+.2f}" if pd.notna(prev) else "  -  "
            log(
                f"    {r['catcher_name']:22s} | 노스윙 {int(r['n_taken']):4d} | "
                f"EB Runs {r['eb_runs']:+5.1f} [{r['eb_runs_lo90']:+5.1f}, {r['eb_runs_hi90']:+5.1f}] | "
                f"26 Runs/1k {r['eb_runs_1k']:+5.2f} (24~25 {prev_s})"
            )

    # 8) CSV · TXT · 앱용 JSON 저장
    all_cat = pd.concat([catchers_by_yr[2024], catchers_by_yr[2025], catchers_by_yr[2026]], ignore_index=True)
    all_cat.to_csv(os.path.join(HERE, "val_framing_catchers.csv"), index=False, encoding="utf-8-sig")

    summ_rows = []
    for yr in (2024, 2025, 2026):
        s = summaries[yr]
        summ_rows.append({
            "season": yr, "n_taken": s["n_taken"], "n_shadow": s["n_shadow"],
            "cs_rate": round(s["cs_rate"], 4), "oof_auc": round(s["oof_auc"], 4),
            "oof_logloss": round(s["oof_logloss"], 4),
            "tau_catcher": round(s["tau_catcher"], 4), "tau_game": round(s["tau_game"], 4),
            "tau_pitcher": round(s["tau_pitcher"], 4), "tau_batter": round(s["tau_batter"], 4),
            "qual_n": s["n_catchers_qual1500"],
            "qual_eb_runs_sd": round(s["qual_eb_runs_sd"], 2),
            "qual_eb_runs_p90_p10": round(s["qual_eb_runs_p90_p10"], 2),
            "qual_eb_runs_max": round(s["qual_eb_runs_max"], 2),
            "qual_eb_runs_min": round(s["qual_eb_runs_min"], 2),
            "half_oof_ll_gain_bps": round(s["half_oof"]["ll_gain_bps"], 2),
        })
    pd.DataFrame(summ_rows).to_csv(os.path.join(HERE, "val_framing_summary.csv"), index=False, encoding="utf-8-sig")

    # 앱용 컴팩트 JSON (2024~2026 포수별 요약 + ABS 비교 + 3-2 챌린지)
    # 24-25 대비 2026 포수별 델타 포함
    cat_records = {}
    for yr in (2024, 2025, 2026):
        sub = catchers_by_yr[yr][catchers_by_yr[yr]["n_taken"] >= 500].copy()
        recs = []
        for _, r in sub.iterrows():
            cid = int(r["catcher_id"])
            recs.append({
                "id": cid,
                "name": str(r["catcher_name"]),
                "n_taken": int(r["n_taken"]),
                "n_shadow": int(r["n_shadow"]),
                "eb_strikes": round(float(r["eb_strikes"]), 1),
                "eb_runs": round(float(r["eb_runs"]), 2),
                "eb_runs_lo90": round(float(r["eb_runs_lo90"]), 2),
                "eb_runs_hi90": round(float(r["eb_runs_hi90"]), 2),
                "eb_runs_1k": round(float(r["eb_runs_1k"]), 2),
                "raw_runs": round(float(r["raw_runs"]), 2),
                "raw_runs_1k": round(float(r["raw_runs_1k"]), 2),
                "pre_runs_1k": round(float(p2425_map[cid]), 2) if cid in p2425_map else None,
            })
        cat_records[str(yr)] = recs

    app_payload = {
        "seasons": {str(yr): summaries[yr] for yr in (2024, 2025, 2026)},
        "headline_changes_pct": {
            "tau_catcher": round(tau_chg, 1),
            "tau_game": round(game_chg, 1),
            "qual_eb_runs_sd": round(sd_chg, 1),
        },
        "repeatability": rep_res,
        "edges": edge_summary,
        "abs_challenges": abs_res,
        "rv_by_count": {f"{b}-{s}": round(float(rv_diff[(b, s)]), 4) for b in range(4) for s in range(3)},
        "catchers": cat_records,
    }
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", "framing_abs.json"), "w", encoding="utf-8") as f:
        json.dump(app_payload, f, ensure_ascii=False, indent=2)

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    log(f"\n총 소요 시간: {time.time() - t_all:.1f}초")
    with open(os.path.join(HERE, "results", "framing_abs_2026.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
