"""
사례 14: 타구 품질 · 스프레이 각도 보정 기대타구(sxwOBA) · 시프트 금지 이후 내야 수비 포지셔닝 검증
(2024+2025 학습 → 2026 완전 블라인드 검증)

1) MLB 공식 xwOBA의 맹점 검증 — 스프레이 각도(pull_angle) & 구장 보정 sxwOBA / pxwOBA:
   - 공식 xwOBA는 타구 속도(EV) + 발사각(LA)만 쓰고 타구 방향(좌/우타 보정 스프레이 각도)을 무시한다.
   - 2024+2025(약 24.4만 타구)로 EV+LA 기준선, sxwOBA(EV+LA+스프레이), pxwOBA(EV+LA+스프레이+구장)를 학습하고
     2026 완전 블라인드(약 12.3만 타구)에서 타구 유형별(땅볼·라인드라이브·뜬공) RMSE/R²를 정면 대조한다.
2) 타자 "운 vs 실력" 분리 및 2026 블라인드 타자 성적 예측 (규정 타자 250명+):
   - 흔히 "운"이라 부르는 (실제 wOBAcon − 공식 xwOBAcon) 잔차가 실제로 해마다 재현되는 스프레이 실력인지 검증.
   - sxwOBA로 보정했을 때 잔차 재현성이 얼마나 줄어들고, 2026 실제 wOBAcon 예측 상관이 공식 xwOBA 대비
     실제로 유의하게 향상되는지 쌍체 부트스트랩 95% CI로 검증한다.
3) 시프트 금지 이후 내야 수비 포지셔닝(Standard vs Infield shade vs Strategic) 트레이드오프 검증:
   - "당겨치는 타자에게만 셰이드를 거는 선택 편향"을 차단하기 위해
     (a) Standard 전용 땅볼 기대타율 모델 잔차와 (b) 타자 내 고정효과(batter FE + EV·LA·각도 통제)로
     당겨친 땅볼(Pull GB)에서의 억제 이득 vs 밀어친 땅볼(Oppo GB)에서의 대가를 2024+2025와 2026에서 각각 측정한다.

실행:
  python build_batted_ball.py
"""
import json
import os
import sys
import time
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

FILES = {
    2024: "statcast_2024-04-01_2024-09-30.csv",
    2025: "statcast_2025-03-27_2025-09-28.csv",
    2026: "statcast_2026-03-25_2026-09-27.csv",
}

USECOLS = [
    "game_type", "game_pk", "batter", "stand", "home_team",
    "type", "bb_type", "events",
    "launch_speed", "launch_angle", "hc_x", "hc_y", "hit_distance_sc",
    "if_fielding_alignment", "of_fielding_alignment",
    "estimated_woba_using_speedangle", "estimated_ba_using_speedangle",
    "woba_value", "babip_value", "delta_run_exp",
]

EVLA_F = ["launch_speed", "launch_angle", "stand_r"]
SPRAY_F = [
    "launch_speed", "launch_angle", "stand_r",
    "pull_angle", "spray_deg", "abs_spray",
    "ev_x_pull", "la_x_pull",
]
PARK_F = SPRAY_F + ["park_code"]

BB_KO = {"ground_ball": "땅볼", "line_drive": "라인드라이브", "fly_ball": "뜬공", "popup": "팝업"}


def find_data_root():
    for cand in [os.path.dirname(HERE), HERE]:
        if os.path.exists(os.path.join(cand, FILES[2026])):
            return cand
    raise FileNotFoundError("Statcast CSV 파일을 찾을 수 없습니다.")


def fetch_batter_names(batter_ids, cache_path, log=print):
    names = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            names = json.load(f)
    missing = sorted({int(b) for b in batter_ids if str(int(b)) not in names})
    if missing:
        log(f"MLB Stats API에서 타자 이름 {len(missing)}명 조회 중...")
        for i in range(0, len(missing), 100):
            chunk = missing[i:i + 100]
            url = "https://statsapi.mlb.com/api/v1/people?personIds=" + ",".join(map(str, chunk))
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "BaseballAI-Research/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                for p in payload.get("people", []):
                    names[str(int(p["id"]))] = p.get("fullName", f"Batter {p['id']}")
            except Exception as e:
                log(f"  [경고] 타자 이름 조회 일부 실패 ({e}) — ID 폴백 유지")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(names, f, ensure_ascii=False, indent=2, sort_keys=True)
    return {int(k): v for k, v in names.items()}


def load_bip(data_root, year, park_map=None):
    raw = pd.read_csv(os.path.join(data_root, FILES[year]), usecols=USECOLS, low_memory=False)
    df = raw[(raw["game_type"] == "R") & (raw["type"] == "X")].copy()
    req = [
        "batter", "stand", "home_team", "launch_speed", "launch_angle",
        "hc_x", "hc_y", "estimated_woba_using_speedangle", "woba_value",
    ]
    df = df.dropna(subset=req).copy()
    df["batter"] = df["batter"].astype(np.int64)
    df["season"] = year
    df["stand_r"] = (df["stand"] == "R").astype(np.int8)

    # 홈플레이트 (125.42, 198.27) 기준 스프레이 각도 (-45° LF ~ +45° RF) → 타석 기준 당겨치기(+)/밀어치기(-)
    spray = np.degrees(np.arctan2(df["hc_x"].to_numpy(float) - 125.42, 198.27 - df["hc_y"].to_numpy(float)))
    spray = np.clip(spray, -55.0, 55.0)
    pull = np.where(df["stand"].to_numpy() == "R", -spray, spray)
    df["spray_deg"] = spray
    df["pull_angle"] = pull
    df["abs_spray"] = np.abs(spray)
    df["ev_x_pull"] = df["launch_speed"].to_numpy(float) * pull / 100.0
    df["la_x_pull"] = df["launch_angle"].to_numpy(float) * pull / 100.0
    df["is_hit"] = df["events"].isin(["single", "double", "triple", "home_run"]).astype(np.int8)
    df["is_hr"] = (df["events"] == "home_run").astype(np.int8)
    df["is_pull_air"] = ((pull > 15.0) & df["launch_angle"].between(10.0, 42.0)).astype(np.int8)

    if park_map is None:
        parks = sorted(df["home_team"].dropna().unique().tolist())
        park_map = {t: i for i, t in enumerate(parks)}
    df["park_code"] = df["home_team"].map(park_map).fillna(-1).astype(int)
    return df, park_map


def make_reg(n_est=350, leaves=31):
    return lgb.LGBMRegressor(
        n_estimators=n_est,
        learning_rate=0.05,
        num_leaves=leaves,
        min_child_samples=120,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def make_clf(n_est=250, leaves=31):
    return lgb.LGBMClassifier(
        n_estimators=n_est,
        learning_rate=0.05,
        num_leaves=leaves,
        min_child_samples=120,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def boot_corr(x, y, B=2000, seed=42):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    r = float(np.corrcoef(x, y)[0, 1]) if n >= 3 else np.nan
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(B):
        ix = rng.integers(0, n, size=n)
        xi, yi = x[ix], y[ix]
        if np.std(xi) > 0 and np.std(yi) > 0:
            rs.append(np.corrcoef(xi, yi)[0, 1])
    return {"n": int(n), "r": r, "lo": float(np.percentile(rs, 2.5)), "hi": float(np.percentile(rs, 97.5))}


def boot_corr_diff(x1, x2, y, B=2000, seed=42):
    x1, x2, y = np.asarray(x1, float), np.asarray(x2, float), np.asarray(y, float)
    m = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(y)
    x1, x2, y = x1[m], x2[m], y[m]
    n = len(y)
    d0 = float(np.corrcoef(x1, y)[0, 1] - np.corrcoef(x2, y)[0, 1])
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(B):
        ix = rng.integers(0, n, size=n)
        ds.append(np.corrcoef(x1[ix], y[ix])[0, 1] - np.corrcoef(x2[ix], y[ix])[0, 1])
    return {"diff": d0, "lo": float(np.percentile(ds, 2.5)), "hi": float(np.percentile(ds, 97.5))}


def boot_rmse_diff(y, p1, p2, B=400, seed=42):
    """p1이 p2보다 RMSE가 얼마나 낮은지(p1 - p2, 음수=p1 우수) 95% CI"""
    y, p1, p2 = np.asarray(y, float), np.asarray(p1, float), np.asarray(p2, float)
    e1, e2 = (y - p1) ** 2, (y - p2) ** 2
    d0 = float(np.sqrt(e1.mean()) - np.sqrt(e2.mean()))
    rng = np.random.default_rng(seed)
    n = len(y)
    ds = []
    for _ in range(B):
        ix = rng.integers(0, n, size=n)
        ds.append(np.sqrt(e1[ix].mean()) - np.sqrt(e2[ix].mean()))
    return {"diff": d0, "lo": float(np.percentile(ds, 2.5)), "hi": float(np.percentile(ds, 97.5))}


def within_batter_positioning(gb_df, p_std_hit, p_std_woba, label_yr, log=print):
    """내야 수비 배치(Standard vs Infield shade vs Strategic)의 선택 편향 통제 효과 검증"""
    keep = gb_df["if_fielding_alignment"].isin(["Standard", "Infield shade", "Strategic"]).to_numpy()
    df = gb_df.loc[keep].copy()
    df["hit_vs_std"] = df["is_hit"].to_numpy(float) - np.asarray(p_std_hit, float)[keep]
    df["woba_vs_std"] = df["woba_value"].to_numpy(float) - np.asarray(p_std_woba, float)[keep]
    df["dir_zone"] = np.where(
        df["pull_angle"] > 12.0, "당겨친 땅볼 (Pull >12°)",
        np.where(df["pull_angle"] < -12.0, "밀어친 땅볼 (Oppo <-12°)", "중앙 땅볼 (-12°~+12°)"),
    )

    # 1) 방향 × 배치별 기대 대비 잔차 (Standard 기대타율/기대wOBA 통제)
    zone_rows = []
    for dz in ["당겨친 땅볼 (Pull >12°)", "중앙 땅볼 (-12°~+12°)", "밀어친 땅볼 (Oppo <-12°)"]:
        sub_z = df[df["dir_zone"] == dz]
        for al in ["Standard", "Infield shade", "Strategic"]:
            g = sub_z[sub_z["if_fielding_alignment"] == al]
            n = len(g)
            hm = float(g["hit_vs_std"].mean()) if n else np.nan
            hse = float(g["hit_vs_std"].std() / np.sqrt(n)) if n > 1 else np.nan
            wm = float(g["woba_vs_std"].mean()) if n else np.nan
            wse = float(g["woba_vs_std"].std() / np.sqrt(n)) if n > 1 else np.nan
            zone_rows.append({
                "period": label_yr,
                "direction": dz,
                "alignment": al,
                "n": int(n),
                "raw_babip": round(float(g["is_hit"].mean()), 3) if n else np.nan,
                "babip_vs_std": round(hm, 4) if pd.notna(hm) else np.nan,
                "babip_ci": round(1.96 * hse, 4) if pd.notna(hse) else np.nan,
                "woba_vs_std": round(wm, 4) if pd.notna(wm) else np.nan,
                "woba_ci": round(1.96 * wse, 4) if pd.notna(wse) else np.nan,
            })

    # 2) 타자 내 고정효과(within-batter demeaning) OLS — 같은 타자의 같은 품질 땅볼에서 배치 효과 직접 추정
    fe_rows = []
    for dz_key, mask_dz in [
        ("전체 땅볼 (순효과)", np.ones(len(df), dtype=bool)),
        ("당겨친 땅볼 (Pull >12°)", df["pull_angle"].to_numpy() > 12.0),
        ("중앙 땅볼 (-12°~+12°)", df["pull_angle"].between(-12.0, 12.0).to_numpy()),
        ("밀어친 땅볼 (Oppo <-12°)", df["pull_angle"].to_numpy() < -12.0),
    ]:
        sub = df[mask_dz].copy()
        # 최소 20땅볼 이상 타자만 (타자 내 변동 확보)
        cnts = sub["batter"].value_counts()
        sub = sub[sub["batter"].isin(cnts[cnts >= 20].index)].copy()
        sub["is_shade"] = (sub["if_fielding_alignment"] == "Infield shade").astype(float)
        sub["is_strat"] = (sub["if_fielding_alignment"] == "Strategic").astype(float)
        feat_c = ["is_shade", "is_strat"]
        # 타자별 평균 제거 (within-batter FE) — 종속변수는 이미 EV/LA/각도 통제된 hit_vs_std, woba_vs_std!
        X = sub[feat_c].to_numpy(float)
        yh = sub["hit_vs_std"].to_numpy(float)
        yw = sub["woba_vs_std"].to_numpy(float)
        b_codes = sub["batter"].to_numpy()
        ub, inv = np.unique(b_codes, return_inverse=True)
        bcnt = np.bincount(inv).astype(float)
        Xd = X - np.column_stack([np.bincount(inv, X[:, j]) / bcnt for j in range(X.shape[1])])[inv]
        yhd = yh - (np.bincount(inv, yh) / bcnt)[inv]
        ywd = yw - (np.bincount(inv, yw) / bcnt)[inv]

        bh = np.linalg.lstsq(Xd, yhd, rcond=None)[0]
        bw = np.linalg.lstsq(Xd, ywd, rcond=None)[0]
        # 타자 클러스터 부트스트랩 95% CI (250회)
        rng = np.random.default_rng(42)
        n_b = len(ub)
        # 타자별 X'X와 X'y 미리 계산해서 초고속 클러스터 부트스트랩!
        xtx = np.zeros((n_b, 2, 2))
        xty_h = np.zeros((n_b, 2))
        xty_w = np.zeros((n_b, 2))
        for j in range(2):
            xty_h[:, j] = np.bincount(inv, Xd[:, j] * yhd, minlength=n_b)
            xty_w[:, j] = np.bincount(inv, Xd[:, j] * ywd, minlength=n_b)
            for k in range(2):
                xtx[:, j, k] = np.bincount(inv, Xd[:, j] * Xd[:, k], minlength=n_b)
        bhs, bws = [], []
        for _ in range(300):
            ix = rng.integers(0, n_b, size=n_b)
            M = xtx[ix].sum(axis=0)
            if np.linalg.cond(M) < 1e8:
                bhs.append(np.linalg.solve(M, xty_h[ix].sum(axis=0)))
                bws.append(np.linalg.solve(M, xty_w[ix].sum(axis=0)))
        bhs = np.array(bhs)
        bws = np.array(bws)
        fe_rows.append({
            "period": label_yr,
            "direction": dz_key,
            "n_gb": int(len(sub)),
            "n_batters": int(n_b),
            "shade_babip_pts": round(float(bh[0] * 1000.0), 1),
            "shade_babip_lo": round(float(np.percentile(bhs[:, 0], 2.5) * 1000.0), 1),
            "shade_babip_hi": round(float(np.percentile(bhs[:, 0], 97.5) * 1000.0), 1),
            "strat_babip_pts": round(float(bh[1] * 1000.0), 1),
            "strat_babip_lo": round(float(np.percentile(bhs[:, 1], 2.5) * 1000.0), 1),
            "strat_babip_hi": round(float(np.percentile(bhs[:, 1], 97.5) * 1000.0), 1),
            "shade_woba_pts": round(float(bw[0] * 1000.0), 1),
            "strat_woba_pts": round(float(bw[1] * 1000.0), 1),
        })
    return zone_rows, fe_rows


def main():
    t0 = time.time()
    data_root = find_data_root()
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    log("=== Baseball_AI 사례 14: 타구 품질 · 스프레이 보정 sxwOBA · 시프트 금지 이후 수비 포지셔닝 (2024+2025 → 2026) ===")

    d24, park_map = load_bip(data_root, 2024)
    d25, _ = load_bip(data_root, 2025, park_map)
    d26, _ = load_bip(data_root, 2026, park_map)
    d_tr = pd.concat([d24, d25], ignore_index=True)
    del d24, d25

    all_bids = set(d_tr["batter"].unique().tolist()) | set(d26["batter"].unique().tolist())
    names = fetch_batter_names(all_bids, os.path.join(HERE, "data", "batter_names.json"), log=log)
    log(f"학습(2024+2025): {len(d_tr):,}타구 | 검증(2026 블라인드): {len(d26):,}타구 | 타자 이름 {len(names)}명")

    # 1) EV+LA vs sxwOBA(스프레이) vs pxwOBA(스프레이+구장) 학습 (2024+2025) → 2026 블라인드 평가
    log("\n" + "=" * 78)
    log("[1] 2026 블라인드 타구 단위 정확도 비교 — 공식 xwOBA vs sxwOBA(스프레이) vs pxwOBA(스프레이+구장)")
    log("=" * 78)
    y_tr = d_tr["woba_value"].to_numpy(float)
    y_26 = d26["woba_value"].to_numpy(float)

    m_evla = make_reg().fit(d_tr[EVLA_F], y_tr)
    m_spray = make_reg(n_est=400).fit(d_tr[SPRAY_F], y_tr)
    m_park = make_reg(n_est=400).fit(d_tr[PARK_F], y_tr, categorical_feature=["park_code"])

    # 학습 데이터에서도 2-fold 경기 단위 OOF로 sxwOBA/pxwOBA 생성 → 24~25 타자 지표에 과적합 누수 원천 차단!
    fold = (d_tr["game_pk"].to_numpy() % 2)
    oof_evla = np.zeros(len(d_tr))
    oof_spray = np.zeros(len(d_tr))
    oof_park = np.zeros(len(d_tr))
    for k in (0, 1):
        tr_k, te_k = fold != k, fold == k
        oof_evla[te_k] = np.clip(make_reg().fit(d_tr.loc[tr_k, EVLA_F], y_tr[tr_k]).predict(d_tr.loc[te_k, EVLA_F]), 0.0, 2.05)
        oof_spray[te_k] = np.clip(make_reg(n_est=400).fit(d_tr.loc[tr_k, SPRAY_F], y_tr[tr_k]).predict(d_tr.loc[te_k, SPRAY_F]), 0.0, 2.05)
        oof_park[te_k] = np.clip(make_reg(n_est=400).fit(d_tr.loc[tr_k, PARK_F], y_tr[tr_k], categorical_feature=["park_code"]).predict(d_tr.loc[te_k, PARK_F]), 0.0, 2.05)

    p26_off = d26["estimated_woba_using_speedangle"].to_numpy(float)
    p26_evla = np.clip(m_evla.predict(d26[EVLA_F]), 0.0, 2.05)
    p26_spray = np.clip(m_spray.predict(d26[SPRAY_F]), 0.0, 2.05)
    p26_park = np.clip(m_park.predict(d26[PARK_F]), 0.0, 2.05)

    d_tr["evla_xw"] = oof_evla
    d_tr["sxwoba"] = oof_spray
    d_tr["pxwoba"] = oof_park
    # 뜬공 전용 스프레이 보정(air_sxwOBA): 땅볼/라인드라이브의 수비 빈틈 BABIP 운 유입 차단, LA>=18° 뜬공만 스프레이 반영
    d_tr["air_sxwoba"] = np.where(d_tr["launch_angle"].to_numpy(float) >= 18.0, oof_spray, oof_evla)
    d26["evla_xw"] = p26_evla
    d26["sxwoba"] = p26_spray
    d26["pxwoba"] = p26_park
    p26_air_spray = np.where(d26["launch_angle"].to_numpy(float) >= 18.0, p26_spray, p26_evla)
    d26["air_sxwoba"] = p26_air_spray

    bip_eval = []
    for lbl, pred in [
        ("MLB 공식 xwOBA (EV+LA)", p26_off),
        ("EV+LA 기준선 (LGBM)", p26_evla),
        ("air_sxwOBA (뜬공만 스프레이)", p26_air_spray),
        ("sxwOBA (전 타구 스프레이)", p26_spray),
        ("pxwOBA (전 타구+구장)", p26_park),
    ]:
        rmse = float(np.sqrt(mean_squared_error(y_26, pred)))
        r2 = float(r2_score(y_26, pred))
        bip_eval.append({"model": lbl, "rmse": round(rmse, 4), "r2": round(r2, 4), "bias": round(float(pred.mean() - y_26.mean()), 4)})
        log(f"  {lbl:28s} | 2026 RMSE={rmse:.4f} | R²={r2:.4f} | 편향={pred.mean() - y_26.mean():+.4f}")

    dr_sp_off = boot_rmse_diff(y_26, p26_spray, p26_off)
    dr_pk_sp = boot_rmse_diff(y_26, p26_park, p26_spray)
    log(f"  [RMSE 개선 95% CI] sxwOBA − 공식xwOBA: {dr_sp_off['diff']:+.4f} [{dr_sp_off['lo']:+.4f}, {dr_sp_off['hi']:+.4f}] | pxwOBA − sxwOBA: {dr_pk_sp['diff']:+.4f} [{dr_pk_sp['lo']:+.4f}, {dr_pk_sp['hi']:+.4f}]")

    # 타구 유형별(땅볼·라인드라이브·뜬공) R² 상승폭 확인
    bb_type_rows = []
    log("\n  -- 타구 유형별 2026 블라인드 R² (공식 xwOBA → sxwOBA → pxwOBA) --")
    for bbt in ["ground_ball", "line_drive", "fly_ball"]:
        m_t = (d26["bb_type"] == bbt).to_numpy()
        yt = y_26[m_t]
        r2_o = float(r2_score(yt, p26_off[m_t]))
        r2_e = float(r2_score(yt, p26_evla[m_t]))
        r2_s = float(r2_score(yt, p26_spray[m_t]))
        r2_p = float(r2_score(yt, p26_park[m_t]))
        bb_type_rows.append({
            "bb_type": bbt, "bb_ko": BB_KO[bbt], "n": int(m_t.sum()),
            "r2_official": round(r2_o, 4), "r2_evla": round(r2_e, 4),
            "r2_sxwoba": round(r2_s, 4), "r2_pxwoba": round(r2_p, 4),
            "gain_vs_official": round(r2_s - r2_o, 4),
        })
        log(f"    {BB_KO[bbt]:6s} (n={int(m_t.sum()):6,}): 공식 {r2_o:.4f} → EV+LA {r2_e:.4f} → sxwOBA {r2_s:.4f} ({r2_s - r2_o:+.4f}) → pxwOBA {r2_p:.4f}")

    # 2) 타자 운 vs 실력 분리 & 2026 블라인드 타자 wOBAcon 예측 정면 비교
    log("\n" + "=" * 78)
    log("[2] 타자 운 vs 스프레이 실력 분리 & 2026 실제 wOBAcon 예측 (24~25 ≥250타구 & 26 ≥200타구)")
    log("=" * 78)

    def _agg_bat(d):
        g = d.groupby("batter", as_index=False).agg(
            n_bip=("woba_value", "size"),
            wobacon=("woba_value", "mean"),
            off_xw=("estimated_woba_using_speedangle", "mean"),
            evla_xw=("evla_xw", "mean"),
            air_sxw=("air_sxwoba", "mean"),
            sxw=("sxwoba", "mean"),
            pxw=("pxwoba", "mean"),
            avg_ev=("launch_speed", "mean"),
            avg_la=("launch_angle", "mean"),
            pull_pct=("pull_angle", lambda s: (s > 15.0).mean() * 100.0),
            pull_air_pct=("is_pull_air", lambda s: s.mean() * 100.0),
            babip=("babip_value", "mean"),
        )
        g["resid_off"] = g["wobacon"] - g["off_xw"]
        g["resid_air"] = g["wobacon"] - g["air_sxw"]
        g["resid_sxw"] = g["wobacon"] - g["sxw"]
        g["resid_pxw"] = g["wobacon"] - g["pxw"]
        g["spray_bonus"] = g["sxw"] - g["off_xw"]
        g["air_spray_bonus"] = g["air_sxw"] - g["off_xw"]
        return g

    b_tr = _agg_bat(d_tr)
    b_26 = _agg_bat(d26)
    bm = b_tr.merge(b_26, on="batter", suffixes=("_tr", "_26"))
    bq = bm[(bm["n_bip_tr"] >= 250) & (bm["n_bip_26"] >= 200)].copy()
    bq["name"] = bq["batter"].map(lambda x: names.get(int(x), f"Batter {int(x)}"))
    log(f"규정 검증 타자: {len(bq)}명")

    # (a) 잔차 재현성: (wOBA - 공식 xwOBA) vs (wOBA - sxwOBA) vs (스프레이 보너스 자체!)
    res_off_rep = boot_corr(bq["resid_off_tr"], bq["resid_off_26"])
    res_air_rep = boot_corr(bq["resid_air_tr"], bq["resid_air_26"])
    res_sxw_rep = boot_corr(bq["resid_sxw_tr"], bq["resid_sxw_26"])
    res_pxw_rep = boot_corr(bq["resid_pxw_tr"], bq["resid_pxw_26"])
    bonus_rep = boot_corr(bq["spray_bonus_tr"], bq["spray_bonus_26"])
    pull_air_rep = boot_corr(bq["pull_air_pct_tr"], bq["pull_air_pct_26"])
    log("\n  -- [A] 'xwOBA 대비 초과 성적(흔히 운이라 부르는 잔차)'의 연도 간 재현성 (24~25 → 2026) --")
    log(f"    wOBA − 공식 xwOBA 잔차 재현성 : r = {res_off_rep['r']:+.3f} [{res_off_rep['lo']:+.3f}, {res_off_rep['hi']:+.3f}]  ← 공식 xwOBA가 놓친 반복 실력 포함!")
    log(f"    wOBA − air_sxwOBA 잔차 재현성: r = {res_air_rep['r']:+.3f} [{res_air_rep['lo']:+.3f}, {res_air_rep['hi']:+.3f}]  ← 뜬공 스프레이만 제거 후 잔차")
    log(f"    wOBA − sxwOBA 잔차 재현성    : r = {res_sxw_rep['r']:+.3f} [{res_sxw_rep['lo']:+.3f}, {res_sxw_rep['hi']:+.3f}]  ← 전 타구 스프레이 제거 후 잔차")
    log(f"    wOBA − pxwOBA 잔차 재현성    : r = {res_pxw_rep['r']:+.3f} [{res_pxw_rep['lo']:+.3f}, {res_pxw_rep['hi']:+.3f}]  ← 전 타구+구장 제거 후 잔차")
    log(f"    뜬공 스프레이 보너스 재현성    : r = {bonus_rep['r']:+.3f} [{bonus_rep['lo']:+.3f}, {bonus_rep['hi']:+.3f}]  | 당겨친 뜬공% 재현성 r = {pull_air_rep['r']:+.3f}")

    # (b) 2026 실제 wOBAcon 예측력 정면 비교
    log("\n  -- [B] 2026 실제 타자 wOBAcon 예측력 정면 비교 (24~25 지표 → 2026 실제 wOBAcon) --")
    fc_bat = []
    for lbl, col in [
        ("24~25 실제 wOBAcon", "wobacon_tr"),
        ("24~25 공식 xwOBAcon", "off_xw_tr"),
        ("24~25 EV+LA 기준선", "evla_xw_tr"),
        ("24~25 air_sxwOBAcon (뜬공 스프레이)", "air_sxw_tr"),
        ("24~25 sxwOBAcon (전 타구 스프레이)", "sxw_tr"),
        ("24~25 pxwOBAcon (전 타구+구장)", "pxw_tr"),
    ]:
        st = boot_corr(bq[col], bq["wobacon_26"])
        rmse_b = float(np.sqrt(mean_squared_error(bq["wobacon_26"], bq[col])))
        fc_bat.append({
            "predictor": lbl, "col": col, "r": round(st["r"], 3),
            "r_lo": round(st["lo"], 3), "r_hi": round(st["hi"], 3),
            "rmse_pts": round(rmse_b * 1000.0, 1),
        })
        log(f"    {lbl:34s}: r = {st['r']:+.3f} [{st['lo']:+.3f}, {st['hi']:+.3f}] | RMSE = {rmse_b*1000:.1f} pts")

    diff_air_off = boot_corr_diff(bq["air_sxw_tr"], bq["off_xw_tr"], bq["wobacon_26"])
    diff_sxw_off = boot_corr_diff(bq["sxw_tr"], bq["off_xw_tr"], bq["wobacon_26"])
    diff_sxw_woba = boot_corr_diff(bq["sxw_tr"], bq["wobacon_tr"], bq["wobacon_26"])
    diff_pxw_sxw = boot_corr_diff(bq["pxw_tr"], bq["sxw_tr"], bq["wobacon_26"])
    log(
        f"  [쌍체 부트스트랩 95% CI] air_sxwOBA vs 공식xwOBA Δr={diff_air_off['diff']:+.3f} [{diff_air_off['lo']:+.3f}, {diff_air_off['hi']:+.3f}] | "
        f"sxwOBA vs 공식xwOBA Δr={diff_sxw_off['diff']:+.3f} [{diff_sxw_off['lo']:+.3f}, {diff_sxw_off['hi']:+.3f}] | "
        f"pxwOBA vs sxwOBA Δr={diff_pxw_sxw['diff']:+.3f} [{diff_pxw_sxw['lo']:+.3f}, {diff_pxw_sxw['hi']:+.3f}]"
    )

    # 3) 시프트 금지 이후 내야 수비 포지셔닝(Standard vs Infield shade vs Strategic) 트레이드오프
    log("\n" + "=" * 78)
    log("[3] 시프트 금지 이후 내야 수비 배치(Standard vs Infield shade vs Strategic) 실전 효과 & 트레이드오프")
    log("=" * 78)
    gb_tr = d_tr[d_tr["bb_type"] == "ground_ball"].copy()
    gb_26 = d26[d26["bb_type"] == "ground_ball"].copy()
    gb_std_tr = gb_tr[gb_tr["if_fielding_alignment"] == "Standard"]
    m_gb_hit = make_clf().fit(gb_std_tr[SPRAY_F], gb_std_tr["is_hit"])
    m_gb_woba = make_reg(n_est=250).fit(gb_std_tr[SPRAY_F], gb_std_tr["woba_value"])

    # 2024+2025 Standard 타구 평가 시 과적합 방지를 위해 2-fold OOF 사용
    p_hit_tr = m_gb_hit.predict_proba(gb_tr[SPRAY_F])[:, 1]
    p_woba_tr = m_gb_woba.predict(gb_tr[SPRAY_F])
    gb_f = (gb_tr["game_pk"].to_numpy() % 2)
    for k in (0, 1):
        tr_s = (gb_f != k) & (gb_tr["if_fielding_alignment"].to_numpy() == "Standard")
        te_m = gb_f == k
        p_hit_tr[te_m] = make_clf().fit(gb_tr.loc[tr_s, SPRAY_F], gb_tr.loc[tr_s, "is_hit"]).predict_proba(gb_tr.loc[te_m, SPRAY_F])[:, 1]
        p_woba_tr[te_m] = make_reg(n_est=250).fit(gb_tr.loc[tr_s, SPRAY_F], gb_tr.loc[tr_s, "woba_value"]).predict(gb_tr.loc[te_m, SPRAY_F])

    p_hit_26 = m_gb_hit.predict_proba(gb_26[SPRAY_F])[:, 1]
    p_woba_26 = m_gb_woba.predict(gb_26[SPRAY_F])

    z_tr, fe_tr = within_batter_positioning(gb_tr, p_hit_tr, p_woba_tr, "2024+2025", log=log)
    z_26, fe_26 = within_batter_positioning(gb_26, p_hit_26, p_woba_26, "2026 블라인드", log=log)

    log("  [타자 내 고정효과(within-batter FE + EV·LA·스프레이 통제) 내야 배치 효과 — BABIP pts (음수=수비 이득)]")
    for row_fe in fe_tr + fe_26:
        log(
            f"    [{row_fe['period']:9s}] {row_fe['direction']:24s} (n={row_fe['n_gb']:6,}) | "
            f"Infield shade: {row_fe['shade_babip_pts']:+5.1f} [{row_fe['shade_babip_lo']:+5.1f}, {row_fe['shade_babip_hi']:+5.1f}] pts "
            f"(wOBA {row_fe['shade_woba_pts']:+5.1f}) | "
            f"Strategic: {row_fe['strat_babip_pts']:+5.1f} [{row_fe['strat_babip_lo']:+5.1f}, {row_fe['strat_babip_hi']:+5.1f}] pts "
            f"(wOBA {row_fe['strat_woba_pts']:+5.1f})"
        )

    # 4) 2026 스프레이 보너스(sxwOBA − 공식 xwOBA) 최대 수혜/손해 타자 Top 10 (≥200타구)
    b26_q = b_26[b_26["n_bip"] >= 200].copy()
    b26_q["name"] = b26_q["batter"].map(lambda x: names.get(int(x), f"Batter {int(x)}"))
    b26_q["spray_bonus_pts"] = (b26_q["spray_bonus"] * 1000.0).round(1)
    b26_q = b26_q.sort_values("spray_bonus", ascending=False).reset_index(drop=True)

    log("\n" + "=" * 78)
    log("[4] 2026 스프레이 보너스(sxwOBA − 공식 xwOBA) 상위 10명 & 하위 5명 (≥200타구)")
    log("=" * 78)
    for tag, sub in [("Top 10 (공식 xwOBA가 과소평가한 당겨치기·스프레이 강자)", b26_q.head(10)),
                     ("Bottom 5 (공식 xwOBA가 과대평가한 중견/불리 스프레이)", b26_q.tail(5))]:
        log(f"  -- {tag} --")
        for _, r in sub.iterrows():
            log(
                f"    {r['name']:22s} | 타구 {int(r['n_bip']):3d} | 공식xw {r['off_xw']:.3f} → sxwOBA {r['sxw']:.3f} "
                f"(보너스 {r['spray_bonus']*1000:+5.1f}pts) | 실제wOBA {r['wobacon']:.3f} | "
                f"Pull {r['pull_pct']:4.1f}% · Pull-Air {r['pull_air_pct']:4.1f}%"
            )

    # 5) CSV · TXT · 앱용 JSON 저장
    b26_q.to_csv(os.path.join(HERE, "val_batted_ball_batters_2026.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(fc_bat).to_csv(os.path.join(HERE, "val_batted_ball_forecast.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(fe_tr + fe_26).to_csv(os.path.join(HERE, "val_batted_ball_defense_fe.csv"), index=False, encoding="utf-8-sig")

    b_tr_map = b_tr.set_index("batter")[["sxw", "off_xw", "spray_bonus", "wobacon"]].to_dict(orient="index")
    app_batters = []
    for _, r in b26_q.iterrows():
        bid = int(r["batter"])
        prev = b_tr_map.get(bid)
        app_batters.append({
            "id": bid,
            "name": str(r["name"]),
            "n_bip": int(r["n_bip"]),
            "wobacon_2026": round(float(r["wobacon"]), 3),
            "off_xw_2026": round(float(r["off_xw"]), 3),
            "air_sxw_2026": round(float(r["air_sxw"]), 3),
            "sxw_2026": round(float(r["sxw"]), 3),
            "pxw_2026": round(float(r["pxw"]), 3),
            "spray_bonus_pts": round(float(r["spray_bonus"] * 1000.0), 1),
            "luck_off_pts": round(float(r["resid_off"] * 1000.0), 1),
            "luck_air_pts": round(float(r["resid_air"] * 1000.0), 1),
            "luck_sxw_pts": round(float(r["resid_sxw"] * 1000.0), 1),
            "avg_ev_mph": round(float(r["avg_ev"]), 1),
            "avg_la": round(float(r["avg_la"]), 1),
            "pull_pct": round(float(r["pull_pct"]), 1),
            "pull_air_pct": round(float(r["pull_air_pct"]), 1),
            "pre_spray_bonus_pts": round(float(prev["spray_bonus"] * 1000.0), 1) if prev else None,
        })

    payload = {
        "counts": {
            "train_bip": int(len(d_tr)),
            "test_bip_2026": int(len(d26)),
            "qual_batters_forecast": int(len(bq)),
            "qual_batters_2026": int(len(b26_q)),
        },
        "bip_eval_2026": bip_eval,
        "rmse_diffs": {"sxw_vs_official": dr_sp_off, "pxw_vs_sxw": dr_pk_sp},
        "by_bb_type_2026": bb_type_rows,
        "residual_repeatability": {
            "official": res_off_rep,
            "air_sxwoba": res_air_rep,
            "sxwoba": res_sxw_rep,
            "pxwoba": res_pxw_rep,
            "spray_bonus": bonus_rep,
            "pull_air_pct": pull_air_rep,
        },
        "forecast_2026": fc_bat,
        "paired_diffs": {
            "air_vs_official": diff_air_off,
            "sxw_vs_official": diff_sxw_off,
            "sxw_vs_actual_woba": diff_sxw_woba,
            "pxw_vs_sxw": diff_pxw_sxw,
        },
        "infield_positioning_fe": fe_tr + fe_26,
        "infield_positioning_zones": z_tr + z_26,
        "batters_2026": app_batters,
    }
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", "batted_ball_spray.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    log(f"\n총 소요 시간: {time.time() - t0:.1f}초")
    with open(os.path.join(HERE, "results", "batted_ball_2026.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
