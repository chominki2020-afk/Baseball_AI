"""
사례 13: 3D 투구 터널링(Pitch Tunneling) · 팔 각도(arm_angle) · Stuff+ / Location+ / Pitching+ 분해
(2024+2025 학습 → 2026 완전 블라인드 검증)

1) 3D 궤적 물리 엔진:
   - Statcast 3D 운동방정식(y0=50ft 기준 vx0/vy0/vz0, ax/ay/az)으로
     타자 스윙 결정 시점(홈플레이트 전방 y=23.8ft, 약 150ms 전)의 3D 좌표(x_tun, z_tun)를 계산
   - 동일 타석 연속 투구(pitch_number = prev + 1) 약 158만 쌍에서
     릴리스 거리(release_dist_in), 터널 거리(tunnel_dist_in), 홈플레이트 거리(plate_dist_in),
     터널 이후 후반 분리량(post_break_in) 산출 (물리 역산 정합 오차 자체 검증 포함)
2) 맥락 중립 기대실점(rv_cn) 기반 Stuff+ / Location+ / Pitching+ (2024+2025 학습):
   - Stuff+: 순수 물리 구위 + arm_angle + 팔 각도 대비 상대 수직/수평 무브(arm_angle residual)
     → arm_angle 제외 기준선 대비 2026 블라인드 기여도 대조(ablation)
   - Location+: 사례 10의 2026 ABS 존 좌표 정합 적용 후 코스·카운트·좌우만으로 순수 제구 가치 추정
   - Pitching+: 구위 + 코스 통합
3) 3D 터널링 통설 엄격 검증 (2026 블라인드):
   - 이종 구종 연속 투구(예: 직구→변화구)에서 Stuff+·Location+·카운트·구종을 통제한 뒤에도
     터널 거리 축소·후반 분리 확대가 실제 헛스윙률·실점(rv_cn)을 추가로 개선하는지 검증
   - 투수별 터널링 지표의 연도 간 재현성(24~25→26) 및 Stuff+/Location+ 대비 2026 실전 예측 추가 기여 검증
4) 2026 블라인드 투수 성적 예측 정면 비교 (24~25 → 26 규정 투수):
   - 과거 ERA·FIP·xwOBA vs Stuff+·Location+·Pitching+·Tunneling 의 2026 실제 FIP·xwOBA·K-BB%·헛스윙률 예측력(95% CI)

실행:
  python build_tunneling.py
"""
import json
import os
import sys
import time
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

FILES = {
    2024: "statcast_2024-04-01_2024-09-30.csv",
    2025: "statcast_2025-03-27_2025-09-28.csv",
    2026: "statcast_2026-03-25_2026-09-27.csv",
}

USECOLS = [
    "game_type", "game_pk", "at_bat_number", "pitch_number",
    "pitcher", "batter", "player_name", "stand", "p_throws", "pitch_type",
    "description", "events", "type",
    "release_speed", "release_spin_rate", "spin_axis",
    "release_pos_x", "release_pos_y", "release_pos_z", "release_extension", "arm_angle",
    "vx0", "vy0", "vz0", "ax", "ay", "az", "pfx_x", "pfx_z",
    "plate_x", "plate_z", "sz_top", "sz_bot",
    "balls", "strikes",
    "delta_run_exp", "estimated_woba_using_speedangle", "woba_value", "woba_denom",
]

FASTBALLS = {"FF", "SI", "FC", "FA"}
BREAKINGS = {"SL", "CU", "KC", "ST", "SV", "CS", "KN"}
SWING_DESCS = {
    "foul", "hit_into_play", "swinging_strike", "swinging_strike_blocked",
    "foul_tip", "missed_bunt", "foul_bunt", "bunt_foul_tip",
}
WHIFF_DESCS = {"swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt"}

STUFF_NO_ARM = [
    "release_speed", "release_spin_rate", "release_extension",
    "rel_x_arm", "release_pos_z", "ivb_in", "hb_arm_in",
    "velo_diff_fb", "ivb_diff_fb", "hb_diff_fb",
    "pitch_grp", "same_hand",
]
STUFF_WITH_ARM = STUFF_NO_ARM + ["arm_angle", "ivb_vs_arm", "hb_vs_arm"]
LOC_F = [
    "x_inside", "abs_x", "z_norm_adj", "dist_top_adj", "dist_bot_adj",
    "balls", "strikes", "pitch_grp", "same_hand",
]
PITCHING_F = list(dict.fromkeys(STUFF_WITH_ARM + LOC_F))
TUN_F = ["tunnel_dist_in", "post_break_in", "release_dist_in", "plate_dist_in", "diff_pitch", "prev_grp"]
PITCHING_TUN_F = list(dict.fromkeys(PITCHING_F + TUN_F))


def find_data_root():
    for cand in [os.path.dirname(HERE), HERE]:
        if os.path.exists(os.path.join(cand, FILES[2026])):
            return cand
    raise FileNotFoundError("Statcast CSV 파일을 찾을 수 없습니다.")


def fetch_pitcher_names(df_all, cache_path, log=print):
    """player_name('Last, First' → 'First Last') 기본 매핑 + 누락 시 MLB API 보완"""
    names = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            names = json.load(f)
    # Statcast player_name은 투수 이름('Skenes, Paul' 형식)
    pm = df_all.dropna(subset=["pitcher", "player_name"]).drop_duplicates("pitcher")[["pitcher", "player_name"]]
    for pid, pn in zip(pm["pitcher"].astype(int), pm["player_name"].astype(str)):
        k = str(pid)
        if k not in names or not names[k]:
            if "," in pn:
                last, first = [x.strip() for x in pn.split(",", 1)]
                names[k] = f"{first} {last}"
            else:
                names[k] = pn.strip()
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(names, f, ensure_ascii=False, indent=2, sort_keys=True)
    return {int(k): v for k, v in names.items()}


def compute_3d_tunnel(df):
    """Statcast 3D 궤적 방정식(y0=50ft)으로 y=23.8ft 터널 좌표 및 연속 투구 터널링 지표 계산"""
    y0 = 50.0
    y_plate = 1.417
    y_tun = 23.8

    vy0 = df["vy0"].to_numpy(np.float64)
    ay = df["ay"].to_numpy(np.float64)
    vx0 = df["vx0"].to_numpy(np.float64)
    ax = df["ax"].to_numpy(np.float64)
    vz0 = df["vz0"].to_numpy(np.float64)
    az = df["az"].to_numpy(np.float64)

    def _time_to_y(y_tgt):
        disc = np.maximum(vy0 ** 2 - 2.0 * ay * (y0 - y_tgt), 1e-6)
        # ay가 0에 가까울 때도 안전
        return np.where(np.abs(ay) > 1e-4, (-vy0 - np.sqrt(disc)) / ay, (y_tgt - y0) / np.minimum(vy0, -1.0))

    t_plate = _time_to_y(y_plate)
    t_tun = _time_to_y(y_tun)

    # plate_x, plate_z를 정확히 앵커링하여 y0=50ft 기준 (x0, z0) 역산
    x0 = df["plate_x"].to_numpy(np.float64) - vx0 * t_plate - 0.5 * ax * (t_plate ** 2)
    z0 = df["plate_z"].to_numpy(np.float64) - vz0 * t_plate - 0.5 * az * (t_plate ** 2)

    # 물리 정합 자가 검증: release_pos_y로 역산했을 때 release_pos_x/z와 일치하는지 확인
    t_rel = _time_to_y(df["release_pos_y"].to_numpy(np.float64))
    rx_hat = x0 + vx0 * t_rel + 0.5 * ax * (t_rel ** 2)
    rz_hat = z0 + vz0 * t_rel + 0.5 * az * (t_rel ** 2)
    rel_err_in = np.sqrt((rx_hat - df["release_pos_x"].to_numpy(np.float64)) ** 2 +
                         (rz_hat - df["release_pos_z"].to_numpy(np.float64)) ** 2) * 12.0

    x_tun = x0 + vx0 * t_tun + 0.5 * ax * (t_tun ** 2)
    z_tun = z0 + vz0 * t_tun + 0.5 * az * (t_tun ** 2)

    df["x_tun"] = x_tun
    df["z_tun"] = z_tun
    df["dx_post"] = df["plate_x"].to_numpy(np.float64) - x_tun
    df["dz_post"] = df["plate_z"].to_numpy(np.float64) - z_tun

    # 동일 타석 연속 투구 정렬 및 터널링 거리 계산
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    same_pa = (
        (df["game_pk"] == df["game_pk"].shift(1))
        & (df["at_bat_number"] == df["at_bat_number"].shift(1))
        & (df["pitcher"] == df["pitcher"].shift(1))
        & (df["pitch_number"] == df["pitch_number"].shift(1) + 1)
    )
    df["has_prev"] = same_pa.astype(np.int8)
    df["prev_type"] = np.where(same_pa, df["pitch_type"].shift(1), "")
    df["prev_grp"] = np.where(same_pa, df["pitch_grp"].shift(1), -1).astype(np.int8)
    df["diff_pitch"] = np.where(same_pa, (df["pitch_type"] != df["pitch_type"].shift(1)).astype(np.int8), 0).astype(np.int8)

    df["release_dist_in"] = np.where(
        same_pa,
        np.hypot(df["release_pos_x"] - df["release_pos_x"].shift(1),
                 df["release_pos_z"] - df["release_pos_z"].shift(1)) * 12.0,
        np.nan,
    )
    df["tunnel_dist_in"] = np.where(
        same_pa,
        np.hypot(df["x_tun"] - df["x_tun"].shift(1), df["z_tun"] - df["z_tun"].shift(1)) * 12.0,
        np.nan,
    )
    df["plate_dist_in"] = np.where(
        same_pa,
        np.hypot(df["plate_x"] - df["plate_x"].shift(1), df["plate_z"] - df["plate_z"].shift(1)) * 12.0,
        np.nan,
    )
    df["post_break_in"] = np.where(
        same_pa,
        np.hypot(df["dx_post"] - df["dx_post"].shift(1), df["dz_post"] - df["dz_post"].shift(1)) * 12.0,
        np.nan,
    )
    df["tunnel_ratio"] = np.where(same_pa, df["post_break_in"] / (df["tunnel_dist_in"] + 1.0), np.nan)
    return df, float(np.nanmedian(rel_err_in))


def load_season(data_root, year):
    raw = pd.read_csv(os.path.join(data_root, FILES[year]), usecols=USECOLS, low_memory=False)
    df = raw[raw["game_type"] == "R"].copy()
    req = [
        "pitcher", "batter", "game_pk", "at_bat_number", "pitch_number", "pitch_type",
        "release_speed", "release_spin_rate", "release_extension",
        "release_pos_x", "release_pos_y", "release_pos_z", "arm_angle",
        "vx0", "vy0", "vz0", "ax", "ay", "az", "pfx_x", "pfx_z",
        "plate_x", "plate_z", "sz_top", "sz_bot", "balls", "strikes",
    ]
    df = df.dropna(subset=req).copy()
    for c in ["pitcher", "batter", "game_pk", "at_bat_number", "pitch_number", "balls", "strikes"]:
        df[c] = df[c].astype(np.int64)
    df["season"] = year
    df["pitch_grp"] = np.where(
        df["pitch_type"].isin(FASTBALLS), 0,
        np.where(df["pitch_type"].isin(BREAKINGS), 1, 2),
    ).astype(np.int8)
    df["same_hand"] = (df["stand"] == df["p_throws"]).astype(np.int8)
    df["is_swing"] = df["description"].isin(SWING_DESCS).astype(np.int8)
    df["is_whiff"] = df["description"].isin(WHIFF_DESCS).astype(np.int8)

    # 투수 팔 방향 기준 정규화 (+ = 암사이드)
    df["rel_x_arm"] = np.where(df["p_throws"] == "R", -df["release_pos_x"], df["release_pos_x"])
    df["hb_arm_in"] = np.where(df["p_throws"] == "R", -df["pfx_x"], df["pfx_x"]) * 12.0
    df["ivb_in"] = df["pfx_z"] * 12.0
    df["x_inside"] = np.where(df["stand"] == "R", -df["plate_x"], df["plate_x"])
    df["abs_x"] = df["plate_x"].abs()

    # 투수 시즌 주력 패스트볼 대비 구속·무브먼트 차이 (같은 시즌 내 물리 특성)
    fb = df[df["pitch_type"].isin(FASTBALLS)]
    fb_agg = fb.groupby("pitcher").agg(
        fb_v=("release_speed", "mean"),
        fb_ivb=("ivb_in", "mean"),
        fb_hb=("hb_arm_in", "mean"),
    )
    lg_fb_v, lg_fb_ivb, lg_fb_hb = fb["release_speed"].mean(), fb["ivb_in"].mean(), fb["hb_arm_in"].mean()
    df["velo_diff_fb"] = df["release_speed"] - df["pitcher"].map(fb_agg["fb_v"]).fillna(lg_fb_v)
    df["ivb_diff_fb"] = df["ivb_in"] - df["pitcher"].map(fb_agg["fb_ivb"]).fillna(lg_fb_ivb)
    df["hb_diff_fb"] = df["hb_arm_in"] - df["pitcher"].map(fb_agg["fb_hb"]).fillna(lg_fb_hb)

    df, rel_err_med = compute_3d_tunnel(df)
    return df, rel_err_med


def fit_arm_angle_baselines(d_tr):
    """2024+2025 학습 데이터에서 구종 계열 × arm_angle 구간별 기대 IVB/HB 추정 (누수 없음)"""
    bins = np.arange(-10.0, 85.0, 5.0)
    b = pd.cut(d_tr["arm_angle"].clip(-10, 84.9), bins=bins, labels=False)
    tmp = pd.DataFrame({
        "pitch_grp": d_tr["pitch_grp"].to_numpy(),
        "abin": b.to_numpy(),
        "ivb": d_tr["ivb_in"].to_numpy(),
        "hb": d_tr["hb_arm_in"].to_numpy(),
    })
    g = tmp.groupby(["pitch_grp", "abin"]).agg(ivb_exp=("ivb", "mean"), hb_exp=("hb", "mean"))
    g_fb = tmp.groupby("pitch_grp").agg(ivb_exp=("ivb", "mean"), hb_exp=("hb", "mean"))
    return bins, g, g_fb


def apply_arm_angle_residuals(df, bins, g_bin, g_grp):
    ab = pd.cut(df["arm_angle"].clip(-10, 84.9), bins=bins, labels=False)
    key = pd.MultiIndex.from_arrays([df["pitch_grp"].to_numpy(), ab.to_numpy()])
    ivb_e = key.map(g_bin["ivb_exp"]).to_numpy(float, copy=True)
    hb_e = key.map(g_bin["hb_exp"]).to_numpy(float, copy=True)
    miss = np.isnan(ivb_e)
    if miss.any():
        ivb_e[miss] = df.loc[miss, "pitch_grp"].map(g_grp["ivb_exp"]).to_numpy(float)
        hb_e[miss] = df.loc[miss, "pitch_grp"].map(g_grp["hb_exp"]).to_numpy(float)
    df["ivb_vs_arm"] = df["ivb_in"].to_numpy(float) - ivb_e
    df["hb_vs_arm"] = df["hb_arm_in"].to_numpy(float) - hb_e
    return df


def align_zone_features(d_tr, d_te):
    """사례 10 방식: 2026 ABS sz_top/sz_bot을 2024~25 타자 기하학 좌표로 정합 (투구 결과 미사용)"""
    pre_z = d_tr.groupby("batter")[["sz_top", "sz_bot"]].mean()
    lg_top, lg_bot = float(d_tr["sz_top"].mean()), float(d_tr["sz_bot"].mean())

    for d, is_26 in ((d_tr, False), (d_te, True)):
        if is_26:
            # 공통 타자는 24~25 평균, 신규 타자는 26→24~25 선형 사상(공통 타자 기준)
            c26 = d.groupby("batter")[["sz_top", "sz_bot"]].mean()
            common = pre_z.join(c26, lsuffix="_pre", rsuffix="_26", how="inner")
            st_shift = float((common["sz_top_pre"] - common["sz_top_26"]).mean())
            sb_shift = float((common["sz_bot_pre"] - common["sz_bot_26"]).mean())
            sz_t = d["batter"].map(pre_z["sz_top"]).fillna(d["sz_top"] + st_shift).to_numpy(float)
            sz_b = d["batter"].map(pre_z["sz_bot"]).fillna(d["sz_bot"] + sb_shift).to_numpy(float)
        else:
            sz_t = d["sz_top"].to_numpy(float)
            sz_b = d["sz_bot"].to_numpy(float)
        sz_h = np.clip(sz_t - sz_b, 0.8, 3.0)
        pz = d["plate_z"].to_numpy(float)
        d["z_norm_adj"] = (pz - sz_b) / sz_h
        d["dist_top_adj"] = pz - sz_t
        d["dist_bot_adj"] = pz - sz_b
    return d_tr, d_te


def fit_context_neutral_rv(d_tr):
    """2024+2025 학습 데이터에서 맥락 중립 기대실점(rv_cn, 100구당 실점 단위) 가중치 추정"""
    valid = d_tr.dropna(subset=["delta_run_exp"])
    # 비인플레이 이벤트별 평균 delta_run_exp
    is_bip = valid["type"] == "X"
    is_whiff = valid["description"].isin(WHIFF_DESCS)
    is_cs = valid["description"] == "called_strike"
    is_ball = valid["description"].isin(["ball", "blocked_ball", "pitchout"])
    is_foul = valid["description"].isin(["foul", "foul_bunt", "bunt_foul_tip"])
    is_hbp = valid["description"] == "hit_by_pitch"

    w = {
        "whiff": float(valid.loc[is_whiff, "delta_run_exp"].mean()),
        "called_strike": float(valid.loc[is_cs, "delta_run_exp"].mean()),
        "ball": float(valid.loc[is_ball, "delta_run_exp"].mean()),
        "foul": float(valid.loc[is_foul, "delta_run_exp"].mean()),
        "hbp": float(valid.loc[is_hbp, "delta_run_exp"].mean()),
    }
    # 인플레이 타구: estimated_woba_using_speedangle → delta_run_exp 선형 회귀(24~25만)
    bip = valid[is_bip & valid["estimated_woba_using_speedangle"].notna()]
    x = bip["estimated_woba_using_speedangle"].to_numpy(float)
    y = bip["delta_run_exp"].to_numpy(float)
    slope, intercept = np.polyfit(x, y, 1)
    w["bip_slope"] = float(slope)
    w["bip_intercept"] = float(intercept)
    w["bip_mean"] = float(y.mean())
    return w


def apply_context_neutral_rv(df, w):
    out = np.full(len(df), w["foul"], dtype=np.float64)
    desc = df["description"]
    out[desc.isin(["ball", "blocked_ball", "pitchout"]).to_numpy()] = w["ball"]
    out[(desc == "called_strike").to_numpy()] = w["called_strike"]
    out[desc.isin(WHIFF_DESCS).to_numpy()] = w["whiff"]
    out[(desc == "hit_by_pitch").to_numpy()] = w["hbp"]
    is_bip = (df["type"] == "X").to_numpy()
    xw = df["estimated_woba_using_speedangle"].to_numpy(float)
    bip_rv = np.where(np.isfinite(xw), w["bip_intercept"] + w["bip_slope"] * xw, w["bip_mean"])
    out[is_bip] = bip_rv[is_bip]
    df["rv_cn"] = out * 100.0  # 100구당 기대 실점 (음수 = 투수 유리)
    return df


def fit_count_specific_rv(d_tr):
    """2024+2025 학습 데이터에서 카운트(balls, strikes)별 이벤트 기대실점 + 카운트 평균 제거(rv_loc) 가중치 추정"""
    valid = d_tr.dropna(subset=["delta_run_exp"]).copy()
    desc = valid["description"]
    ev_cat = np.full(len(valid), "foul", dtype=object)
    ev_cat[desc.isin(["ball", "blocked_ball", "pitchout"]).to_numpy()] = "ball"
    ev_cat[(desc == "called_strike").to_numpy()] = "called_strike"
    ev_cat[desc.isin(WHIFF_DESCS).to_numpy()] = "whiff"
    ev_cat[(desc == "hit_by_pitch").to_numpy()] = "hbp"
    ev_cat[(valid["type"] == "X").to_numpy()] = "bip"
    valid["ev_cat"] = ev_cat

    # 카운트 × 이벤트별 평균 delta_run_exp (표본 부족 시 전체 이벤트 평균 폴백)
    glob_cat = valid.groupby("ev_cat")["delta_run_exp"].mean().to_dict()
    cnt_cat = valid.groupby(["balls", "strikes", "ev_cat"])["delta_run_exp"].agg(["count", "mean"])
    table = {}
    for b in range(4):
        for s in range(3):
            for cat in ("ball", "called_strike", "whiff", "foul", "hbp"):
                if (b, s, cat) in cnt_cat.index and cnt_cat.loc[(b, s, cat), "count"] >= 30:
                    table[(b, s, cat)] = float(cnt_cat.loc[(b, s, cat), "mean"])
                else:
                    table[(b, s, cat)] = float(glob_cat[cat])
    # BIP는 카운트별 xwOBA 선형식(표본 충분)으로 BABIP 운 제거
    bip = valid[(valid["ev_cat"] == "bip") & valid["estimated_woba_using_speedangle"].notna()]
    g_sl, g_ic = np.polyfit(bip["estimated_woba_using_speedangle"], bip["delta_run_exp"], 1)
    bip_cnt = {}
    for (b, s), grp in bip.groupby(["balls", "strikes"]):
        if len(grp) >= 200:
            sl, ic = np.polyfit(grp["estimated_woba_using_speedangle"], grp["delta_run_exp"], 1)
            bip_cnt[(int(b), int(s))] = (float(sl), float(ic), float(grp["delta_run_exp"].mean()))
        else:
            bip_cnt[(int(b), int(s))] = (float(g_sl), float(g_ic), float(bip["delta_run_exp"].mean()))

    # 학습 데이터 기준 카운트별 평균 rv_cnt 산출 (카운트 상태 자체의 유불리를 0으로 제거!)
    rv_tmp = _eval_count_rv_raw(d_tr, table, bip_cnt)
    cnt_mean = pd.Series(rv_tmp).groupby([d_tr["balls"].to_numpy(), d_tr["strikes"].to_numpy()]).mean().to_dict()
    return {"table": table, "bip_cnt": bip_cnt, "cnt_mean": {(int(k[0]), int(k[1])): float(v) for k, v in cnt_mean.items()}}


def _eval_count_rv_raw(df, table, bip_cnt):
    b_arr = df["balls"].to_numpy(int)
    s_arr = df["strikes"].to_numpy(int)
    desc = df["description"]
    is_bip = (df["type"] == "X").to_numpy()
    xw = df["estimated_woba_using_speedangle"].to_numpy(float)
    out = np.zeros(len(df), dtype=np.float64)

    cat_arr = np.full(len(df), "foul", dtype=object)
    cat_arr[desc.isin(["ball", "blocked_ball", "pitchout"]).to_numpy()] = "ball"
    cat_arr[(desc == "called_strike").to_numpy()] = "called_strike"
    cat_arr[desc.isin(WHIFF_DESCS).to_numpy()] = "whiff"
    cat_arr[(desc == "hit_by_pitch").to_numpy()] = "hbp"
    cat_arr[is_bip] = "bip"

    for b in range(4):
        for s in range(3):
            mb = (b_arr == b) & (s_arr == s)
            if not mb.any():
                continue
            for cat in ("ball", "called_strike", "whiff", "foul", "hbp"):
                m = mb & (cat_arr == cat)
                if m.any():
                    out[m] = table[(b, s, cat)]
            m_bip = mb & is_bip
            if m_bip.any():
                sl, ic, bm = bip_cnt[(b, s)]
                xw_sub = xw[m_bip]
                out[m_bip] = np.where(np.isfinite(xw_sub), ic + sl * xw_sub, bm)
    return out


def apply_count_specific_rv(df, w_cnt):
    raw = _eval_count_rv_raw(df, w_cnt["table"], w_cnt["bip_cnt"])
    b_arr = df["balls"].to_numpy(int)
    s_arr = df["strikes"].to_numpy(int)
    mu = np.array([w_cnt["cnt_mean"][(b, s)] for b, s in zip(b_arr, s_arr)], dtype=np.float64)
    df["rv_loc"] = (raw - mu) * 100.0  # 같은 카운트 평균 대비 100구당 기대 실점 (음수 = 투수 유리)
    return df


def make_reg(n_est=350, leaves=31):
    return lgb.LGBMRegressor(
        n_estimators=n_est,
        learning_rate=0.05,
        num_leaves=leaves,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def make_clf(n_est=300, leaves=31):
    return lgb.LGBMClassifier(
        n_estimators=n_est,
        learning_rate=0.05,
        num_leaves=leaves,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def boot_corr(x, y, B=2000, seed=42):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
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
    return {
        "n": int(n), "r": r,
        "lo": float(np.percentile(rs, 2.5)) if rs else np.nan,
        "hi": float(np.percentile(rs, 97.5)) if rs else np.nan,
    }


def boot_corr_diff(x1, x2, y, B=2000, seed=42):
    """동일 투수 집단에서 |r(x1, y)| - |r(x2, y)| 차이의 95% 쌍체 부트스트랩 구간"""
    x1, x2, y = np.asarray(x1, float), np.asarray(x2, float), np.asarray(y, float)
    m = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(y)
    x1, x2, y = x1[m], x2[m], y[m]
    n = len(y)
    d0 = abs(np.corrcoef(x1, y)[0, 1]) - abs(np.corrcoef(x2, y)[0, 1])
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(B):
        ix = rng.integers(0, n, size=n)
        ds.append(abs(np.corrcoef(x1[ix], y[ix])[0, 1]) - abs(np.corrcoef(x2[ix], y[ix])[0, 1]))
    return {"diff": float(d0), "lo": float(np.percentile(ds, 2.5)), "hi": float(np.percentile(ds, 97.5))}


def agg_pitcher_actuals(df):
    """투수별 실제 성적(FIP, xwOBA, K%, BB%, K-BB%, Whiff%) + 모델 점수 집계"""
    ev = df["events"].fillna("")
    pa_rows = df[ev != ""].copy()
    ev_pa = pa_rows["events"].fillna("")
    pa_rows["is_k"] = ev_pa.str.contains("strikeout").astype(int)
    pa_rows["is_bb"] = (ev_pa == "walk").astype(int)
    pa_rows["is_hbp"] = (ev_pa == "hit_by_pitch").astype(int)
    pa_rows["is_hr"] = (ev_pa == "home_run").astype(int)
    pa_rows["is_out"] = (
        ev_pa.isin([
            "field_out", "strikeout", "force_out", "fielders_choice_out",
            "sac_fly", "sac_bunt", "other_out",
        ]).astype(int)
        + 2 * ev_pa.isin([
            "grounded_into_double_play", "double_play", "strikeout_double_play",
            "sac_fly_double_play", "sac_bunt_double_play",
        ]).astype(int)
        + 3 * (ev_pa == "triple_play").astype(int)
    )
    pa_rows["xw"] = np.where(
        pa_rows["estimated_woba_using_speedangle"].notna(),
        pa_rows["estimated_woba_using_speedangle"],
        pa_rows["woba_value"],
    )
    pa_agg = pa_rows.groupby("pitcher").agg(
        pa=("woba_denom", "size"),
        k=("is_k", "sum"),
        bb=("is_bb", "sum"),
        hbp=("is_hbp", "sum"),
        hr=("is_hr", "sum"),
        outs=("is_out", "sum"),
        xwoba=("xw", "mean"),
        woba=("woba_value", "mean"),
    )
    pa_agg["ip"] = pa_agg["outs"] / 3.0
    pa_agg["k_pct"] = pa_agg["k"] / pa_agg["pa"] * 100.0
    pa_agg["bb_pct"] = pa_agg["bb"] / pa_agg["pa"] * 100.0
    pa_agg["k_bb_pct"] = pa_agg["k_pct"] - pa_agg["bb_pct"]
    pa_agg["fip"] = np.where(
        pa_agg["ip"] >= 10.0,
        (13.0 * pa_agg["hr"] + 3.0 * (pa_agg["bb"] + pa_agg["hbp"]) - 2.0 * pa_agg["k"]) / pa_agg["ip"] + 3.15,
        np.nan,
    )

    p_agg = df.groupby("pitcher").agg(
        n_pitches=("rv_cn", "size"),
        swings=("is_swing", "sum"),
        whiffs=("is_whiff", "sum"),
        arm_angle=("arm_angle", "mean"),
        stuff_plus=("stuff_plus", "mean"),
        stuff_no_arm=("stuff_no_arm", "mean"),
        loc_plus=("loc_plus", "mean"),
        loc_naive=("loc_naive", "mean"),
        pitch_plus=("pitch_plus", "mean"),
        rv_cn_mean=("rv_cn", "mean"),
    )
    p_agg["whiff_pct"] = np.where(p_agg["swings"] >= 50, p_agg["whiffs"] / p_agg["swings"] * 100.0, np.nan)

    # 이종 구종 연속 투구 터널링 지표 (직구↔변화구/오프스피드)
    mix = df[(df["has_prev"] == 1) & (df["diff_pitch"] == 1)]
    t_agg = mix.groupby("pitcher").agg(
        n_mix_pairs=("tunnel_dist_in", "size"),
        tunnel_dist_in=("tunnel_dist_in", "mean"),
        post_break_in=("post_break_in", "mean"),
        release_dist_in=("release_dist_in", "mean"),
        tunnel_ratio=("tunnel_ratio", "mean"),
    )
    return p_agg.join(pa_agg, how="left").join(t_agg, how="left").reset_index()


def main():
    t0 = time.time()
    data_root = find_data_root()
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    log("=== Baseball_AI 사례 13: 3D 투구 터널링 · arm_angle · Stuff+ / Location+ / Pitching+ (2024+2025 → 2026 블라인드) ===")

    # 1) 3시즌 로드 + 3D 터널링 물리 계산
    d24, err24 = load_season(data_root, 2024)
    d25, err25 = load_season(data_root, 2025)
    d26, err26 = load_season(data_root, 2026)
    d_tr = pd.concat([d24, d25], ignore_index=True)
    del d24, d25

    log(f"학습(2024+2025): {len(d_tr):,}구 (연속 쌍 {int(d_tr['has_prev'].sum()):,}개, 이종 구종 {int((d_tr['diff_pitch']==1).sum()):,}개)")
    log(f"검증(2026 블라인드): {len(d26):,}구 (연속 쌍 {int(d26['has_prev'].sum()):,}개, 이종 구종 {int((d26['diff_pitch']==1).sum()):,}개)")
    log(f"[3D 궤적 물리 정합 검증] 릴리스 좌표 역산 중앙 오차: 2024 {err24:.2f}in · 2025 {err25:.2f}in · 2026 {err26:.2f}in")

    names = fetch_pitcher_names(pd.concat([d_tr[["pitcher", "player_name"]], d26[["pitcher", "player_name"]]]),
                                os.path.join(HERE, "data", "pitcher_names.json"), log=log)

    # 2) arm_angle 기준선 (24~25만) · ABS 존 정합 · 맥락 중립 RV 가중치 (24~25만)
    bins, g_bin, g_grp = fit_arm_angle_baselines(d_tr)
    d_tr = apply_arm_angle_residuals(d_tr, bins, g_bin, g_grp)
    d26 = apply_arm_angle_residuals(d26, bins, g_bin, g_grp)
    d_tr, d26 = align_zone_features(d_tr, d26)

    rv_w = fit_context_neutral_rv(d_tr)
    d_tr = apply_context_neutral_rv(d_tr, rv_w)
    d26 = apply_context_neutral_rv(d26, rv_w)
    w_cnt = fit_count_specific_rv(d_tr)
    d_tr = apply_count_specific_rv(d_tr, w_cnt)
    d26 = apply_count_specific_rv(d26, w_cnt)
    log(
        f"[맥락 중립 RV 가중치 (Stuff+용, 24~25)] 헛스윙 {rv_w['whiff']*100:+.2f} | 콜드스트 {rv_w['called_strike']*100:+.2f} | "
        f"파울 {rv_w['foul']*100:+.2f} | 볼 {rv_w['ball']*100:+.2f} | HBP {rv_w['hbp']*100:+.2f} | "
        f"BIP = {rv_w['bip_intercept']*100:+.2f} + {rv_w['bip_slope']*100:.2f}×xwOBA"
    )
    log(
        f"[카운트별 RV 예시 (Location+·Pitching+용)] 0-2 볼 {w_cnt['table'][(0,2,'ball')]*100:+.2f} vs 헛스윙 {w_cnt['table'][(0,2,'whiff')]*100:+.2f} | "
        f"3-0 볼 {w_cnt['table'][(3,0,'ball')]*100:+.2f} vs 콜드스트 {w_cnt['table'][(3,0,'called_strike')]*100:+.2f}"
    )

    # 3) Stuff+ (arm_angle 유/무), Location+ (순진한 카운트무관 함정 vs 카운트별 평균제거 보정), Pitching+ 학습
    log("\n" + "=" * 78)
    log("[1] 2026 블라인드 투구 단위 검증 — Stuff+ (arm_angle 대조) · Location+ (카운트 보정) · Pitching+")
    log("=" * 78)
    y_tr = d_tr["rv_cn"].to_numpy(float)
    y_26 = d26["rv_cn"].to_numpy(float)
    yl_tr = d_tr["rv_loc"].to_numpy(float)
    yl_26 = d26["rv_loc"].to_numpy(float)

    m_st_no = make_reg().fit(d_tr[STUFF_NO_ARM], y_tr)
    m_st = make_reg().fit(d_tr[STUFF_WITH_ARM], y_tr)
    m_loc_naive = make_reg().fit(d_tr[LOC_F], y_tr)       # 함정 대조: 카운트 무관 RV로 학습한 순진한 Location+
    m_loc = make_reg().fit(d_tr[LOC_F], yl_tr)            # 보정 채택: 카운트별 평균제거 RV(rv_loc)로 학습한 Location+
    m_pit = make_reg(n_est=400).fit(d_tr[PITCHING_F], yl_tr)

    p_tr_st_no, p_26_st_no = m_st_no.predict(d_tr[STUFF_NO_ARM]), m_st_no.predict(d26[STUFF_NO_ARM])
    p_tr_st, p_26_st = m_st.predict(d_tr[STUFF_WITH_ARM]), m_st.predict(d26[STUFF_WITH_ARM])
    p_tr_ln, p_26_ln = m_loc_naive.predict(d_tr[LOC_F]), m_loc_naive.predict(d26[LOC_F])
    p_tr_loc, p_26_loc = m_loc.predict(d_tr[LOC_F]), m_loc.predict(d26[LOC_F])
    p_tr_pit, p_26_pit = m_pit.predict(d_tr[PITCHING_F]), m_pit.predict(d26[PITCHING_F])

    # 헛스윙 분류 모델로도 arm_angle 기여도 교차 검증
    sw_tr = d_tr[d_tr["is_swing"] == 1]
    sw_26 = d26[d26["is_swing"] == 1]
    w_no = make_clf().fit(sw_tr[STUFF_NO_ARM], sw_tr["is_whiff"])
    w_arm = make_clf().fit(sw_tr[STUFF_WITH_ARM], sw_tr["is_whiff"])
    auc_w_no = float(roc_auc_score(sw_26["is_whiff"], w_no.predict_proba(sw_26[STUFF_NO_ARM])[:, 1]))
    auc_w_arm = float(roc_auc_score(sw_26["is_whiff"], w_arm.predict_proba(sw_26[STUFF_WITH_ARM])[:, 1]))

    pitch_eval = []
    for name_m, pred, yt in [
        ("Stuff+ (arm_angle 제외)", p_26_st_no, y_26),
        ("Stuff+ (arm_angle+잔차 포함)", p_26_st, y_26),
        ("Location+ (카운트별 rv_loc 보정)", p_26_loc, yl_26),
        ("Pitching+ (Stuff+Location, rv_loc)", p_26_pit, yl_26),
    ]:
        rmse = float(np.sqrt(mean_squared_error(yt, pred)))
        r2 = float(r2_score(yt, pred))
        r_p = float(np.corrcoef(yt, pred)[0, 1])
        pitch_eval.append({"model": name_m, "rmse": rmse, "r2": r2, "r": r_p})
        log(f"  {name_m:36s} | 2026 RMSE={rmse:.4f} | R²={r2:.5f} | 투구 상관 r={r_p:+.4f}")
    log(f"  [arm_angle 헛스윙 AUC 대조 (2026 스윙 {len(sw_26):,}개)] arm_angle 제외 {auc_w_no:.4f} → 포함 {auc_w_arm:.4f} (차이 {(auc_w_arm - auc_w_no)*1000:+.2f} ×10⁻³)")

    # 100점 척도화 (2024+2025 투수 시즌 평균=100, 투수 시즌 SD=10 → 업계 표준 Stuff+ 스케일)
    def _scale_100(pred_tr, pred_26, pit_tr):
        s_tr = pd.Series(-pred_tr).groupby(pit_tr.to_numpy()).agg(["count", "mean"])
        s_tr = s_tr[s_tr["count"] >= 500]["mean"]
        mu, sd = float(s_tr.mean()), float(s_tr.std())
        return 100.0 + (-pred_tr - mu) / sd * 10.0, 100.0 + (-pred_26 - mu) / sd * 10.0

    d_tr["stuff_no_arm"], d26["stuff_no_arm"] = _scale_100(p_tr_st_no, p_26_st_no, d_tr["pitcher"])
    d_tr["stuff_plus"], d26["stuff_plus"] = _scale_100(p_tr_st, p_26_st, d_tr["pitcher"])
    d_tr["loc_naive"], d26["loc_naive"] = _scale_100(p_tr_ln, p_26_ln, d_tr["pitcher"])
    d_tr["loc_plus"], d26["loc_plus"] = _scale_100(p_tr_loc, p_26_loc, d_tr["pitcher"])
    d_tr["pitch_plus"], d26["pitch_plus"] = _scale_100(p_tr_pit, p_26_pit, d_tr["pitcher"])
    d_tr["pred_pit_rv"], d26["pred_pit_rv"] = p_tr_pit, p_26_pit

    # 4) 3D 터널링 엄격 검증 (2026 연속 투구 & 이종 구종 — rv_loc 기준)
    log("\n" + "=" * 78)
    log("[2] 3D 투구 터널링 통설 검증 — Stuff+·Location+ 통제 후에도 진짜 추가 효과가 있는가? (2026 블라인드)")
    log("=" * 78)
    seq_tr = d_tr[d_tr["has_prev"] == 1].copy()
    seq_26 = d26[d26["has_prev"] == 1].copy()
    m_pit_seq = make_reg(n_est=350).fit(seq_tr[PITCHING_F], seq_tr["rv_loc"])
    m_pit_tun = make_reg(n_est=350).fit(seq_tr[PITCHING_TUN_F], seq_tr["rv_loc"])
    pr_base = m_pit_seq.predict(seq_26[PITCHING_F])
    pr_tun = m_pit_tun.predict(seq_26[PITCHING_TUN_F])
    rmse_seq_base = float(np.sqrt(mean_squared_error(seq_26["rv_loc"], pr_base)))
    rmse_seq_tun = float(np.sqrt(mean_squared_error(seq_26["rv_loc"], pr_tun)))
    r2_seq_base = float(r2_score(seq_26["rv_loc"], pr_base))
    r2_seq_tun = float(r2_score(seq_26["rv_loc"], pr_tun))

    # 헛스윙에서도 터널링 추가 AUC 검증
    sw_seq_tr = seq_tr[seq_tr["is_swing"] == 1]
    sw_seq_26 = seq_26[seq_26["is_swing"] == 1]
    cw_base = make_clf().fit(sw_seq_tr[PITCHING_F], sw_seq_tr["is_whiff"])
    cw_tun = make_clf().fit(sw_seq_tr[PITCHING_TUN_F], sw_seq_tr["is_whiff"])
    auc_seq_base = float(roc_auc_score(sw_seq_26["is_whiff"], cw_base.predict_proba(sw_seq_26[PITCHING_F])[:, 1]))
    auc_seq_tun = float(roc_auc_score(sw_seq_26["is_whiff"], cw_tun.predict_proba(sw_seq_26[PITCHING_TUN_F])[:, 1]))
    log(f"  [2026 연속 투구 전체 n={len(seq_26):,}] Pitching+ 단독 RMSE={rmse_seq_base:.4f} (R²={r2_seq_base:.5f}) → +3D 터널링 RMSE={rmse_seq_tun:.4f} (R²={r2_seq_tun:.5f})")
    log(f"  [2026 연속 스윙 n={len(sw_seq_26):,}] Pitching+ 단독 헛스윙 AUC={auc_seq_base:.4f} → +3D 터널링 AUC={auc_seq_tun:.4f} (차이 {(auc_seq_tun - auc_seq_base)*1000:+.2f} ×10⁻³)")

    # 이종 구종 쌍(직구↔변화구/오프스피드)에서 Pitching+ 잔차(rv_resid, whiff_resid)를 터널 거리 구간별로 분석!
    mix_26 = seq_26[seq_26["diff_pitch"] == 1].copy()
    mix_26["rv_resid"] = mix_26["rv_loc"].to_numpy(float) - pr_base[seq_26["diff_pitch"].to_numpy() == 1]
    sw_mix_26 = sw_seq_26[sw_seq_26["diff_pitch"] == 1].copy()
    sw_mix_26["p_whiff_base"] = cw_base.predict_proba(sw_mix_26[PITCHING_F])[:, 1]
    sw_mix_26["whiff_resid"] = sw_mix_26["is_whiff"].to_numpy(float) - sw_mix_26["p_whiff_base"].to_numpy(float)

    # 터널 거리 4분위 (짧을수록 직전 공과 터널이 촘촘함!)
    q_edges = np.quantile(mix_26["tunnel_dist_in"], [0.0, 0.25, 0.5, 0.75, 1.0])
    q_labels = ["Q1 (가장 촘촘)", "Q2", "Q3", "Q4 (가장 벌어짐)"]
    mix_26["tun_q"] = pd.cut(mix_26["tunnel_dist_in"], bins=q_edges, labels=q_labels, include_lowest=True)
    sw_mix_26["tun_q"] = pd.cut(sw_mix_26["tunnel_dist_in"], bins=q_edges, labels=q_labels, include_lowest=True)

    tun_buckets = []
    log(f"  [2026 이종 구종 연속 투구 (n={len(mix_26):,}) 터널 거리(y=23.8ft) 4분위별 Pitching+ 통제 후 잔차]")
    for i, ql in enumerate(q_labels):
        g = mix_26[mix_26["tun_q"] == ql]
        gs = sw_mix_26[sw_mix_26["tun_q"] == ql]
        # 투수 클러스터 부트스트랩 대신 투구 평균 ± 1.96*SE (표본 >7만 구)
        rv_m, rv_se = float(g["rv_resid"].mean()), float(g["rv_resid"].std() / np.sqrt(len(g)))
        wh_m, wh_se = float(gs["whiff_resid"].mean() * 100.0), float(gs["whiff_resid"].std() / np.sqrt(len(gs)) * 100.0)
        tun_buckets.append({
            "quartile": ql,
            "range_in": f"{q_edges[i]:.1f}~{q_edges[i + 1]:.1f} in",
            "n_pitches": int(len(g)),
            "mean_tunnel_in": round(float(g["tunnel_dist_in"].mean()), 1),
            "mean_post_break_in": round(float(g["post_break_in"].mean()), 1),
            "raw_whiff_pct": round(float(gs["is_whiff"].mean() * 100.0), 2),
            "whiff_resid_pp": round(wh_m, 2),
            "whiff_resid_ci": round(1.96 * wh_se, 2),
            "rv_resid_100": round(rv_m, 3),
            "rv_resid_ci": round(1.96 * rv_se, 3),
        })
        log(
            f"    {ql:14s} ({q_edges[i]:4.1f}~{q_edges[i+1]:4.1f}in, n={len(g):6,}): "
            f"후반분리 {g['post_break_in'].mean():4.1f}in | 원시 헛스윙 {gs['is_whiff'].mean()*100:5.2f}% | "
            f"통제후 헛스윙 {wh_m:+.2f}±{1.96*wh_se:.2f}%p | 통제후 RV {rv_m:+.3f}±{1.96*rv_se:.3f}/100구"
        )

    # 직구 → 변화구/오프스피드 (가장 전형적인 터널링 시퀀스)만 따로 확인!
    fb_to_sec = mix_26[(mix_26["prev_grp"] == 0) & (mix_26["pitch_grp"].isin([1, 2]))].copy()
    sw_fb_sec = sw_mix_26[(sw_mix_26["prev_grp"] == 0) & (sw_mix_26["pitch_grp"].isin([1, 2]))].copy()
    tight = fb_to_sec["tunnel_dist_in"] <= np.median(fb_to_sec["tunnel_dist_in"])
    sw_tight = sw_fb_sec["tunnel_dist_in"] <= np.median(fb_to_sec["tunnel_dist_in"])
    fb_sec_summary = {
        "n_pitches": int(len(fb_to_sec)),
        "median_tunnel_in": round(float(np.median(fb_to_sec["tunnel_dist_in"])), 1),
        "tight_rv_resid": round(float(fb_to_sec.loc[tight, "rv_resid"].mean()), 3),
        "wide_rv_resid": round(float(fb_to_sec.loc[~tight, "rv_resid"].mean()), 3),
        "tight_whiff_resid_pp": round(float(sw_fb_sec.loc[sw_tight, "whiff_resid"].mean() * 100.0), 2),
        "wide_whiff_resid_pp": round(float(sw_fb_sec.loc[~sw_tight, "whiff_resid"].mean() * 100.0), 2),
    }
    log(
        f"  [직구→변화구/오프스피드 시퀀스만 (n={fb_sec_summary['n_pitches']:,}, 중앙값 {fb_sec_summary['median_tunnel_in']}in)]: "
        f"촘촘한 터널 헛스윙 잔차 {fb_sec_summary['tight_whiff_resid_pp']:+.2f}%p vs 벌어진 터널 {fb_sec_summary['wide_whiff_resid_pp']:+.2f}%p | "
        f"RV 잔차 {fb_sec_summary['tight_rv_resid']:+.3f} vs {fb_sec_summary['wide_rv_resid']:+.3f}"
    )

    # 5) 투수 단위 2024+2025 → 2026 블라인드 재현성 & 성적 예측 정면 비교
    log("\n" + "=" * 78)
    log("[3] 투수 단위 2024+2025 → 2026 블라인드 재현성 및 실전 성적 예측 정면 비교")
    log("=" * 78)
    p_tr_agg = agg_pitcher_actuals(d_tr)
    p_26_agg = agg_pitcher_actuals(d26)
    p_tr_agg["name"] = p_tr_agg["pitcher"].map(lambda x: names.get(int(x), f"Pitcher {int(x)}"))
    p_26_agg["name"] = p_26_agg["pitcher"].map(lambda x: names.get(int(x), f"Pitcher {int(x)}"))

    m = p_tr_agg.merge(p_26_agg, on="pitcher", suffixes=("_tr", "_26"))
    mq = m[(m["n_pitches_tr"] >= 1000) & (m["n_pitches_26"] >= 800)].copy()
    log(f"규정 검증 투수 (24~25 ≥1,000구 & 2026 ≥800구): {len(mq)}명")

    # (a) 지표 자체의 연도 간 재현성 (24~25 → 26)
    rep_metrics = {}
    log("\n  -- [A] 지표 자체의 연도 간 재현성 (24~25 → 2026) --")
    for lbl, col in [
        ("팔 각도 (arm_angle)", "arm_angle"),
        ("Stuff+ (물리 구위)", "stuff_plus"),
        ("Location+ (순수 제구)", "loc_plus"),
        ("Pitching+ (통합)", "pitch_plus"),
        ("3D 터널 거리 (이종 구종)", "tunnel_dist_in"),
        ("터널 후반 분리량 (in)", "post_break_in"),
        ("릴리스 일관성 거리 (in)", "release_dist_in"),
        ("실제 K-BB%", "k_bb_pct"),
        ("실제 xwOBA", "xwoba"),
        ("실제 FIP", "fip"),
    ]:
        st = boot_corr(mq[f"{col}_tr"], mq[f"{col}_26"])
        rep_metrics[col] = {"label": lbl, **st}
        log(f"    {lbl:24s}: r = {st['r']:+.3f} [{st['lo']:+.3f}, {st['hi']:+.3f}]")

    # (b) 2026 실제 투수 성적(FIP, xwOBA, K-BB%, Whiff%) 예측력 비교
    log("\n  -- [B] 2026 실제 투수 성적 예측력 정면 비교 (24~25 지표 → 2026 실제 결과, 부호 통일: 높을수록 우수 예측력) --")
    mq["pitch_plus_fip_blend"] = (
        (mq["pitch_plus_tr"] - mq["pitch_plus_tr"].mean()) / mq["pitch_plus_tr"].std()
        - (mq["fip_tr"] - mq["fip_tr"].mean()) / mq["fip_tr"].std()
    )
    mq["stuff_fip_blend"] = (
        (mq["stuff_plus_tr"] - mq["stuff_plus_tr"].mean()) / mq["stuff_plus_tr"].std()
        - (mq["fip_tr"] - mq["fip_tr"].mean()) / mq["fip_tr"].std()
    )
    forecast_rows = []
    predictors = [
        ("과거 실제 FIP", "fip_tr", -1),
        ("과거 실제 xwOBA", "xwoba_tr", -1),
        ("Stuff+ (arm_angle 제외)", "stuff_no_arm_tr", +1),
        ("Stuff+ (arm_angle 포함)", "stuff_plus_tr", +1),
        ("Location+ [함정: 카운트무관]", "loc_naive_tr", +1),
        ("Location+ [보정: 카운트평균제거]", "loc_plus_tr", +1),
        ("Pitching+ (Stuff+Loc 보정)", "pitch_plus_tr", +1),
        ("3D 터널 거리(−)", "tunnel_dist_in_tr", -1),
        ("터널 후반 분리량(+)", "post_break_in_tr", +1),
        ("FIP + Stuff+ 결합", "stuff_fip_blend", +1),
        ("FIP + Pitching+ 결합", "pitch_plus_fip_blend", +1),
    ]
    targets = [
        ("2026 FIP", "fip_26", -1),
        ("2026 xwOBA", "xwoba_26", -1),
        ("2026 K-BB%", "k_bb_pct_26", +1),
        ("2026 헛스윙%", "whiff_pct_26", +1),
    ]
    for p_lbl, p_col, p_sgn in predictors:
        row_f = {"predictor": p_lbl, "col": p_col}
        parts = []
        for t_lbl, t_col, t_sgn in targets:
            st = boot_corr(p_sgn * mq[p_col], t_sgn * mq[t_col])
            row_f[t_col] = round(st["r"], 3)
            row_f[f"{t_col}_lo"] = round(st["lo"], 3)
            row_f[f"{t_col}_hi"] = round(st["hi"], 3)
            parts.append(f"{t_lbl} {st['r']:+.3f}[{st['lo']:+.2f},{st['hi']:+.2f}]")
        forecast_rows.append(row_f)
        log(f"    {p_lbl:24s} | " + " | ".join(parts))

    # arm_angle 추가 및 Pitching+ vs FIP 정면 쌍체 부트스트랩 차이
    diff_arm_whiff = boot_corr_diff(mq["stuff_plus_tr"], mq["stuff_no_arm_tr"], mq["whiff_pct_26"])
    diff_arm_kbb = boot_corr_diff(mq["stuff_plus_tr"], mq["stuff_no_arm_tr"], mq["k_bb_pct_26"])
    diff_pit_vs_fip = boot_corr_diff(mq["pitch_plus_tr"], -mq["fip_tr"], mq["k_bb_pct_26"])
    diff_blend_vs_fip = boot_corr_diff(mq["pitch_plus_fip_blend"], -mq["fip_tr"], -mq["fip_26"])
    log(
        f"\n  [쌍체 부트스트랩 정면 비교] "
        f"arm_angle 추가 헛스윙Δr={diff_arm_whiff['diff']:+.3f}[{diff_arm_whiff['lo']:+.3f},{diff_arm_whiff['hi']:+.3f}] | "
        f"Pitching+ vs 과거FIP (26 K-BB%) Δr={diff_pit_vs_fip['diff']:+.3f}[{diff_pit_vs_fip['lo']:+.3f},{diff_pit_vs_fip['hi']:+.3f}] | "
        f"(FIP+Pitching+) vs 과거FIP (26 FIP) Δr={diff_blend_vs_fip['diff']:+.3f}[{diff_blend_vs_fip['lo']:+.3f},{diff_blend_vs_fip['hi']:+.3f}]"
    )

    # Stuff+ · Location+ 통제 후 투수 터널링이 2026 K-BB% / FIP에 편상관이 있는지 검증
    from numpy.linalg import lstsq
    X_ctrl = np.column_stack([np.ones(len(mq)), mq["stuff_plus_tr"], mq["loc_plus_tr"]])
    partial_tun = {}
    for t_col in ["k_bb_pct_26", "fip_26", "whiff_pct_26"]:
        y_v = mq[t_col].to_numpy(float)
        ok = np.isfinite(y_v) & np.isfinite(mq["tunnel_dist_in_tr"]) & np.isfinite(mq["post_break_in_tr"])
        Xc = X_ctrl[ok]
        y_res = y_v[ok] - Xc @ lstsq(Xc, y_v[ok], rcond=None)[0]
        t_res = mq.loc[ok, "tunnel_dist_in_tr"].to_numpy(float) - Xc @ lstsq(Xc, mq.loc[ok, "tunnel_dist_in_tr"].to_numpy(float), rcond=None)[0]
        b_res = mq.loc[ok, "post_break_in_tr"].to_numpy(float) - Xc @ lstsq(Xc, mq.loc[ok, "post_break_in_tr"].to_numpy(float), rcond=None)[0]
        partial_tun[t_col] = {
            "tunnel_dist_partial": boot_corr(-t_res, y_res),
            "post_break_partial": boot_corr(b_res, y_res),
        }
        log(
            f"  [Stuff+·Loc+ 통제 편상관 → {t_col}] 촘촘한 터널(−거리): "
            f"r={partial_tun[t_col]['tunnel_dist_partial']['r']:+.3f} [{partial_tun[t_col]['tunnel_dist_partial']['lo']:+.3f}, {partial_tun[t_col]['tunnel_dist_partial']['hi']:+.3f}] | "
            f"후반 분리량(+): r={partial_tun[t_col]['post_break_partial']['r']:+.3f} [{partial_tun[t_col]['post_break_partial']['lo']:+.3f}, {partial_tun[t_col]['post_break_partial']['hi']:+.3f}]"
        )

    # 6) 2026 투수 리더보드 (1,000구 이상) + 버크슨 역설(Stuff+ × Location+ 역할 분담) 진단
    log("\n" + "=" * 78)
    log("[4] 2026 시즌 Pitching+ Top 15 투수 & Stuff+ × Location+ 버크슨 역설 진단 (1,000구 이상)")
    log("=" * 78)
    lb26 = p_26_agg[p_26_agg["n_pitches"] >= 1000].sort_values("pitch_plus", ascending=False).reset_index(drop=True)
    corr_sl = float(np.corrcoef(lb26["stuff_plus"], lb26["loc_plus"])[0, 1])
    berkson = {"n_qual_2026": int(len(lb26)), "corr_stuff_loc": round(corr_sl, 3), "targets": {}}
    log(f"  [버크슨 역설 진단 (2026 ≥1,000구, n={len(lb26)})] corr(Stuff+, Loc+) = {corr_sl:+.3f}")
    for t_c in ["fip", "xwoba", "k_bb_pct", "bb_pct", "k_pct"]:
        ok_b = lb26[["stuff_plus", "loc_plus", t_c]].notna().all(axis=1)
        sv, lv, yv = lb26.loc[ok_b, "stuff_plus"].to_numpy(), lb26.loc[ok_b, "loc_plus"].to_numpy(), lb26.loc[ok_b, t_c].to_numpy()
        Xb = np.column_stack([np.ones(len(sv)), sv])
        yr = yv - Xb @ lstsq(Xb, yv, rcond=None)[0]
        lr = lv - Xb @ lstsq(Xb, lv, rcond=None)[0]
        berkson["targets"][t_c] = {
            "raw_stuff": round(float(np.corrcoef(sv, yv)[0, 1]), 3),
            "raw_loc": round(float(np.corrcoef(lv, yv)[0, 1]), 3),
            "partial_loc_given_stuff": round(float(np.corrcoef(lr, yr)[0, 1]), 3),
        }
        bt = berkson["targets"][t_c]
        log(f"    {t_c:8s}: raw r(Stuff+)={bt['raw_stuff']:+.3f} | raw r(Loc+)={bt['raw_loc']:+.3f} | partial r(Loc+|Stuff+)={bt['partial_loc_given_stuff']:+.3f}")
    for _, r in lb26.head(15).iterrows():
        log(
            f"  {r['name']:22s} | {int(r['n_pitches']):4d}구 | Pitch+ {r['pitch_plus']:5.1f} "
            f"(Stuff+ {r['stuff_plus']:5.1f} · Loc+ {r['loc_plus']:5.1f}) | "
            f"팔각도 {r['arm_angle']:4.1f}° | 터널 {r['tunnel_dist_in']:4.1f}in / 분리 {r['post_break_in']:4.1f}in | "
            f"26 FIP {r['fip']:.2f} · K-BB {r['k_bb_pct']:4.1f}%"
        )

    # 7) 구종별 2026 Stuff+ 요약 (앱 시각화용)
    pg_ko = {0: "패스트볼", 1: "변화구", 2: "오프스피드"}
    pt_summary = d26.groupby("pitch_type", as_index=False).agg(
        n=("stuff_plus", "size"),
        velo=("release_speed", "mean"),
        rpm=("release_spin_rate", "mean"),
        ivb=("ivb_in", "mean"),
        hb=("hb_arm_in", "mean"),
        arm_angle=("arm_angle", "mean"),
        stuff_plus=("stuff_plus", "mean"),
        loc_plus=("loc_plus", "mean"),
        pitch_plus=("pitch_plus", "mean"),
    )
    pt_summary = pt_summary[pt_summary["n"] >= 3000].sort_values("stuff_plus", ascending=False)

    # 8) CSV · TXT · 앱용 JSON 저장
    lb26.to_csv(os.path.join(HERE, "val_tunneling_pitchers_2026.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(forecast_rows).to_csv(os.path.join(HERE, "val_tunneling_forecast.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(tun_buckets).to_csv(os.path.join(HERE, "val_tunneling_buckets.csv"), index=False, encoding="utf-8-sig")

    # 앱용 2026 투수(>=600구) 컴팩트 리스트 + 24~25 참고치
    p_tr_ref = p_tr_agg.set_index("pitcher")[["stuff_plus", "loc_plus", "pitch_plus", "fip"]].to_dict(orient="index")
    lb_app = []
    for _, r in p_26_agg[p_26_agg["n_pitches"] >= 600].sort_values("pitch_plus", ascending=False).iterrows():
        pid = int(r["pitcher"])
        prev = p_tr_ref.get(pid)
        lb_app.append({
            "id": pid,
            "name": str(r["name"]),
            "n_pitches": int(r["n_pitches"]),
            "ip": round(float(r["ip"]), 1) if pd.notna(r["ip"]) else None,
            "stuff_plus": round(float(r["stuff_plus"]), 1),
            "loc_plus": round(float(r["loc_plus"]), 1),
            "pitch_plus": round(float(r["pitch_plus"]), 1),
            "arm_angle": round(float(r["arm_angle"]), 1),
            "tunnel_dist_in": round(float(r["tunnel_dist_in"]), 1) if pd.notna(r["tunnel_dist_in"]) else None,
            "post_break_in": round(float(r["post_break_in"]), 1) if pd.notna(r["post_break_in"]) else None,
            "release_dist_in": round(float(r["release_dist_in"]), 2) if pd.notna(r["release_dist_in"]) else None,
            "fip_2026": round(float(r["fip"]), 2) if pd.notna(r["fip"]) else None,
            "xwoba_2026": round(float(r["xwoba"]), 3) if pd.notna(r["xwoba"]) else None,
            "k_bb_2026": round(float(r["k_bb_pct"]), 1) if pd.notna(r["k_bb_pct"]) else None,
            "whiff_2026": round(float(r["whiff_pct"]), 1) if pd.notna(r["whiff_pct"]) else None,
            "pre_pitch_plus": round(float(prev["pitch_plus"]), 1) if prev and pd.notna(prev["pitch_plus"]) else None,
        })

    payload = {
        "counts": {
            "train_pitches": int(len(d_tr)),
            "test_pitches_2026": int(len(d26)),
            "seq_pitches_2026": int(len(seq_26)),
            "mix_pairs_2026": int(len(mix_26)),
            "qual_pitchers_forecast": int(len(mq)),
            "rel_err_med_in": {"2024": round(err24, 2), "2025": round(err25, 2), "2026": round(err26, 2)},
        },
        "pitch_eval_2026": pitch_eval,
        "arm_angle_whiff_auc": {"no_arm": round(auc_w_no, 4), "with_arm": round(auc_w_arm, 4)},
        "seq_tunnel_ablation": {
            "rmse_base": round(rmse_seq_base, 4),
            "rmse_with_tunnel": round(rmse_seq_tun, 4),
            "r2_base": round(r2_seq_base, 5),
            "r2_with_tunnel": round(r2_seq_tun, 5),
            "whiff_auc_base": round(auc_seq_base, 4),
            "whiff_auc_with_tunnel": round(auc_seq_tun, 4),
        },
        "tunnel_buckets_2026": tun_buckets,
        "fb_to_sec_2026": fb_sec_summary,
        "repeatability": rep_metrics,
        "forecast_2026": forecast_rows,
        "paired_diffs": {
            "arm_whiff": diff_arm_whiff,
            "arm_kbb": diff_arm_kbb,
            "pitch_plus_vs_fip_kbb": diff_pit_vs_fip,
            "blend_vs_fip_fip": diff_blend_vs_fip,
        },
        "partial_tunneling": partial_tun,
        "berkson_2026": berkson,
        "pitch_types_2026": pt_summary.round(2).to_dict(orient="records"),
        "leaderboard_2026": lb_app,
    }
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", "tunneling_stuff.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    log(f"\n총 소요 시간: {time.time() - t0:.1f}초")
    with open(os.path.join(HERE, "results", "tunneling_2026.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
