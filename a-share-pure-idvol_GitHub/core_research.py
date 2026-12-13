"""Core research functions extracted from the validated V1.0 development notebook.

This is a source excerpt, not the full research pipeline. No historical data is
included. The functions retain the original calculation definitions. The small
configuration adapter below replaces notebook-only global setup for daily OLS.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

IVOL_WINDOW = 20
IVOL_DDOF = 1
regression_daily_columns = ["code", "date", "ret", "regression_ret_ok"]
processed_dir = None
factor_by_date = None
example_date = None
ch6_lag_cols = [f"ID_Vol_lag{k}" for k in range(1, 7)]
CH6_COND_MAX = 1e8
CH6_ORTHO_TOL = 1e-10
CH6_RESID_REL_TOL = 1e-12
CH6_RECON_TOL = 1e-10
CH6_VIF_WARNING = 10.0


def configure_daily_ivol(data_dir, example=None):
    """Adapter: set the processed data directory and daily factor lookup.

    Required: daily_factors.parquet and daily_panel/YYYY.parquet.
    The candidate stock-months and exact 20-day market windows must be supplied
    by the caller. This function does not build or validate the entire universe.
    """
    global processed_dir, factor_by_date, example_date
    processed_dir = Path(data_dir)
    frame = pd.read_parquet(processed_dir / "daily_factors.parquet")
    frame["date"] = pd.to_datetime(frame["date"].astype(str))
    cols = ["MKT", "SMB", "HML"]
    assert frame["date"].is_unique
    assert np.isfinite(frame[cols]).all().all()
    factor_by_date = frame.set_index("date")[cols].sort_index()
    example_date = None if example is None else pd.Timestamp(example)

# Original notebook: Cell 77
def load_regression_year(year):

    file = (
        processed_dir
        / "daily_panel"
        / f"{year}.parquet"
    )

    df = pd.read_parquet(
        file,
        columns=regression_daily_columns
    )

    df["date"] = pd.to_datetime(
        df["date"].astype(str)
    )

    assert not df.duplicated(
        ["code", "date"]
    ).any()

    # 无效收益率置为NaN，仅用于本次回归
    valid = (
        df["regression_ret_ok"].eq(True)
        & np.isfinite(df["ret"])
    )

    df["ret"] = df["ret"].where(valid)

    return df[["code", "date", "ret"]]


# Original notebook: Cell 77
def build_monthly_return_matrix(
    window_dates,
    stock_codes,
    annual_cache
):

    # 1. 确定窗口涉及哪些年份
    required_years = set(window_dates.year)

    # 2. 删除不再需要的年度缓存
    for year in list(annual_cache):

        if year not in required_years:
            del annual_cache[year]

    # 3. 加载当前窗口需要的年度数据
    for year in sorted(required_years):

        if year not in annual_cache:

            annual_cache[year] = (
                load_regression_year(year)
            )

    # 4. 提取目标日期和候选股票
    parts = []

    for year in sorted(required_years):

        df = annual_cache[year]

        part = df.loc[
            df["date"].isin(window_dates)
            & df["code"].isin(stock_codes)
        ]

        parts.append(part)

    window_data = pd.concat(
        parts,
        ignore_index=True
    )

    assert not window_data.duplicated(
        ["code", "date"]
    ).any()

    # 5. 长表转换为宽表
    return_matrix = window_data.pivot(
        index="date",
        columns="code",
        values="ret"
    )

    # 6. 严格按照既定交易日和股票顺序对齐
    return_matrix = return_matrix.reindex(
        index=window_dates,
        columns=stock_codes
    )

    return return_matrix


# Original notebook: Cell 78
def fit_monthly_id_vol(
    factor_date,
    window_dates,
    month_candidates,
    annual_cache
):

    # 1. 初始化当月结果表
    out = month_candidates[
        ["code", "date", "in_research_period"]
    ].copy().set_index("code").sort_index()

    numeric_columns = [
        "ID_Vol",
        "raw_vol",
        "fitted_vol",
        "alpha",
        "beta_MKT",
        "beta_SMB",
        "beta_HML",
        "R_squared",
        "RSS",
        "n_obs"
    ]

    for col in numeric_columns:
        out[col] = np.nan

    out["status"] = "not_run"

    # 初始化月度诊断信息
    audit = {
        "date": factor_date,
        "n_candidates": len(out),
        "missing_factor_days": 0,
        "rank": np.nan,
        "condition_number_raw": np.nan,
        "condition_number_standardized": np.nan,
        "max_orthogonality_error": np.nan,
        "solver_seconds": np.nan
    }

    snapshot = None

    # 汇总本月结果
    def finish():

        assert not out["status"].eq("not_run").any()

        audit["n_success"] = int(
            out["status"].eq("ok").sum()
        )

        audit["n_failed"] = (
            len(out) - audit["n_success"]
        )

        for reason in [
            "missing_factor",
            "invalid_return_window",
            "rank_deficient"
        ]:

            audit[f"n_{reason}"] = int(
                out["status"].eq(reason).sum()
            )

        return out.reset_index(), audit, snapshot

    # 2. 检查公共因子窗口
    F_month = factor_by_date.reindex(
        window_dates
    ).to_numpy(dtype=np.float64)

    valid_factor_rows = np.isfinite(
        F_month
    ).all(axis=1)

    audit["missing_factor_days"] = int(
        (~valid_factor_rows).sum()
    )

    if len(out) == 0:
        return finish()

    if not valid_factor_rows.all():

        out["status"] = "missing_factor"

        return finish()

    # 3. 构建个股收益率矩阵
    return_matrix = build_monthly_return_matrix(
        window_dates,
        out.index.tolist(),
        annual_cache
    )

    Y_all = return_matrix.to_numpy(
        dtype=np.float64
    )

    assert Y_all.shape == (20, len(out))

    # 4. 检查每只股票的有效收益率
    valid_obs = np.isfinite(Y_all)

    n_valid = valid_obs.sum(axis=0)

    out["n_obs"] = n_valid

    valid_stocks = (n_valid == IVOL_WINDOW)

    out.loc[
        ~valid_stocks, "status"
    ] = "invalid_return_window"

    if not valid_stocks.any():
        return finish()

    # 仅保留完整20日窗口的股票
    valid_codes = out.index[valid_stocks]

    Y_month = Y_all[:, valid_stocks]

    # 5. 构建设计矩阵
    X_month = np.column_stack([
        np.ones(IVOL_WINDOW),
        F_month
    ])

    assert X_month.shape == (20, 4)

    # 6. 矩阵化最小二乘回归
    start_solver = perf_counter()

    B_month, _, rank_month, singular_values = (
        np.linalg.lstsq(
            X_month,
            Y_month,
            rcond=None
        )
    )

    audit["solver_seconds"] = (
        perf_counter() - start_solver
    )

    audit["rank"] = rank_month

    if rank_month != 4:

        out.loc[
            valid_codes, "status"
        ] = "rank_deficient"

        return finish()

    # 7. 检查设计矩阵条件数
    audit["condition_number_raw"] = (
        singular_values[0] / singular_values[-1]
    )

    factor_std = F_month.std(axis=0, ddof=0)

    assert np.all(factor_std > 0)

    F_standardized = (
        (F_month - F_month.mean(axis=0))
        / factor_std
    )

    X_standardized = np.column_stack([
        np.ones(IVOL_WINDOW),
        F_standardized
    ])

    audit["condition_number_standardized"] = (
        np.linalg.cond(X_standardized)
    )

    # 8. 批量计算拟合值及残差
    Y_hat_month = X_month @ B_month

    E_month = Y_month - Y_hat_month

    assert np.isfinite(B_month).all()
    assert np.isfinite(E_month).all()

    # 9. 批量计算ID_Vol
    ivol_month = np.std(
        E_month,
        axis=0,
        ddof=IVOL_DDOF
    )

    raw_vol_month = np.std(
        Y_month,
        axis=0,
        ddof=IVOL_DDOF
    )

    fitted_vol_month = np.std(
        Y_hat_month,
        axis=0,
        ddof=IVOL_DDOF
    )

    # 10. 批量计算回归诊断指标
    rss_month = np.sum(
        E_month ** 2,
        axis=0
    )

    tss_month = np.sum(
        (
            Y_month
            - Y_month.mean(axis=0)
        ) ** 2,
        axis=0
    )

    # 原始收益率为常数时，R²无定义
    nonconstant = (
        (np.ptp(Y_month, axis=0) > 0)
        & (tss_month > 0)
    )

    r2_month = np.full(
        Y_month.shape[1],
        np.nan
    )

    r2_month[nonconstant] = (
        1
        - rss_month[nonconstant]
        / tss_month[nonconstant]
    )

    # 11. 数学性质检查
    orthogonality = X_month.T @ E_month

    audit["max_orthogonality_error"] = (
        np.abs(orthogonality).max()
    )

    np.testing.assert_allclose(
        orthogonality,
        np.zeros_like(orthogonality),
        atol=1e-10,
        rtol=0
    )

    np.testing.assert_allclose(
        raw_vol_month ** 2,
        fitted_vol_month ** 2 + ivol_month ** 2,
        atol=1e-12,
        rtol=1e-9
    )

    np.testing.assert_allclose(
        ivol_month,
        np.sqrt(rss_month / 19),
        atol=1e-12
    )

    assert np.isfinite(ivol_month).all()
    assert np.all(ivol_month >= 0)

    # 12. 将计算结果写回股票结果表
    out.loc[valid_codes, "ID_Vol"] = ivol_month

    out.loc[valid_codes, "raw_vol"] = raw_vol_month

    out.loc[valid_codes, "fitted_vol"] = (
        fitted_vol_month
    )

    out.loc[
        valid_codes,
        ["alpha", "beta_MKT", "beta_SMB", "beta_HML"]
    ] = B_month.T

    out.loc[valid_codes, "R_squared"] = r2_month

    out.loc[valid_codes, "RSS"] = rss_month

    out.loc[valid_codes, "status"] = "ok"

    # 13. 保留示例月份用于单股票交叉核验
    if factor_date == example_date:

        snapshot = {
            "codes": valid_codes.copy(),
            "dates": window_dates.copy(),
            "X": X_month,
            "Y": Y_month,
            "B": B_month,
            "E": E_month,
            "ID_Vol": ivol_month
        }

    return finish()


# Original notebook: Cell 95
def calculate_monthly_ic(
    data,
    factor_col,
    return_col="forward_ret_proxy",
    min_samples=30
):
    results = []

    for date, group in data.groupby("date"):

        # 当期有效因子样本
        factor_values = group[factor_col]

        valid_factor = group.loc[
            factor_values.notna()
            & np.isfinite(factor_values)
        ]

        # 因子与未来收益率均有效的配对样本
        paired = valid_factor[
            [factor_col, return_col]
        ].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        n_total = len(valid_factor)
        n_valid = len(paired)

        ic = np.nan
        rank_ic = np.nan

        # 检查样本量及变量是否为常数
        if (
            n_valid >= min_samples
            and paired[factor_col].nunique() > 1
            and paired[return_col].nunique() > 1
        ):
            ic = paired[factor_col].corr(
                paired[return_col],
                method="pearson"
            )

            rank_ic = paired[factor_col].corr(
                paired[return_col],
                method="spearman"
            )

        results.append({
            "date": date,
            "IC": ic,
            "RankIC": rank_ic,
            "n_total": n_total,
            "n_valid": n_valid,
            "coverage": (
                n_valid / n_total
                if n_total > 0 else np.nan
            )
        })

    return (
        pd.DataFrame(results)
        .sort_values("date")
        .reset_index(drop=True)
    )


# Original notebook: Cell 97
def summarize_ic(ic_data, periods_per_year=12):

    ic = ic_data["IC"].dropna()
    rank_ic = ic_data["RankIC"].dropna()

    def annualized_icir(series):
        std = series.std(ddof=1)

        if pd.isna(std) or std == 0:
            return np.nan

        return (
            series.mean() / std
            * np.sqrt(periods_per_year)
        )

    return pd.Series({
        "IC_mean": ic.mean(),
        "IC_std": ic.std(ddof=1),
        "ICIR": annualized_icir(ic),

        "RankIC_mean": rank_ic.mean(),
        "RankIC_std": rank_ic.std(ddof=1),
        "RankICIR": annualized_icir(rank_ic),

        "IC_negative_rate": (ic < 0).mean(),
        "RankIC_negative_rate": (rank_ic < 0).mean(),

        "IC_months": len(ic),
        "RankIC_months": len(rank_ic),

        "mean_coverage": ic_data["coverage"].mean()
    })


# Original notebook: Cell 101
def assign_factor_groups(
    data,
    factor_col,
    n_groups=10
):
    df = data.copy()

    # 1. 保留有效因子
    valid_factor = (
        df[factor_col].notna()
        & np.isfinite(df[factor_col])
    )

    df = df.loc[valid_factor].copy()

    # 2. 检查主键
    assert not df.duplicated(
        ["code", "date"]
    ).any()

    # 3. 按月、因子值升序排列
    df = df.sort_values(
        ["date", factor_col, "code"]
    ).reset_index(drop=True)

    # 4. 计算当月股票排序位置
    rank = df.groupby("date").cumcount()

    # 5. 计算当月有效股票数量
    n_stocks = df.groupby("date")[
        factor_col
    ].transform("size")

    # 每月至少有足够股票进行分组
    assert (n_stocks >= n_groups).all()

    # 6. 划分组别
    df["group"] = (
        rank * n_groups // n_stocks + 1
    ).astype(int)

    return df


# Original notebook: Cell 102
def calculate_group_returns(
    grouped_data,
    return_col="forward_ret_proxy"
):
    df = grouped_data.copy()

    # 非有限收益率视为缺失
    df[return_col] = df[return_col].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # 逐月、逐组计算收益与样本数量
    group_stats = df.groupby(
        ["date", "group"]
    ).agg(
        group_return=(return_col, "mean"),
        n_total=(return_col, "size"),
        n_valid=(return_col, "count")
    ).reset_index()

    # 计算样本覆盖率
    group_stats["coverage"] = (
        group_stats["n_valid"]
        / group_stats["n_total"]
    )

    # 记录对应的收益月份
    group_stats["return_month"] = (
        group_stats["date"].dt.to_period("M") + 1
    )

    return group_stats


# Original notebook: Cell 103
def summarize_group_returns(group_stats):

    summary = group_stats.groupby(
        "group"
    ).agg(
        mean_monthly_return=(
            "group_return", "mean"
        ),
        std_monthly_return=(
            "group_return", "std"
        ),
        positive_rate=(
            "group_return",
            lambda x: (x > 0).mean()
        ),
        mean_coverage=("coverage", "mean"),
        min_coverage=("coverage", "min"),
        n_months=("group_return", "count")
    )

    return summary


# Original notebook: Cell 104
def build_portfolio_returns(
    group_stats,
    long_group=1,
    short_group=10
):
    # 1. 将长表转换为宽表
    returns = group_stats.pivot(
        index="return_month",
        columns="group",
        values="group_return"
    ).sort_index()

    # 2. 检查组合收益完整性
    assert returns.notna().all().all()
    assert np.isfinite(returns.to_numpy()).all()

    # 3. 重命名组合
    returns.columns = [
        f"G{int(g)}" for g in returns.columns
    ]

    # 4. 构建多空组合
    returns["LS"] = (
        returns[f"G{long_group}"]
        - returns[f"G{short_group}"]
    )

    return returns


# Original notebook: Cell 105
def calculate_nav(portfolio_returns):

    assert portfolio_returns.notna().all().all()
    assert np.isfinite(
        portfolio_returns.to_numpy()
    ).all()

    assert (portfolio_returns > -1).all().all()

    # 1. 复利累计
    nav = (1 + portfolio_returns).cumprod()

    # 2. 增加初始净值
    initial_month = nav.index.min() - 1

    initial_nav = pd.DataFrame(
        1.0,
        index=pd.PeriodIndex(
            [initial_month], freq="M"
        ),
        columns=nav.columns
    )

    nav = pd.concat(
        [initial_nav, nav]
    )

    return nav


# Original notebook: Cell 108
def calculate_performance(
    returns,
    periods_per_year=12
):
    r = returns.astype(float).copy()

    # 1. 数据质量检查
    assert len(r) > 0
    assert r.index.is_unique
    assert r.index.is_monotonic_increasing
    assert r.notna().all()
    assert np.isfinite(r).all()
    assert (r > -1).all()

    n_periods = len(r)

    # 2. 净值及累计收益
    nav = np.concatenate([
        [1.0],
        (1 + r).cumprod().to_numpy()
    ])

    final_nav = nav[-1]
    cumulative_return = final_nav - 1

    # 3. 年化收益率
    annual_return = (
        final_nav ** (
            periods_per_year / n_periods
        ) - 1
    )

    arithmetic_annual_return = (
        r.mean() * periods_per_year
    )

    # 4. 年化波动率
    annual_volatility = (
        r.std(ddof=1)
        * np.sqrt(periods_per_year)
    )

    # 5. 信息比率
    ir = (
        annual_return / annual_volatility
        if annual_volatility > 0
        else np.nan
    )

    # 6. 月度胜率
    win_rate = (r > 0).mean()

    # 7. 最大回撤
    peak = np.maximum.accumulate(nav)
    drawdown = 1 - nav / peak

    max_drawdown = drawdown.max()

    return pd.Series({
        "n_months": n_periods,
        "final_nav": final_nav,
        "cumulative_return": cumulative_return,
        "mean_monthly_return": r.mean(),
        "annual_return": annual_return,
        "arithmetic_annual_return":
            arithmetic_annual_return,
        "annual_volatility": annual_volatility,
        "IR": ir,
        "win_rate": win_rate,
        "max_drawdown": max_drawdown
    })


# Original notebook: Cell 116
def neutralize_factor(
    data,
    factor_col,
    exposure_cols,
    min_samples=30
):
    df = data.copy()

    residual = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    columns = [factor_col] + exposure_cols

    for date, group in df.groupby("date"):

        valid = group[columns].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if len(valid) < max(
            min_samples, len(exposure_cols) + 2
        ):
            continue

        y = valid[factor_col].to_numpy()

        X = valid[exposure_cols].to_numpy()

        # 添加截距
        X = np.column_stack([
            np.ones(len(valid)),
            X
        ])

        # 检查设计矩阵是否满列秩
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue

        # OLS 回归
        beta = np.linalg.lstsq(
            X,
            y,
            rcond=None
        )[0]

        # 计算回归残差
        epsilon = y - X @ beta

        residual.loc[valid.index] = epsilon

    return residual


# Original notebook: Cell 135
def build_monthly_lag(
    wide_full,
    wide_current,
    lag
):
    """
    从完整月频因子矩阵提取历史滞后因子。

    wide_full:
        包含预热期的完整因子矩阵

    wide_current:
        当前研究期因子矩阵

    lag:
        滞后月份数，非负整数
    """

    if not isinstance(lag, (int, np.integer)):
        raise TypeError("lag 必须为整数")

    if lag < 0:
        raise ValueError("lag 不得为负")

    # 验证月份连续性
    expected_months = pd.period_range(
        wide_full.columns.min(),
        wide_full.columns.max(),
        freq="M"
    )

    assert wide_full.columns.equals(expected_months)

    # 沿月份方向移动，随后对齐当前研究样本
    lagged = (
        wide_full.shift(lag, axis=1)
        .reindex(
            index=wide_current.index,
            columns=wide_current.columns
        )
    )

    return lagged


# Original notebook: Cell 156
def fit_monthly_decorr(group):

    y = group["ID_Vol"].to_numpy(dtype=float)

    L = group[ch6_lag_cols].to_numpy(dtype=float)

    n = len(y)
    p = L.shape[1] + 1

    result = {
        "n_stocks": n,
        "n_params": p,
        "rank": np.nan,
        "rank_raw": np.nan,
        "df_resid": np.nan,
        "condition_raw": np.nan,
        "condition_scaled": np.nan,
        "r2": np.nan,
        "residual_variance": np.nan,
        "max_vif": np.nan,
        "orthogonality_error": np.nan,
        "reconstruction_error": np.nan,
        "status": "not_fitted"
    }

    # 1. 样本量和有限数值检查
    if n < p + 1:
        result["status"] = "insufficient_samples"
        return result, None, None

    if not (
        np.isfinite(y).all()
        and np.isfinite(L).all()
    ):
        result["status"] = "non_finite"
        return result, None, None

    # 2. 原始设计矩阵
    X_raw = np.column_stack([
        np.ones(n), L
    ])

    result["rank_raw"] = int(
        np.linalg.matrix_rank(X_raw)
    )

    result["condition_raw"] = float(
        np.linalg.cond(X_raw)
    )

    # 3. 标准化历史解释变量
    x_mean = L.mean(axis=0)
    x_std = L.std(axis=0, ddof=0)

    if (x_std == 0).any():
        result["status"] = "constant_predictor"
        return result, None, None

    Z = (L - x_mean) / x_std

    X = np.column_stack([
        np.ones(n), Z
    ])

    # 4. OLS求解
    beta_scaled, _, rank, singular_values = (
        np.linalg.lstsq(X, y, rcond=None)
    )

    result["rank"] = int(rank)
    result["df_resid"] = n - int(rank)

    if rank != p:
        result["status"] = "rank_deficient"
        return result, None, None

    condition_scaled = (
        singular_values[0]
        / singular_values[-1]
    )

    result["condition_scaled"] = float(
        condition_scaled
    )

    if condition_scaled > CH6_COND_MAX:
        result["status"] = "ill_conditioned"
        return result, None, None

    # 5. 计算拟合值和残差
    fitted = X @ beta_scaled
    residual = y - fitted

    sse = residual @ residual

    y_centered = y - y.mean()
    sst = y_centered @ y_centered

    if sst <= 0:
        result["status"] = "constant_target"
        return result, None, None

    result["r2"] = float(1 - sse / sst)

    result["residual_variance"] = float(
        sse / result["df_resid"]
    )

    # 排除近乎完全拟合、无有效残差信息的情况
    residual_norm = np.linalg.norm(residual)
    target_norm = np.linalg.norm(y_centered)

    if (
        residual_norm / target_norm
        <= CH6_RESID_REL_TOL
    ):
        result["status"] = "degenerate_residual"
        return result, None, None

    # 6. 计算各解释变量的VIF
    # 使用SVD避免直接求逆
    _, s_z, vt_z = np.linalg.svd(
        Z, full_matrices=False
    )

    vif = n * np.sum(
        (vt_z.T / s_z) ** 2,
        axis=1
    )

    result["max_vif"] = float(vif.max())

    for k, value in enumerate(vif, start=1):
        result[f"vif_lag{k}"] = float(value)

    # 7. 检验残差与解释变量、截距的正交性
    denominator = (
        np.linalg.norm(X, axis=0)
        * residual_norm
    )

    orthogonality_error = np.max(
        np.abs(X.T @ residual) / denominator
    )

    result["orthogonality_error"] = float(
        orthogonality_error
    )

    if orthogonality_error > CH6_ORTHO_TOL:
        result["status"] = "orthogonality_failed"
        return result, None, None

    # 8. 将回归系数还原至原始ID_Vol尺度
    beta_raw = np.empty(p)

    beta_raw[1:] = beta_scaled[1:] / x_std

    beta_raw[0] = (
        beta_scaled[0]
        - x_mean @ beta_raw[1:]
    )

    # 9. 验证还原后的拟合值一致性
    fitted_raw = X_raw @ beta_raw

    reconstruction_error = (
        np.linalg.norm(fitted_raw - fitted)
        / max(
            np.linalg.norm(y),
            np.finfo(float).tiny
        )
    )

    result["reconstruction_error"] = float(
        reconstruction_error
    )

    if reconstruction_error > CH6_RECON_TOL:
        result["status"] = "reconstruction_failed"
        return result, None, None

    result["status"] = "success"

    return result, beta_raw, fitted
