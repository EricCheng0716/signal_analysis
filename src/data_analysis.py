import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pathlib import Path


class SignalAnalyzer:
    """
    Core signal evaluation on a well-known broad market ETF.

    Features:
    - Check Stationarity.
    - Signal trend stats and 63d rolling Z-score detrending.
    - Linear IC and Rank IC.
    - HAC regressions (only on detrended signal).
    - Quintile tables (3d primary, 5d robustness).
    - Horizon scan (1–40d) of Newey–West t-stats and PNG plot.
    """

    def __init__(
        self,
        excel_path: str | Path,
        roll_window: int = 63,
        output_dir: str | Path = "output",
    ) -> None:
        self.excel_path = Path(excel_path)
        self.output_dir = Path(__file__).resolve().parent / Path(output_dir)
        self.horizon_tscan_output_path: Path = self.output_dir / "horizon_tscan.png"
        self.intermediate_steps_data_output_path: Path = self.output_dir / "intermediate_steps_data_analysis.xlsx"
        self.roll_window = roll_window
        self.horizons = [1, 3, 5, 21]

        self.df: pd.DataFrame | None = None

    def run_full_analysis(self) -> None:
        """
        Run the core analysis and print key results.
        """
        self._load_and_sort()
        self._detrend_signal()
        self._compute_forward_returns()

        self._run_hac_regressions()

        scan_df = self.horizon_scan(max_horizon=40)
        self.plot_horizon_scan(scan_df, self.horizon_tscan_output_path)

        self.compute_ic_table()

        self.quintile_summary(horizon=3)
        self.quintile_summary(horizon=5)

    def _load_and_sort(self) -> None:
        df = pd.read_excel(self.excel_path)
        self.df = df

    def _detrend_signal(self) -> None:
        df = self.df
        x_time = sm.add_constant(np.arange(len(df)))
        model = sm.OLS(df["Signal"], x_time).fit()
        trend_t = float(model.tvalues.iloc[1])
        trend_p = float(model.pvalues.iloc[1])

        roll_mean = df["Signal"].rolling(self.roll_window).mean()
        roll_std = df["Signal"].rolling(self.roll_window).std()
        df["Signal_Detrended"] = np.where(
            df["signal_quality_flag"] == "VALID",
            (df["Signal"] - roll_mean) / roll_std,
            np.nan
        )

        acf_lag1_raw = df["Signal"].autocorr(lag=1)
        acf_lag1_det = df["Signal_Detrended"].autocorr(lag=1)

        print("Trend t, p:", trend_t, trend_p)
        print("ACF lag1 raw, detrended:", acf_lag1_raw, acf_lag1_det)

    def _compute_forward_returns(self) -> None:
        df = self.df
        for h in self.horizons:
            col = f"FwdRet_{h}d"
            if col not in df:
                df[col] = np.log(df["Adj Close"].shift(-h) / df["Adj Close"])

        self.df.to_excel(self.intermediate_steps_data_output_path, index=False)

    def compute_ic_table(self) -> None:
        df = self.df
        rows: list[dict[str, float | int]] = []

        for h in self.horizons:
            y_col = f"FwdRet_{h}d"

            tmp = df[["Signal_Detrended", y_col]].dropna().copy()
            if tmp.empty:
                continue

            pearson_ic = tmp["Signal_Detrended"].corr(tmp[y_col])
            spearman_ic, _ = spearmanr(tmp["Signal_Detrended"], tmp[y_col])

            rows.append(
                {
                    "horizon_d": h,
                    "pearson_ic": float(pearson_ic),
                    "spearman_ic": float(spearman_ic),
                    "n_obs": int(len(tmp)),
                }
            )

        ic_table = pd.DataFrame(rows)

        print("\nIC summary (detrended signal vs forward returns):")
        print(ic_table.to_string(index=False))

    def _run_hac_regressions(self) -> None:
        """
        HAC regressions: FwdRet_h = alpha + beta * Signal_Detrended + error.
        Returns dict: horizon -> (beta, t, p).
        """
        results: dict[int, tuple[float, float, float]] = {}

        for h in self.horizons:
            y_col = f"FwdRet_{h}d"
            alpha, a_tval, beta, b_tval, b_pval, r_squared = self._hac_reg("Signal_Detrended", y_col, lags=h)
            results[h] = (alpha, a_tval, beta, b_tval, b_pval, r_squared)

        print("\nHAC (beta, t, p) on detrended signal (by horizon):")
        for h, (alpha, a_tval, beta, b_tval, b_pval, r_squared) in results.items():
            print(
                f"h={h:2d}d -> "
                f"alpha={alpha:.6f}, "
                f"alpha_t={a_tval:.3f}, "
                f"beta={beta:.6f}, "
                f"beta_t={b_tval:.3f}, "
                f"beta_p={b_pval:.4f}, "
                f"rsquared={r_squared:.4f}, "
            )

    def quintile_summary(self, horizon: int) -> pd.DataFrame:
        df = self.df
        y_col = f"FwdRet_{horizon}d"

        data = df[["Signal_Detrended", y_col]].dropna().copy()
        data["quintile"] = pd.qcut(
            data["Signal_Detrended"], 5, labels=[1, 2, 3, 4, 5]
        )

        grp = data.groupby("quintile", observed=False)[y_col]
        summary = grp.agg(["mean", "std", "count"])
        summary["sharpe"] = summary["mean"] / summary["std"]
        summary["hit_rate"] = grp.apply(lambda x: np.mean(x > 0))

        print(f"\nQuintile summary ({horizon}d forward returns, detrended signal):")
        print(summary.to_string())
        return summary

    def horizon_scan(self, max_horizon: int = 40) -> pd.DataFrame:
        df = self.df.copy()
        rows: list[dict[str, float]] = []

        for h in range(1, max_horizon + 1):
            col = f"FwdRet_{h}d_full"
            if col not in df:
                df[col] = np.log(df["Adj Close"].shift(-h) / df["Adj Close"])

            tmp = df[["Signal_Detrended", col]].dropna()
            if tmp.empty:
                continue

            x = sm.add_constant(tmp["Signal_Detrended"])
            y = tmp[col]
            model = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": h})

            rows.append(
                {
                    "h": h,
                    "beta": float(model.params.iloc[1]),
                    "t": float(model.tvalues.iloc[1]),
                }
            )

        horizon_scan = pd.DataFrame(rows)
        print("\nHorizon scan head:")
        print(horizon_scan.head(10).to_string(index=False))
        return horizon_scan

    @staticmethod
    def plot_horizon_scan(scan_df: pd.DataFrame, out_path: str | Path) -> None:
        out_path = Path(out_path)
        out_path.parent.mkdir(exist_ok=True)

        plt.style.use(
            "seaborn-v0_8-whitegrid"
            if "seaborn-v0_8-whitegrid" in plt.style.available
            else "default"
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(
            scan_df["h"],
            scan_df["t"],
            marker="o",
            linewidth=2,
            color="#2c7bb6",
            label="NW t-stat vs horizon",
        )
        ax.axhline(1.96, color="red", linestyle="--", linewidth=1, label="±1.96 (95% CI)")
        ax.axhline(-1.96, color="red", linestyle="--", linewidth=1)
        ax.axhline(0.0, color="black", linewidth=0.7)

        ax.set_xlabel("Holding period (trading days)")
        ax.set_ylabel("Newey–West t-statistic")
        ax.set_title(
            "Detrended signal vs forward returns\n"
            "Newey–West t-statistics across holding periods"
        )
        ax.set_xlim(1, scan_df["h"].max())
        ax.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        plt.close()

    def _hac_reg(self, x_col: str, y_col: str, lags: int) -> tuple[float, float, float, float, float, float]:
        df = self.df
        tmp = df[[x_col, y_col]].dropna()
        x = sm.add_constant(tmp[x_col])
        y = tmp[y_col]
        model = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        a = float(model.params.iloc[0])
        a_t = float(model.tvalues.iloc[0])
        b = float(model.params.iloc[1])
        b_t = float(model.tvalues.iloc[1])
        b_p = float(model.pvalues.iloc[1])
        r_squared = float(model.rsquared)
        return a, a_t, b, b_t, b_p, r_squared
