import yaml
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import date

class DataProcessor:
    """
    Data processor for sample data: audits, cleans,
    and exports market time-series suitable for downstream analysis.
    """

    def __init__(self, filepath: Path | str, sheet_name: str = 'Sheet1') -> None:
        self.filepath: Path = Path(filepath)
        self.sheet_name: str = sheet_name
        self.output_dir: Path = self.filepath.parent.parent / "output"
        self.intermediate_steps_data_output_path: Path = self.output_dir / "intermediate_steps_data_cleaning.xlsx"
        self.processed_data_output_path: Path = self.output_dir / "processed_data.xlsx"
        self.audi_log_output_path: Path = self.output_dir / "audit_log.yaml"
        self.raw_df: Optional[pd.DataFrame] = None
        self.cleaned_df: Optional[pd.DataFrame] = None
        self.audit_log: Optional[Dict[str, Any]] = None
        self.is_audited: bool = False

        self.numeric_cols: List[str] = ['Signal', 'Open', 'High', 'Low', 'Close', 'Adj Close']

        self._load_data()
        self._prepare_diagnostic_features()

        self.nyse_cal = mcal.get_calendar('NYSE')
        self.valid_nyse_days: List[date] = self.nyse_cal.valid_days(
            start_date=self.raw_df['Date'].min(),
            end_date=self.raw_df['Date'].max()
        ).date

    def _load_data(self) -> None:
        """
        Loads raw data from excel file.
        Pre-cleaning raw data: chronological sorting data entries, enforce standard numeric typing
        """
        if not self.filepath.exists():
            raise FileNotFoundError(f"Target data file not found at: {self.filepath}")
        raw_df = pd.read_excel(self.filepath, sheet_name=self.sheet_name, engine='openpyxl')

        raw_df[self.numeric_cols] = raw_df[self.numeric_cols].apply(pd.to_numeric, errors='coerce')

        raw_df['Date'] = pd.to_datetime(raw_df['Date']).dt.date
        self.raw_df = raw_df.sort_values('Date').reset_index(drop=True)

    def _prepare_diagnostic_features(self) -> None:
        """
        Calculates all raw deltas, percentage returns, and corporate action
        adjustment factors up front. These are stored directly in the dataframe state.
        """
        raw_df = self.raw_df

        raw_df['open_delta_raw'] = raw_df['Open'].diff().fillna(0)
        raw_df['high_delta_raw'] = raw_df['High'].diff().fillna(0)
        raw_df['low_delta_raw'] = raw_df['Low'].diff().fillna(0)
        raw_df['close_delta_raw'] = raw_df['Close'].diff().fillna(0)

        raw_df['close_pct'] = raw_df['Close'].pct_change()

        raw_df['adj_factor'] = raw_df['Adj Close'] / raw_df['Close']
        raw_df['adj_factor_prev'] = raw_df['adj_factor'].shift(1)
        raw_df['adj_factor_next'] = raw_df['adj_factor'].shift(-1)

    def run_diagnostic_screening(self) -> Dict[str, Any]:
        """
        PHASE 1: Scans the enriched dataframe for anomalies.
        """
        df = self.raw_df

        print('Start data audit\n')

        self.audit_log = {
            'total_rows': len(df),
            'duplicates': self._screen_duplicates(df),
            'negative_values': self._screen_sign_inversions(df),
            'missing_market_days': self._screen_missing_market_days(df),
            'invalid_trading_days': self._screen_invalid_trading_days(df),
            'ohlc_bound_breaches': self._screen_ohlc_breaches(df),
            'frozen_closing_blocks': self._screen_frozen_closing_blocks(df),
            'zero_signal_records': self._screen_zero_signals(df),
            'corporate_action_adj_factor_anomalies': self._screen_adj_factor_anomalies(df)
        }

        self.is_audited = True

        print('Data audit complete - output intermediate data and audit log\n')

        with open(self.audi_log_output_path, "w") as file:
            yaml.Dumper.ignore_aliases = lambda *args: True
            yaml.dump(self.audit_log, file)

        self.raw_df.to_excel(self.intermediate_steps_data_output_path, index=False)
        return self.audit_log

    @staticmethod
    def _screen_duplicates(df: pd.DataFrame) -> List[date]:
        if not df.duplicated(subset=['Date']).any():
            return []
        return sorted(df[df.duplicated(subset=['Date'], keep=False)]['Date'].unique())

    def _screen_sign_inversions(self, df: pd.DataFrame) -> Dict[str, List[tuple[date, float]]]:
        neg_values = {}
        for col in self.numeric_cols:
            neg_df = df[df[col] < 0]
            if not neg_df.empty:
                neg_values[col] = list(zip(neg_df['Date'], neg_df[col]))
        return neg_values

    def _screen_missing_market_days(self, df: pd.DataFrame) -> List[date]:
        missing_dates = set(self.valid_nyse_days) - set(df['Date'])
        return sorted(missing_dates)

    def _screen_invalid_trading_days(self, df: pd.DataFrame) -> List[date]:
        invalid_dates = set(df['Date']) - set(self.valid_nyse_days)
        return sorted(invalid_dates)

    @staticmethod
    def _screen_ohlc_breaches(df: pd.DataFrame) -> List[Dict[str, Any]]:
        high_low_inversion = df['High'] < df['Low']
        high_breach = df['High'] < df[['Open', 'Close']].max(axis=1)
        low_breach = df['Low'] > df[['Open', 'Close']].min(axis=1)
        breach_df = df[high_low_inversion | high_breach | low_breach]

        if breach_df.empty:
            return []

        return [
            {
                'date': row.Date,
                'open': row.Open, 'high': row.High, 'low': row.Low, 'close': row.Close
            }
            for row in breach_df.itertuples(index=False)
        ]

    @staticmethod
    def _screen_frozen_closing_blocks(df: pd.DataFrame) -> List[List[date]]:
        is_close_stale = (df['close_delta_raw'] == 0) & ((df['high_delta_raw'] != 0) | (df['low_delta_raw'] != 0))

        block_id = (df['Close'] != df['Close'].shift()).cumsum()
        block_sizes = block_id.groupby(block_id).transform('count')

        frozen_blocks = block_id[is_close_stale & (block_sizes >= 3)].unique()

        if len(frozen_blocks) == 0:
            return []

        return [
            df[block_id == block]['Date'].tolist()
            for block in frozen_blocks
        ]

    @staticmethod
    def _screen_zero_signals(df: pd.DataFrame) -> List[date]:
        return sorted(df.loc[df['Signal'] == 0, 'Date'].tolist())

    @staticmethod
    def _screen_adj_factor_anomalies(df: pd.DataFrame) -> List[Dict[str, Any]]:
        adj_factor_anomaly_mask = (
                (np.abs(df['adj_factor'] - df['adj_factor_prev']) > 0.001) &
                (np.abs(df['adj_factor_prev'] - df['adj_factor_next']) < 0.0001)
        )
        anomaly_df = df[adj_factor_anomaly_mask]

        if anomaly_df.empty:
            return []

        return [
            {
                'date': row.Date,
                'close': row.Close,
                'adj_factor': row.adj_factor,
                'adj_factor_expected': row.adj_factor_prev,
                'intraday_close_pct': row.close_pct * 100,
                'root_cause': "Corrupted Raw Close Feed" if np.abs(row.close_pct * 100) > 15 else "Corrupted Adj Close Feed"
            }
            for row in anomaly_df.itertuples(index=False)
        ]

    def execute_remediation(self) -> pd.DataFrame:
        """
        PHASE 2: Applies deterministic remediation using the audit state and exports a cleaned dataset.
        """
        if not self.is_audited:
            self.run_diagnostic_screening()

        df = self.raw_df

        print('Start data cleaning\n')

        df = self._remediate_duplicates(df)
        df = self._remediate_calendar_sync(df)
        df = self._remediate_absolute_signs(df)
        df = self._remediate_stochastic_imputation(df)
        df = self._remediate_frozen_feeds(df)
        df = self._remediate_adj_factor_anomalies(df)
        df = self._remediate_ohlc_bounds(df)

        print('Data cleaning complete - output processed data\n')

        drop_cols = [
            'adj_factor', 'adj_factor_prev', 'adj_factor_next', 'close_delta_raw',
            'high_delta_raw', 'low_delta_raw', 'open_delta_raw',
            'close_pct'
        ]
        cleaned_df = df.drop(columns=drop_cols, errors='ignore')
        cleaned_df.to_excel(self.processed_data_output_path, index=False)

        self.cleaned_df = cleaned_df
        return cleaned_df


    def _remediate_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.audit_log['duplicates']:
            return df
        df = df.drop_duplicates(subset=['Date'], keep='last').reset_index(drop=True)
        return df

    def _remediate_calendar_sync(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.audit_log['invalid_trading_days']:
            invalid_dates = list(self.audit_log['invalid_trading_days'])
            df = df[~df['Date'].isin(invalid_dates)]

        df = df.set_index('Date').reindex(self.valid_nyse_days).reset_index().rename(columns={'index': 'Date'})
        return df

    def _remediate_absolute_signs(self, df: pd.DataFrame) -> pd.DataFrame:
        neg_mask = df[self.numeric_cols] < 0
        total_negatives = neg_mask.sum().sum()

        if total_negatives > 0:
            df.loc[:, self.numeric_cols] = df[self.numeric_cols].abs()
        return df

    def _remediate_stochastic_imputation(self, df: pd.DataFrame) -> pd.DataFrame:
        nulls_before = df['Close'].isna().sum()
        if nulls_before == 0:
            return df

        df['Close'] = self._impute_via_brownian_bridge(df['Close'], is_log=True, seed=42).round(2)
        df['Signal'] = self._impute_via_brownian_bridge(df['Signal'], is_log=False, seed=42)

        df['adj_factor'] = (df['Adj Close'] / df['Close']).ffill().bfill()
        is_imputed = df['Open'].isna()
        df.loc[is_imputed, 'Adj Close'] = df.loc[is_imputed, 'Close'] * df.loc[is_imputed, 'adj_factor']

        for col in ['Open', 'High', 'Low']:
            df.loc[is_imputed, col] = df.loc[is_imputed, 'Close']

        df['feed_quality_flag'] = np.where(is_imputed, "STOCHASTIC_BRIDGE_GAP", "GOOD")
        df['signal_quality_flag'] = "VALID"
        if self.audit_log['zero_signal_records']:
            anomalous_dates = list(self.audit_log['zero_signal_records'])
            df.loc[df['Date'].isin(anomalous_dates), 'signal_quality_flag'] = "POTENTIAL_SIGNAL_DROP_FLAT"

        return df

    def _remediate_frozen_feeds(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.audit_log['frozen_closing_blocks']:
            return df

        frozen_dates = [date for block in self.audit_log['frozen_closing_blocks'] for date in block]

        final_freeze_mask = df['Date'].isin(frozen_dates)

        intraday_range = df['High'] - df['Low']
        clean_pool_mask = (~final_freeze_mask) & (intraday_range > 0)
        clean_pool = df[clean_pool_mask]

        E_Z = ((clean_pool['Close'] - clean_pool['Low']) / (clean_pool['High'] - clean_pool['Low'])).mean()

        frozen_lows = df.loc[final_freeze_mask, 'Low']
        frozen_ranges = df.loc[final_freeze_mask, 'High'] - df.loc[final_freeze_mask, 'Low']
        df.loc[final_freeze_mask, 'Close'] = (frozen_lows + (E_Z * frozen_ranges)).round(2)

        adj_factor = (df['Adj Close'] / df['Close']).mask(final_freeze_mask).ffill().bfill()
        df.loc[final_freeze_mask, 'Adj Close'] = df.loc[final_freeze_mask, 'Close'] * adj_factor
        return df

    def _remediate_adj_factor_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.audit_log['corporate_action_adj_factor_anomalies']:
            return df

        df = df.set_index('Date', drop=False)

        for entry in self.audit_log['corporate_action_adj_factor_anomalies']:
            t_date = entry['date']

            if t_date not in df.index:
                continue

            fixed_adj_factor = entry['adj_factor_expected']

            if "Corrupted Raw Close Feed" in entry['root_cause']:
                df.loc[t_date, 'Close'] = df.loc[t_date, 'Adj Close'] / fixed_adj_factor
            else:
                df.loc[t_date, 'Adj Close'] = df.loc[t_date, 'Close'] * fixed_adj_factor

        return df.reset_index(drop=True)

    @staticmethod
    def _remediate_ohlc_bounds(df: pd.DataFrame) -> pd.DataFrame:
        inverted_mask = df['High'] < df['Low']
        if inverted_mask.any():
            true_highs = df.loc[inverted_mask, 'Low']
            true_lows = df.loc[inverted_mask, 'High']
            df.loc[inverted_mask, 'High'] = true_highs
            df.loc[inverted_mask, 'Low'] = true_lows

        df['High'] = df[['Open', 'High', 'Close']].max(axis=1)
        df['Low'] = df[['Open', 'Low', 'Close']].min(axis=1)
        return df

    @staticmethod
    def _impute_via_brownian_bridge(
        series: pd.Series,
        is_log: bool = False,
        seed: int = 42
    ) -> pd.Series:
        """
        Implements a Brownian Bridge simulation across continuous blocks of missing data.
        - Uses Geometric Brownian Bridge if is_log=True (Prices)
        - Uses Linear Brownian Bridge if is_log=False (Signals)
        """
        s = series.copy()
        isna = s.isna()
        if not isna.any():
            return s

        valid_vals = s.dropna()
        if len(valid_vals) < 2:
            return s.ffill().bfill()

        if is_log:
            vol = np.log(valid_vals).diff().dropna().std()
        else:
            vol = valid_vals.diff().dropna().std()

        nan_indices = s[isna].index
        from itertools import groupby
        from operator import itemgetter

        rng = np.random.default_rng(seed)

        for _, g in groupby(enumerate(nan_indices), lambda ix: ix[0] - ix[1]):
            block = list(map(itemgetter(1), g))
            start_idx = block[0] - 1
            end_idx = block[-1] + 1

            if start_idx < 0 or end_idx >= len(s):
                s.iloc[block] = s.ffill().bfill().iloc[block]
                continue

            y0 = s.iloc[start_idx]
            yT = s.iloc[end_idx]
            N = len(block)
            T = N + 1

            if is_log:
                y0 = np.log(y0)
                yT = np.log(yT)

            innovations = rng.normal(0, 1, T)
            W = np.cumsum(innovations)
            W_T = W[-1]

            t_arr = np.arange(1, N + 1)
            W_t = W[:-1]
            B_t = W_t - (t_arr / T) * W_T

            interpolated = y0 + (t_arr / T) * (yT - y0) + vol * B_t

            if is_log:
                interpolated = np.exp(interpolated)

            s.iloc[block] = interpolated

        return s
