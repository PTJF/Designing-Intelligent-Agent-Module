import subprocess
import numpy as np
import shutil
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timedelta

BASE_DIR = Path(__file__).resolve().parent

csv_path = str(BASE_DIR / "10years.csv")
export_r_path = str(BASE_DIR / "feature_series_for_r.csv")
chosen_regime_path = str(BASE_DIR / "chosen_regime_features.csv")
R_SCRIPT_PATH = str(BASE_DIR / "Bai_Perron.R")
RSCRIPT_EXE = r"C:\Program Files\R\R-4.4.3\bin\Rscript.exe"
# If this prints None, set the full path manually, e.g.
# RSCRIPT_EXE = r"C:\Program Files\R\R-4.4.1\bin\Rscript.exe"

# ==================================================
# CONFIG
# ==================================================

SYMBOL = "SPY"
END_DATE = datetime.today().strftime("%Y-%m-%d")
START_DATE = (datetime.today() - timedelta(days=365 * 10)).strftime("%Y-%m-%d")

USE_YAHOO_ONLINE = True

# Phase 1: expected number of flagged outliers in the chosen regime
m_expected_phase1 = 1

# Phase 2: 1 false alarm per ~90 observations
target_arl_cusum = 90

# Cooldown candidates for the action layer
COOLDOWN_CANDIDATES = [1, 5, 10, 21, 42, 63]

print("BASE_DIR:", BASE_DIR)
print("csv_path exists:", Path(csv_path).exists(), csv_path)
print("export_r_path parent exists:", Path(export_r_path).parent.exists(), Path(export_r_path).parent)
print("chosen_regime_path parent exists:", Path(chosen_regime_path).parent.exists(), Path(chosen_regime_path).parent)
print("R_SCRIPT_PATH exists:", Path(R_SCRIPT_PATH).exists(), R_SCRIPT_PATH)
print("Using R executable:", RSCRIPT_EXE or "Rscript")
# ==================================================
# Helpers
# ==================================================

def load_data_with_fallback(
    use_online: bool,
    symbol: str,
    start: str,
    end: str,
    local_csv_path: str
) -> pd.DataFrame:
    """
    Try Yahoo Finance first if requested.
    If it fails, fall back to the local CSV.
    Does NOT save/download a CSV when using Yahoo online.
    """
    if use_online:
        try:
            print(f"\nTrying Yahoo Finance online for {symbol} from {start} to {end}...")
            df = load_yahoo_online(symbol, start, end)
            print("Yahoo Finance download successful.")
            return df
        except Exception as e:
            print("\nYahoo Finance failed. Falling back to local CSV.")
            print(f"Reason: {type(e).__name__}: {e}")

    print(f"\nLoading local CSV fallback: {local_csv_path}")
    return load_local_yahoo_csv(local_csv_path)


@dataclass
class FeatureParams:
    # Lookbacks
    window_support: int = 20
    window_atr: int = 14
    window_zscore: int = 20
    pivot_window: int = 5  # For structural slope
    
    # CUSUM Allowances (k) and Thresholds (H)
    # We set k low to avoid "Death by a Thousand Cuts"
    k_dist: float = 0.1
    k_volat: float = 0.5
    k_volume: float = 0.5
    k_slope: float = 0.5
    k_dur_support: float = 0.5
    k_dur_resistance: float = 0.5
    
    # Global alarm threshold
    H_threshold: float = 3.0

# =========================
# CORE MATH & INDICATORS
# =========================

def get_atr(df, window=14):
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Adj Close"].shift()).abs()
    low_close = (df["Low"] - df["Adj Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    # Wilder's Smoothing
    return tr.ewm(alpha=1/window, adjust=False).mean()

def get_zscore(series, window):
    return (series - series.rolling(window).mean()) / (series.rolling(window).std() + 1e-9) # To prevent the denominator become 0

# =========================
# FEATURE ENGINEERING
# =========================

def build_advanced_features(df, params):
    df = df.copy()
    close = df["Adj Close"]
    
    # 1. Volatility Normalized Distance (f_t)
    atr = get_atr(df, params.window_atr)
    support = close.rolling(params.window_support).min().shift(1)
    resistance = close.rolling(params.window_support).max().shift(1)
    
    delta = np.where(close > resistance, close - resistance,
             np.where(close < support, close - support, 0))
    df['dist_norm'] = delta / (atr + 1e-9)

    # 2. ATR Z-Score (Focus on Increases)
    df['atr_z'] = get_zscore(atr, params.window_zscore).clip(lower=0)

    # 3. Volume Z-Score
    df['vol_z'] = get_zscore(df["Volume"], params.window_zscore).clip(lower=0)

    # 4. Structural Slope (MRA Approach)
    # Identify local lows for the "Skeleton"
    is_low = df['Low'] == df['Low'].rolling(window=params.pivot_window*2+1, center=True).min()
    pivot_df = df[is_low].copy()
    pivot_df['idx'] = np.arange(len(df))[is_low]
    pivot_df['slope'] = pivot_df['Low'].diff() / pivot_df['idx'].diff()
    pivot_df['curvature'] = pivot_df['slope'].diff()
    
    # Map back to daily and calculate Z
    df['curvature'] = pivot_df['curvature']
    df['curvature'] = df['curvature'].ffill() 
    df['slope_z'] = get_zscore(df['curvature'], params.window_zscore)

    # --- Feature A: Bearish Persistence (Below Support) ---
    df['is_below'] = (close < support).astype(int)
    df['days_below_count'] = df['is_below'].rolling(window=params.window_support).sum()
    df['z_dur_support'] = get_zscore(df['days_below_count'], params.window_zscore).clip(lower=0)

    # --- Feature B: Bullish Persistence (Above Resistance) ---
    df['is_above'] = (close > resistance).astype(int)
    df['days_above_count'] = df['is_above'].rolling(window=params.window_support).sum()
    df['z_dur_resistance'] = get_zscore(df['days_above_count'], params.window_zscore).clip(lower=0)

    return df.dropna()

def run_one_sided_cusum(x: pd.Series, k: float, h: float) -> tuple[pd.Series, pd.Series]:
    s = 0.0
    stat = []
    alarm = []

    for val in x:
        s = max(0.0, s + val - k)
        a = int(s > h)

        if a == 1:
            s = 0.0

        stat.append(s)
        alarm.append(a)

    return pd.Series(stat, index=x.index), pd.Series(alarm, index=x.index)


def achieved_arl_from_alarms(alarm_series: pd.Series) -> float:
    n_alarms = alarm_series.sum()
    if n_alarms == 0:
        return np.inf
    return len(alarm_series) / n_alarms


def parse_volume(x):
    if pd.isna(x):
        return np.nan

    x = str(x).strip().upper().replace(",", "")

    mult = 1
    if x.endswith("K"):
        mult = 1_000
        x = x[:-1]
    elif x.endswith("M"):
        mult = 1_000_000
        x = x[:-1]
    elif x.endswith("B"):
        mult = 1_000_000_000
        x = x[:-1]

    return float(x) * mult


def load_local_yahoo_csv(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)

    rename_map = {}
    if "Price" in df.columns:
        rename_map["Price"] = "Adj Close"
    if "Vol." in df.columns:
        rename_map["Vol."] = "Volume"

    df = df.rename(columns=rename_map)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for col in ["Adj Close", "Open", "High", "Low"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .pipe(pd.to_numeric, errors="coerce")
            )

    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].apply(parse_volume)

    if "Change %" in df.columns:
        df = df.drop(columns=["Change %"])

    df = df.sort_values("Date").reset_index(drop=True)
    df = df.set_index("Date")

    if "Close" not in df.columns and "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]

    required = ["Open", "High", "Low", "Adj Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValueError("Local CSV loaded but is empty.")

    return df


def load_yahoo_online(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(
        symbol,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False
    )

    if df is None or df.empty:
        raise ValueError(f"No data downloaded for symbol={symbol}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Downloaded data missing columns: {missing}")

    df = df.rename(columns={"Close": "Adj Close"}).copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"

    return df[["Open", "High", "Low", "Adj Close", "Volume"]]


def run_r_regime_selection(
    r_script_path: str,
    rscript_exe: str | None = None
) -> None:
    r_script = Path(r_script_path)

    if not r_script.exists():
        raise FileNotFoundError(f"R script not found: {r_script}")

    exe = rscript_exe or shutil.which("Rscript")
    if exe is None:
        raise FileNotFoundError(
            "Rscript executable not found. "
            "Set RSCRIPT_EXE to the full path of Rscript.exe."
        )

    print("\nRunning R script with:")
    print("Executable:", exe)
    print("Script:", str(r_script.resolve()))
    print("----- R LIVE OUTPUT START -----")

    process = subprocess.Popen(
        [exe, str(r_script.resolve())],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")

    process.wait()

    print("\n----- R LIVE OUTPUT END -----")

    if process.returncode != 0:
        raise RuntimeError(
            f"R script failed with return code {process.returncode}."
        )

def compute_robust_scale(df: pd.DataFrame, cols: list[str], eps: float = 1e-9):
    center = df[cols].median()

    q75 = df[cols].quantile(0.75)
    q25 = df[cols].quantile(0.25)
    iqr = q75 - q25

    mad = (df[cols] - center).abs().median()
    std = df[cols].std(ddof=1)

    scale = pd.Series(index=cols, dtype=float)
    source = pd.Series(index=cols, dtype="object")

    for col in cols:
        if pd.notna(iqr[col]) and iqr[col] > 0:
            scale[col] = iqr[col]
            source[col] = "IQR"
        elif pd.notna(mad[col]) and mad[col] > 0:
            scale[col] = mad[col]
            source[col] = "MAD"
        elif pd.notna(std[col]) and std[col] > 0:
            scale[col] = std[col]
            source[col] = "STD"
        else:
            scale[col] = eps
            source[col] = "EPS"

    return center, scale, source


def prepare_raw_signal(x: pd.Series, feature_name: str, one_sided: list[str], two_sided: list[str]) -> pd.Series:
    if feature_name in one_sided:
        return x.clip(lower=0)
    elif feature_name in two_sided:
        return x
    else:
        raise ValueError(f"{feature_name} not classified as one-sided or two-sided.")


def get_price_series(df_raw: pd.DataFrame, idx: pd.Index) -> pd.Series:
    return df_raw.loc[idx, "Adj Close"]


def apply_cooldown(raw_alarms: pd.Series, days: int) -> pd.Series:
    if days <= 1:
        return raw_alarms.astype(int)

    refined = raw_alarms.astype(int).copy()
    cooldown_counter = 0

    for i in range(len(refined)):
        if cooldown_counter > 0:
            refined.iloc[i] = 1
            cooldown_counter -= 1
        elif refined.iloc[i] == 1:
            cooldown_counter = days - 1

    return refined


def calculate_4_metrics(price: pd.Series, alarm_state: pd.Series):
    rets = price.pct_change().fillna(0)

    # 1 = defensive / out, 0 = invested
    actions = 1 - alarm_state.astype(int)
    strat_rets = actions.shift(1).fillna(1) * rets

    cum_rets = (1 + strat_rets).cumprod()
    mdd = ((cum_rets - cum_rets.cummax()) / (cum_rets.cummax() + 1e-9)).min()
    sharpe = (strat_rets.mean() * 252) / (strat_rets.std() * np.sqrt(252) + 1e-9)

    lat = []
    peaks = price[(price > price.shift(1)) & (price > price.shift(-1))]
    for p in peaks.index:
        fut = alarm_state.loc[p:].head(10)
        if fut.any():
            idx_alarm = fut[fut == 1].index[0]
            lat.append((idx_alarm - p).days)

    turnover = actions.diff().abs().sum() / (len(price) / 252)

    return {
        "MDD": mdd,
        "Sharpe": sharpe,
        "Latency": np.mean(lat) if lat else 0.0,
        "Turnover": turnover,
    }


# ==================================================
# 1. Load data
# ==================================================
df_raw = load_data_with_fallback(
    use_online=USE_YAHOO_ONLINE,
    symbol=SYMBOL,
    start=START_DATE,
    end=END_DATE,
    local_csv_path=csv_path
)

print(df_raw.shape)
print(df_raw.head())
print(df_raw.dtypes)


# ==================================================
# 2. Build features
# ==================================================

features_df = build_advanced_features(df_raw, FeatureParams()).dropna()

feature_cols = [
    "dist_norm",
    "atr_z",
    "vol_z",
    "slope_z",
    "z_dur_support",
    "z_dur_resistance"
]

one_sided = [
    "atr_z",
    "vol_z",
    "z_dur_support",
    "z_dur_resistance"
]

two_sided = [
    "dist_norm",
    "slope_z"
]

missing_cols = [c for c in feature_cols if c not in features_df.columns]
if missing_cols:
    raise ValueError(f"Missing expected feature columns in features_df: {missing_cols}")


# ==================================================
# 3. Train / Test split (FRACTION-BASED)
# ==================================================

train_frac = 0.90

split_idx = int(train_frac * len(features_df))

train_df = features_df.iloc[:split_idx].copy()
test_df = features_df.iloc[split_idx:].copy()

print("\nTrain range:")
print(train_df.index.min(), "to", train_df.index.max(), "|", train_df.shape)

print("\nTest range:")
print(test_df.index.min(), "to", test_df.index.max(), "|", test_df.shape)


# ==================================================
# 4. Export training set for R
# ==================================================

export_df = train_df.reset_index()
export_df.to_csv(export_r_path, index=False)

print("\nExported TRAINING features for R:")
print(export_r_path)
print(export_df.head())


# ==================================================
# 5. Run R regime selection automatically
# ==================================================

run_r_regime_selection(
    r_script_path=R_SCRIPT_PATH,
    rscript_exe=RSCRIPT_EXE
)

regime_file = Path(chosen_regime_path)
if not regime_file.exists():
    raise FileNotFoundError(
        f"{chosen_regime_path} not found after running R script."
    )


# ==================================================
# 6. Load chosen regime from R as Phase 1
#    Phase 2 is the untouched TEST set
# ==================================================

phase1 = pd.read_csv(chosen_regime_path)
date_col = phase1.columns[0]
phase1[date_col] = pd.to_datetime(phase1[date_col])
phase1 = phase1.set_index(date_col).sort_index()

missing_phase1_cols = [c for c in feature_cols if c not in phase1.columns]
if missing_phase1_cols:
    raise ValueError(f"Chosen regime file is missing columns: {missing_phase1_cols}")

phase1 = phase1[feature_cols].copy()
phase2 = test_df[feature_cols].copy()

print("\nChosen Phase 1 range:")
print(phase1.index.min(), "to", phase1.index.max(), "|", phase1.shape)

print("\nPhase 2 range:")
print(phase2.index.min(), "to", phase2.index.max(), "|", phase2.shape)

if phase1.empty:
    raise ValueError("Phase 1 loaded from chosen_regime_features.csv is empty.")

if phase2.empty:
    raise ValueError("Phase 2 is empty.")


# ==================================================
# 7. Diagnostics on chosen Phase 1 regime
# ==================================================

median_df = pd.DataFrame({
    "Median": phase1[feature_cols].median(),
    "Mean": phase1[feature_cols].mean(),
    "Std": phase1[feature_cols].std()
})
print("\nPhase 1 median/mean/std:")
print(median_df)

for col in feature_cols:
    plt.figure()
    stats.probplot(phase1[col].dropna(), dist="norm", plot=plt)
    plt.title(f"Phase 1 QQ Plot: {col}")
    plt.show()

sns.pairplot(phase1[feature_cols].dropna())
plt.show()


# ==================================================
# 8. Phase 1 robust baseline (for Shewhart cleaning only)
# ==================================================

center, scale, scale_source = compute_robust_scale(phase1, feature_cols)

print("\nPhase 1 scale source:")
print(scale_source)

print("\nPhase 1 scale values:")
print(scale)

Z1 = (phase1[feature_cols] - center) / scale


# ==================================================
# 9. Phase 1 Shewhart only (outlier removal)
#    p0 = 1 / n_phase1
# ==================================================

n_phase1 = len(phase1)
p0_shewhart = m_expected_phase1 / n_phase1
target_arl_shewhart = n_phase1 / m_expected_phase1

print("\nPhase 1 Shewhart calibration:")
print("Phase 1 length:", n_phase1)
print("Expected flagged points:", m_expected_phase1)
print("Implied p0:", p0_shewhart)
print("Implied ARL0:", target_arl_shewhart)

phase1_alarm_cols = []
shewhart_thresholds = {}

for col in one_sided:
    signal_col = Z1[col].clip(lower=0)
    threshold = signal_col.quantile(1 - p0_shewhart)

    shewhart_thresholds[col] = {"upper": threshold}

    alarm_name = f"{col}_shewhart_alarm"
    phase1[alarm_name] = (signal_col > threshold).astype(int)
    phase1_alarm_cols.append(alarm_name)

for col in two_sided:
    upper = Z1[col].quantile(1 - p0_shewhart / 2)
    lower = Z1[col].quantile(p0_shewhart / 2)

    shewhart_thresholds[col] = {"upper": upper, "lower": lower}

    phase1[f"{col}_shewhart_upper_alarm"] = (Z1[col] > upper).astype(int)
    phase1[f"{col}_shewhart_lower_alarm"] = (Z1[col] < lower).astype(int)
    phase1[f"{col}_shewhart_alarm"] = (
        phase1[f"{col}_shewhart_upper_alarm"] |
        phase1[f"{col}_shewhart_lower_alarm"]
    ).astype(int)

    phase1_alarm_cols.append(f"{col}_shewhart_alarm")

print("\nPhase 1 Shewhart thresholds:")
for col, th in shewhart_thresholds.items():
    print(col, th)


# ==================================================
# 10. Phase 1 Shewhart plots (before cleaning)
# ==================================================

phase1["any_shewhart_alarm"] = phase1[phase1_alarm_cols].max(axis=1)

phase1_price = get_price_series(df_raw, phase1.index)

plt.figure(figsize=(12, 5))
plt.plot(phase1_price.index, phase1_price.values, label="Phase 1 Price")

flagged_idx = phase1.index[phase1["any_shewhart_alarm"] == 1]
flagged_price = get_price_series(df_raw, flagged_idx)

plt.scatter(
    flagged_price.index,
    flagged_price.values,
    color="red",
    label="Flagged by Phase 1 Shewhart"
)

plt.title("Phase 1 Price with Shewhart-Flagged Points")
plt.legend()
plt.show()

for col in one_sided:
    plt.figure(figsize=(12, 4))

    signal_col = Z1[col].clip(lower=0)
    threshold = shewhart_thresholds[col]["upper"]
    alarm_col = f"{col}_shewhart_alarm"

    plt.plot(phase1.index, signal_col, label=f"{col} signal")
    plt.axhline(threshold, color="red", linestyle="--", label="Threshold")

    alarm_idx = phase1.index[phase1[alarm_col] == 1]
    plt.scatter(alarm_idx, signal_col.loc[alarm_idx], color="red", label="Flagged")

    plt.title(f"Phase 1 Shewhart (One-Sided): {col}")
    plt.legend()
    plt.show()

for col in two_sided:
    plt.figure(figsize=(12, 4))

    upper = shewhart_thresholds[col]["upper"]
    lower = shewhart_thresholds[col]["lower"]

    plt.plot(phase1.index, Z1[col], label=f"{col} signal")
    plt.axhline(upper, color="red", linestyle="--", label="Upper threshold")
    plt.axhline(lower, color="purple", linestyle="--", label="Lower threshold")

    upper_alarm_idx = phase1.index[phase1[f"{col}_shewhart_upper_alarm"] == 1]
    lower_alarm_idx = phase1.index[phase1[f"{col}_shewhart_lower_alarm"] == 1]

    plt.scatter(upper_alarm_idx, Z1.loc[upper_alarm_idx, col], color="red", label="Upper flagged")
    plt.scatter(lower_alarm_idx, Z1.loc[lower_alarm_idx, col], color="purple", label="Lower flagged")

    plt.title(f"Phase 1 Shewhart (Two-Sided): {col}")
    plt.legend()
    plt.show()

phase1_clean = phase1[phase1["any_shewhart_alarm"] == 0].copy()

print("\nOriginal Phase 1 size:", len(phase1))
print("Clean Phase 1 size:", len(phase1_clean))


# ==================================================
# 11. Clean Phase 1 baseline estimation
# ==================================================

center_clean, scale_clean, scale_source_clean = compute_robust_scale(
    phase1_clean, feature_cols
)

print("\nClean Phase 1 center:")
print(center_clean)

print("\nClean Phase 1 scale:")
print(scale_clean)

print("\nClean Phase 1 scale source:")
print(scale_source_clean)

scale_report = pd.DataFrame({
    "Center": center_clean,
    "Scale": scale_clean,
    "Scale_Source": scale_source_clean
})
print("\nClean Phase 1 baseline summary:")
print(scale_report)


# ==================================================
# 12. Phase 1 CUSUM calibration on RAW values
# ==================================================

print("\nPhase 2 target ARL (design choice):", target_arl_cusum)

cusum_params = {}

phase1_clean_signal = pd.DataFrame(index=phase1_clean.index)

for col in feature_cols:
    phase1_clean_signal[col] = prepare_raw_signal(
        phase1_clean[col], col, one_sided, two_sided
    )

for col in one_sided:
    x = phase1_clean_signal[col]

    x_nonzero = x[x > 0]
    if len(x_nonzero) == 0:
        candidate_k = np.array([0.1])
    else:
        candidate_k = x_nonzero.quantile([0.25, 0.50, 0.75]).values
        candidate_k = np.maximum(candidate_k, 0.1)

    max_h = max(20, float(x.max()) * 20) if len(x) > 0 else 20
    candidate_h = np.linspace(0.1, max_h, 2000)

    best = None
    best_err = np.inf

    for k in candidate_k:
        for h in candidate_h:
            _, alarms = run_one_sided_cusum(x, k, h)
            arl = achieved_arl_from_alarms(alarms)
            err = abs(arl - target_arl_cusum)

            if err < best_err:
                best_err = err
                best = (k, h, arl)

    cusum_params[col] = {
        "type": "one_sided",
        "k": best[0],
        "h": best[1],
        "achieved_arl": best[2]
    }

for col in two_sided:
    z = phase1_clean_signal[col]
    print(f"\n{col} positive nonzero count:", (z.clip(lower=0) > 0).sum())
    print(f"{col} negative nonzero count:", ((-z).clip(lower=0) > 0).sum())

    pos = z.clip(lower=0)
    neg = (-z).clip(lower=0)

    pos_nonzero = pos[pos > 0]
    neg_nonzero = neg[neg > 0]

    # positive side
    if len(pos_nonzero) == 0:
        cusum_params[col] = {
            "type": "two_sided",
            "k_pos": np.nan,
            "h_pos": np.inf,
            "arl_pos": np.inf,
            "k_neg": np.nan,
            "h_neg": np.inf,
            "arl_neg": np.inf
        }
        continue

    candidate_k_pos = pos_nonzero.quantile([0.25, 0.50, 0.75]).values
    candidate_k_pos = np.maximum(candidate_k_pos, 0.1)

    max_h_pos = max(20, float(pos.max()) * 20) if len(pos) > 0 else 20
    candidate_h_pos = np.linspace(0.1, max_h_pos, 2000)

    best_pos = None
    best_pos_err = np.inf

    for k in candidate_k_pos:
        for h in candidate_h_pos:
            _, alarms = run_one_sided_cusum(pos, k, h)
            arl = achieved_arl_from_alarms(alarms)
            err = abs(arl - target_arl_cusum)

            if err < best_pos_err:
                best_pos_err = err
                best_pos = (k, h, arl)

    # negative side
    if len(neg_nonzero) == 0:
        best_neg = (np.nan, np.inf, np.inf)
    else:
        candidate_k_neg = neg_nonzero.quantile([0.25, 0.50, 0.75]).values
        candidate_k_neg = np.maximum(candidate_k_neg, 0.1)

        max_h_neg = max(20, float(neg.max()) * 20) if len(neg) > 0 else 20
        candidate_h_neg = np.linspace(0.1, max_h_neg, 2000)

        best_neg = None
        best_neg_err = np.inf

        for k in candidate_k_neg:
            for h in candidate_h_neg:
                _, alarms = run_one_sided_cusum(neg, k, h)
                arl = achieved_arl_from_alarms(alarms)
                err = abs(arl - target_arl_cusum)

                if err < best_neg_err:
                    best_neg_err = err
                    best_neg = (k, h, arl)

        if best_neg is None:
            best_neg = (np.nan, np.inf, np.inf)

    cusum_params[col] = {
        "type": "two_sided",
        "k_pos": best_pos[0],
        "h_pos": best_pos[1],
        "arl_pos": best_pos[2],
        "k_neg": best_neg[0],
        "h_neg": best_neg[1],
        "arl_neg": best_neg[2]
    }

print("\nCUSUM parameters:")
for col, params in cusum_params.items():
    print(col, params)


# ==================================================
# 13. Phase 2 = CUSUM only on RAW values
# ==================================================

phase2_signal = pd.DataFrame(index=phase2.index)

for col in feature_cols:
    phase2_signal[col] = prepare_raw_signal(
        phase2[col], col, one_sided, two_sided
    )

for col in one_sided:
    k = cusum_params[col]["k"]
    h = cusum_params[col]["h"]

    stat, alarm = run_one_sided_cusum(phase2_signal[col], k, h)

    phase2[f"{col}_cusum_stat"] = stat
    phase2[f"{col}_cusum_alarm"] = alarm

for col in two_sided:
    params = cusum_params[col]

    # positive side
    if np.isfinite(params["h_pos"]) and pd.notna(params["k_pos"]):
        stat_pos, alarm_pos = run_one_sided_cusum(
            phase2_signal[col].clip(lower=0), params["k_pos"], params["h_pos"]
        )
    else:
        stat_pos = pd.Series(0.0, index=phase2.index)
        alarm_pos = pd.Series(0, index=phase2.index)

    # negative side
    if np.isfinite(params["h_neg"]) and pd.notna(params["k_neg"]):
        stat_neg, alarm_neg = run_one_sided_cusum(
            (-phase2_signal[col]).clip(lower=0), params["k_neg"], params["h_neg"]
        )
    else:
        stat_neg = pd.Series(0.0, index=phase2.index)
        alarm_neg = pd.Series(0, index=phase2.index)

    phase2[f"{col}_cusum_stat_pos"] = stat_pos
    phase2[f"{col}_cusum_stat_neg"] = stat_neg
    phase2[f"{col}_cusum_alarm_pos"] = alarm_pos
    phase2[f"{col}_cusum_alarm_neg"] = alarm_neg
    phase2[f"{col}_cusum_alarm"] = (alarm_pos | alarm_neg).astype(int)

phase2["any_cusum_alarm"] = phase2[[f"{col}_cusum_alarm" for col in feature_cols]].max(axis=1)


# ==================================================
# 13A. Cooldown tuning on top of detector output
# ==================================================

phase2_price = get_price_series(df_raw, phase2.index)
raw_agent_prediction = phase2["any_cusum_alarm"].astype(int)

tune_results = []
for d in COOLDOWN_CANDIDATES:
    pred = apply_cooldown(raw_agent_prediction, d)
    perf = calculate_4_metrics(phase2_price, pred)
    tune_results.append({
        "days": d,
        "MDD": perf["MDD"],
        "Sharpe": perf["Sharpe"],
        "Latency": perf["Latency"],
        "Turnover": perf["Turnover"],
    })

tuning_df = pd.DataFrame(tune_results)

safe_zone = tuning_df[tuning_df["MDD"] > -0.25]
best_row = (
    safe_zone.loc[safe_zone["Sharpe"].idxmax()]
    if not safe_zone.empty
    else tuning_df.loc[tuning_df["Sharpe"].idxmax()]
)

best_days = int(best_row["days"])
final_prediction = apply_cooldown(raw_agent_prediction, best_days)

# Count alarm episode starts
total_alarm_rings = (final_prediction.diff() == 1).sum()


# ==================================================
# 14. Optional diagnostic plots
# ==================================================

for col in one_sided:
    plt.figure(figsize=(12, 4))
    plt.plot(phase2.index, phase2[f"{col}_cusum_stat"], label=f"{col} CUSUM")
    plt.axhline(cusum_params[col]["h"], color="red", linestyle="--", label="CUSUM h")
    plt.title(f"Phase 2 One-Sided CUSUM: {col}")
    plt.legend()
    plt.show()

for col in two_sided:
    plt.figure(figsize=(12, 4))
    plt.plot(phase2.index, phase2[f"{col}_cusum_stat_pos"], label=f"{col} CUSUM +")
    plt.plot(phase2.index, phase2[f"{col}_cusum_stat_neg"], label=f"{col} CUSUM -")
    plt.axhline(cusum_params[col]["h_pos"], color="red", linestyle="--", label="h+")
    plt.axhline(cusum_params[col]["h_neg"], color="purple", linestyle="--", label="h-")
    plt.title(f"Phase 2 Two-Sided CUSUM: {col}")
    plt.legend()
    plt.show()


# ==================================================
# 15. Final performance summary
# ==================================================
print("\n" + "=" * 50)
print("FINAL PERFORMANCE SUMMARY")
print("=" * 50)
print(f"Selected Cooldown:      {best_days} trading days")
print(f"Total Alarm Rings:      {total_alarm_rings} times")
print(f"Annualized Turnover:    {best_row['Turnover']:.2f}")
print(f"Sharpe Ratio:           {best_row['Sharpe']:.2f}")
print(f"Max Drawdown (MDD):     {best_row['MDD']:.2%}")
print(f"Avg Detection Latency:  {best_row['Latency']:.2f} days")
print("=" * 50)


# ==================================================
# 16. Final visualization
# ==================================================
plt.figure(figsize=(12, 5))
plt.plot(phase2_price.index, phase2_price.values, label="Price")

alarm_idx = final_prediction[final_prediction == 1].index
alarm_price = phase2_price.loc[alarm_idx]

plt.scatter(alarm_idx, alarm_price.values, color="red", label=f"Alarm Active (Cooldown={best_days}d)")
plt.title("Phase 2 Price with Cooldown-Adjusted Alarm State")
plt.legend()
plt.show()