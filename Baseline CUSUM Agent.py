# ==================================================
# BASELINE CUSUM AGENT (USES R-SELECTED REGIME)
# ==================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import warnings

from pathlib import Path

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.ERROR)

# ==================================================
# 1. CONFIG
# ==================================================
BASE_DIR = Path(__file__).resolve().parent

csv_path = str(BASE_DIR / "6years.csv")
regime_path = str(BASE_DIR / "chosen_regime_features.csv")

target_arl_cusum = 90
COOLDOWN_CANDIDATES = [1, 5, 10, 21, 42, 63]

# ==================================================
# 2. CLASSIC CUSUM AGENT
# ==================================================
class ClassicCUSUMAgent:
    def __init__(self, mu0, k, h_low, h_high, cooldown_days):
        self.mu0 = mu0
        self.k = k
        self.h_low = h_low
        self.h_high = h_high
        self.cooldown_days = int(cooldown_days)

        self.S = 0.0
        self.cooldown_counter = 0
        self.last_action = 1.0

    def act(self, ret):
        x_t = ret ** 2

        # CUSUM update
        self.S = max(0.0, self.S + (x_t - self.mu0 - self.k))

        triggered = 1 if self.S > self.h_low else 0

        if triggered:
            current_s = self.S
            self.S = 0.0
            self.cooldown_counter = self.cooldown_days

            if current_s > self.h_high:
                self.last_action = 0.0
            else:
                self.last_action = 0.5

        is_in_cooldown = 1 if self.cooldown_counter > 0 else 0

        if self.cooldown_counter > 0:
            action = self.last_action
            self.cooldown_counter -= 1
        else:
            action = 1.0
            self.last_action = 1.0

        return action, is_in_cooldown


# ==================================================
# 3. HELPERS
# ==================================================
def compute_arl(predictions):
    events = (pd.Series(predictions).diff() == 1).sum()
    if events == 0:
        return np.inf
    return len(predictions) / events


def calculate_4_metrics(price, actions, predictions):
    returns = price.pct_change().fillna(0)
    strat_returns = pd.Series(actions, index=price.index).shift(1).fillna(0) * returns

    cum_prod = (1 + strat_returns).cumprod()
    mdd = ((cum_prod - cum_prod.cummax()) / (cum_prod.cummax() + 1e-9)).min()
    sharpe = (strat_returns.mean() * 252) / (strat_returns.std() * np.sqrt(252) + 1e-9)

    # Latency
    lat = []
    is_peak = (price == price.rolling(window=11, center=True).max())
    peak_dates = price.index[is_peak]

    y_pred_series = pd.Series(predictions, index=price.index)

    for p_date in peak_dates:
        window_end = p_date + pd.Timedelta(days=10)
        mask = (y_pred_series.index >= p_date) & (y_pred_series.index <= window_end)
        alarms = y_pred_series[mask][y_pred_series[mask] == 1]

        if not alarms.empty:
            lat.append((alarms.index[0] - p_date).days)

    turnover = pd.Series(actions).diff().abs().sum() / (len(price) / 252)

    return {
        "MDD": mdd,
        "Sharpe": sharpe,
        "Latency": np.mean(lat) if lat else 0,
        "Turnover": turnover
    }


def load_local_yahoo_csv(filepath):
    df = pd.read_csv(filepath)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    price_col = "Adj Close" if "Adj Close" in df.columns else "Price"
    df = df.rename(columns={price_col: "Adj Close"})

    df["Adj Close"] = df["Adj Close"].astype(str).str.replace(",", "").astype(float)

    return df.sort_values("Date").set_index("Date")


# ==================================================
# 4. MAIN EXECUTION
# ==================================================
if __name__ == "__main__":

    # -----------------------------
    # Load raw data
    # -----------------------------
    df_raw = load_local_yahoo_csv(csv_path)
    returns_full = df_raw['Adj Close'].pct_change().dropna()

    # -----------------------------
    # Load regime from R
    # -----------------------------
    regime_df = pd.read_csv(regime_path, parse_dates=[0])
    regime_df.set_index(regime_df.columns[0], inplace=True)

    # Use SAME regime for calibration
    train_ret = returns_full.loc[regime_df.index]

    print("\nTraining regime (from R):")
    print(train_ret.index.min(), "to", train_ret.index.max(), "|", len(train_ret))

    # -----------------------------
    # Define test period (last 1 year)
    # -----------------------------
    end_date = returns_full.index.max()
    test_start = end_date - pd.DateOffset(years=1)

    test_ret = returns_full.loc[returns_full.index >= test_start]

    print("\nTest period:")
    print(test_ret.index.min(), "to", test_ret.index.max(), "|", len(test_ret))

    # -----------------------------
    # Estimate baseline variance
    # -----------------------------
    mu0 = np.mean(train_ret ** 2)

    # -----------------------------
    # OPTUNA TUNING
    # -----------------------------
    def objective(trial):

        k_mult = trial.suggest_float("k_mult", 0.0, 1.5)
        h_low_mult = trial.suggest_float("h_low_mult", 0.5, 100.0)
        h_high_mult = trial.suggest_float("h_high_mult", h_low_mult, 150.0)

        cooldown = trial.suggest_categorical("cooldown_days", COOLDOWN_CANDIDATES)

        agent = ClassicCUSUMAgent(
            mu0,
            k_mult * mu0,
            h_low_mult * mu0,
            h_high_mult * mu0,
            cooldown
        )

        preds = [agent.act(r)[1] for r in train_ret]

        achieved_arl = compute_arl(preds)

        return -abs(achieved_arl - target_arl_cusum)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=300)

    best = study.best_params

    # -----------------------------
    # FINAL TEST
    # -----------------------------
    test_agent = ClassicCUSUMAgent(
        mu0,
        best['k_mult'] * mu0,
        best['h_low_mult'] * mu0,
        best['h_high_mult'] * mu0,
        best['cooldown_days']
    )

    test_actions, test_preds = [], []

    for r in test_ret:
        a, p = test_agent.act(r)
        test_actions.append(a)
        test_preds.append(p)

    price_series = df_raw.loc[test_ret.index, 'Adj Close']

    perf = calculate_4_metrics(price_series, test_actions, test_preds)
    total_alarms = (pd.Series(test_preds).diff() == 1).sum()

    # -----------------------------
    # RESULTS
    # -----------------------------
    print("\n" + "=" * 50)
    print("BASELINE CUSUM (USING SAME REGIME)")
    print("=" * 50)
    print(f"Optimal Cooldown:      {best['cooldown_days']} days")
    print(f"Total Alarm Rings:     {total_alarms}")
    print("-" * 50)
    print(f"Max Drawdown (MDD):    {perf['MDD']:.2%}")
    print(f"Sharpe Ratio:          {perf['Sharpe']:.2f}")
    print(f"Turnover:              {perf['Turnover']:.2f}")
    print(f"Latency:               {perf['Latency']:.2f} days")
    print("=" * 50)

    # -----------------------------
    # VISUALIZATION
    # -----------------------------
    plt.figure(figsize=(14, 6))
    plt.plot(price_series.index, price_series.values, alpha=0.5)

    for i in range(1, len(test_actions)):
        if test_actions[i] < 1.0:
            color = 'red' if test_actions[i] == 0.0 else 'orange'
            plt.scatter(price_series.index[i], price_series.values[i], color=color, s=15)

    plt.title("Baseline CUSUM (Same Regime)")
    plt.show()