"""
CPU Predictive Maintenance — Model Trainer & Predictor
-------------------------------------------------------
Trains an Isolation Forest on collected telemetry to detect anomalies
(early signs of CPU stress / degradation needing hotswap or maintenance).

Install deps:
    pip install pandas scikit-learn matplotlib joblib

Usage:
    python cpu_predictor.py               # Train and evaluate
    python cpu_predictor.py --predict     # Score latest readings
"""

import argparse
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import logging
from datetime import datetime
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from pathlib import Path

# --- CONFIG ---
DB_PATH = "cpu_telemetry.db"
MODEL_PATH = "cpu_anomaly_model.pkl"
SCALER_PATH = "cpu_scaler.pkl"
FEATURES = [
    "cpu_percent",
    "cpu_freq_mhz",
    "memory_percent",
    "memory_used_mb",
    "disk_read_mb",
    "disk_write_mb",
    "net_sent_mb",
    "net_recv_mb",
    "process_count",
    # Rolling features (engineered below)
    "cpu_percent_rolling_mean_5",
    "cpu_percent_rolling_std_5",
    "memory_percent_rolling_mean_5",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_data(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM cpu_telemetry ORDER BY timestamp ASC", conn)
    conn.close()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")
    logging.info(f"Loaded {len(df)} rows from {db_path}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling statistics — key for catching gradual degradation trends."""
    df = df.copy()

    # Rolling mean and std over last 5 readings (N-minute window)
    df["cpu_percent_rolling_mean_5"] = df["cpu_percent"].rolling(5, min_periods=1).mean()
    df["cpu_percent_rolling_std_5"] = df["cpu_percent"].rolling(5, min_periods=1).std().fillna(0)
    df["memory_percent_rolling_mean_5"] = df["memory_percent"].rolling(5, min_periods=1).mean()

    # Rate of change — sudden spikes matter
    df["cpu_percent_delta"] = df["cpu_percent"].diff().fillna(0)

    # Fill any remaining NaNs
    df = df.fillna(df.median(numeric_only=True))
    return df


# ─────────────────────────────────────────────
# 2. ANOMALY LABELING (Unsupervised Bootstrap)
# ─────────────────────────────────────────────

def label_anomalies_with_isolation_forest(df: pd.DataFrame, contamination: float = 0.05):
    """
    Use Isolation Forest to label anomalies in historical data.
    This gives us pseudo-labels to train a more interpretable classifier on.
    
    contamination: expected fraction of anomalous readings (5% default)
    """
    features = [f for f in FEATURES if f in df.columns]
    X = df[features].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    labels = iso.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal

    df = df.copy()
    df["anomaly"] = (labels == -1).astype(int)  # 1 = anomaly, 0 = normal

    n_anomalies = df["anomaly"].sum()
    logging.info(f"Labeled {n_anomalies} anomalies out of {len(df)} readings ({n_anomalies/len(df)*100:.1f}%)")

    return df, scaler


# ─────────────────────────────────────────────
# 3. SUPERVISED TRAINING (for explainability)
# ─────────────────────────────────────────────

def train_random_forest(df: pd.DataFrame, scaler):
    """
    Train a Random Forest on the Isolation Forest labels.
    Gives us feature importance + prediction probabilities.
    """
    features = [f for f in FEATURES if f in df.columns]
    X = df[features].values
    y = df["anomaly"].values

    X_scaled = scaler.transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    logging.info("\n" + classification_report(y_test, y_pred, target_names=["Normal", "Anomaly"]))

    # Feature importance
    importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
    logging.info(f"\nTop features:\n{importances.head(8).to_string()}")

    return clf, importances


# ─────────────────────────────────────────────
# 4. SAVE / LOAD
# ─────────────────────────────────────────────

def save_model(clf, scaler):
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    logging.info(f"Model saved → {MODEL_PATH}")
    logging.info(f"Scaler saved → {SCALER_PATH}")


def load_model():
    clf = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return clf, scaler


# ─────────────────────────────────────────────
# 5. PREDICTION ON NEW DATA
# ─────────────────────────────────────────────

def predict_risk(df: pd.DataFrame, clf, scaler) -> pd.DataFrame:
    """Score latest readings with anomaly probability."""
    features = [f for f in FEATURES if f in df.columns]
    X = df[features].values
    X_scaled = scaler.transform(X)

    proba = clf.predict_proba(X_scaled)[:, 1]  # P(anomaly)
    df = df.copy()
    df["anomaly_probability"] = proba
    df["risk_level"] = pd.cut(
        proba,
        bins=[0, 0.3, 0.6, 1.0],
        labels=["LOW", "MEDIUM", "HIGH"]
    )
    return df


# ─────────────────────────────────────────────
# 6. VISUALIZATION
# ─────────────────────────────────────────────

def plot_results(df: pd.DataFrame, importances: pd.Series):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.spines[:].set_color("#30363d")
        ax.tick_params(colors="#8b949e")
        ax.xaxis.label.set_color("#8b949e")
        ax.yaxis.label.set_color("#8b949e")

    # Plot 1: CPU usage over time with anomalies highlighted
    normal = df[df["anomaly"] == 0]
    anomalies = df[df["anomaly"] == 1]
    axes[0].plot(df.index, df["cpu_percent"], color="#58a6ff", linewidth=1, label="CPU %")
    axes[0].scatter(anomalies.index, anomalies["cpu_percent"], color="#f85149", s=30, zorder=5, label="Anomaly")
    axes[0].set_title("CPU Usage — Anomalies Flagged", color="#e6edf3", fontsize=12)
    axes[0].legend(facecolor="#161b22", labelcolor="#e6edf3")

    # Plot 2: Anomaly probability over time
    if "anomaly_probability" in df.columns:
        axes[1].fill_between(df.index, df["anomaly_probability"], alpha=0.4, color="#f0883e")
        axes[1].plot(df.index, df["anomaly_probability"], color="#f0883e", linewidth=1)
        axes[1].axhline(0.6, color="#f85149", linestyle="--", linewidth=1, label="High risk threshold")
        axes[1].set_title("Anomaly Probability (Maintenance Risk)", color="#e6edf3", fontsize=12)
        axes[1].legend(facecolor="#161b22", labelcolor="#e6edf3")
    else:
        axes[1].set_visible(False)

    # Plot 3: Feature importance
    importances.head(8).plot(kind="barh", ax=axes[2], color="#3fb950")
    axes[2].set_title("Feature Importance (What Drives Anomalies)", color="#e6edf3", fontsize=12)
    axes[2].invert_yaxis()
    axes[2].tick_params(colors="#8b949e")

    plt.tight_layout()
    plt.savefig("cpu_analysis.png", dpi=150, bbox_inches="tight", facecolor="#0d1117")
    logging.info("Plot saved → cpu_analysis.png")
    plt.show()


# ─────────────────────────────────────────────
# 7. SIMULATE DATA (for testing without real data)
# ─────────────────────────────────────────────

def simulate_fleet_data(db_path: str, n_pcs: int = 200, rows_per_pc: int = 100):
    """
    Simulate a fleet of N PCs with different hostnames, roles, and health profiles.
    Each PC gets its own baseline behavior — some are healthy, some are degrading.
    """
    import sqlite3

    logging.info(f"Simulating {n_pcs} PCs × {rows_per_pc} readings = {n_pcs * rows_per_pc} total rows...")

    # PC roles — makes it realistic for a manufacturing/enterprise fleet
    roles = ["workstation", "server", "cnc-controller", "scada-node", "plc-gateway", "hmi-terminal"]
    locations = ["SG-Plant1", "SG-Plant2", "MY-Plant1", "ID-Plant1", "TH-Plant1"]

    # Health profiles — simulates real-world variance across fleet
    profiles = {
        "healthy":    dict(cpu_base=30, cpu_std=8,  mem_base=50, degrading=False),
        "moderate":   dict(cpu_base=55, cpu_std=12, mem_base=65, degrading=False),
        "stressed":   dict(cpu_base=70, cpu_std=15, mem_base=75, degrading=False),
        "degrading":  dict(cpu_base=45, cpu_std=20, mem_base=60, degrading=True),
        "critical":   dict(cpu_base=85, cpu_std=10, mem_base=85, degrading=True),
    }
    profile_weights = [0.40, 0.25, 0.15, 0.12, 0.08]  # 40% healthy, 8% critical

    np.random.seed(42)
    all_rows = []

    for i in range(n_pcs):
        hostname = f"PC-{str(i+1).zfill(3)}"
        role = np.random.choice(roles)
        location = np.random.choice(locations)
        profile_name = np.random.choice(list(profiles.keys()), p=profile_weights)
        profile = profiles[profile_name]

        times = pd.date_range(end=datetime.now(), periods=rows_per_pc, freq="1min")
        cpu_base = profile["cpu_base"]
        mem_base = profile["mem_base"]

        for j in range(rows_per_pc):
            # Degrading PCs get worse over time
            if profile["degrading"]:
                drift = (j / rows_per_pc) * 25
            else:
                drift = 0

            cpu = np.clip(cpu_base + drift + np.random.normal(0, profile["cpu_std"]), 5, 100)
            mem = np.clip(mem_base + drift * 0.4 + np.random.normal(0, 8), 10, 99)

            # Random spike events (1% chance per reading)
            if np.random.rand() < 0.01:
                cpu = np.clip(cpu + np.random.uniform(20, 40), 5, 100)

            all_rows.append({
                "hostname":          hostname,
                "role":              role,
                "location":          location,
                "health_profile":    profile_name,
                "timestamp":         times[j].strftime("%Y-%m-%dT%H:%M:%S"),
                "cpu_percent":       round(float(cpu), 2),
                "cpu_freq_mhz":      round(float(np.random.normal(3200, 300)), 1),
                "cpu_temp_celsius":  round(float(cpu * 0.4 + 28 + np.random.normal(0, 2)), 1),
                "memory_percent":    round(float(mem), 2),
                "memory_used_mb":    round(float(mem / 100 * 32768), 1),
                "memory_available_mb": round(float((100 - mem) / 100 * 32768), 1),
                "disk_read_mb":      round(float(np.random.exponential(5)), 4),
                "disk_write_mb":     round(float(np.random.exponential(3)), 4),
                "net_sent_mb":       round(float(np.random.exponential(2)), 4),
                "net_recv_mb":       round(float(np.random.exponential(8)), 4),
                "process_count":     int(np.random.randint(150, 350)),
                "load_avg_1m":       round(float(cpu / 100 * 4), 2),
                "load_avg_5m":       round(float(cpu / 100 * 3.5), 2),
                "load_avg_15m":      round(float(cpu / 100 * 3), 2),
            })

    df = pd.DataFrame(all_rows)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS cpu_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hostname TEXT,
            role TEXT,
            location TEXT,
            health_profile TEXT,
            timestamp TEXT,
            cpu_percent REAL, cpu_freq_mhz REAL, cpu_temp_celsius REAL,
            memory_percent REAL, memory_used_mb REAL, memory_available_mb REAL,
            disk_read_mb REAL, disk_write_mb REAL,
            net_sent_mb REAL, net_recv_mb REAL,
            process_count INTEGER,
            load_avg_1m REAL, load_avg_5m REAL, load_avg_15m REAL
        )
    """)
    conn.execute("DELETE FROM cpu_telemetry")  # clear old data
    df.to_sql("cpu_telemetry", conn, if_exists="append", index=False)
    conn.close()

    logging.info(f"✅ Fleet simulation complete → {db_path}")
    logging.info(f"   Hostnames: PC-001 to PC-{str(n_pcs).zfill(3)}")
    logging.info(f"   Roles: {roles}")
    logging.info(f"   Locations: {locations}")
    logging.info(f"   Health mix: 40% healthy · 25% moderate · 15% stressed · 12% degrading · 8% critical")


def simulate_data_to_db(db_path: str, n_rows: int = 500):
    """
    Inject synthetic CPU telemetry into the DB so you can test
    the full pipeline before you have real collected data.
    """
    import sqlite3

    logging.info(f"Simulating {n_rows} rows of telemetry...")

    times = pd.date_range(end=datetime.now(), periods=n_rows, freq="1min")
    np.random.seed(42)

    # Mostly normal with injected stress episodes
    cpu = np.random.normal(35, 10, n_rows).clip(5, 100)
    # Inject 3 stress episodes (simulate CPU spikes before failure)
    for spike_start in [100, 250, 420]:
        cpu[spike_start:spike_start+15] = np.random.uniform(85, 100, 15)

    data = pd.DataFrame({
        "timestamp": times.strftime("%Y-%m-%dT%H:%M:%S"),
        "cpu_percent": cpu.round(2),
        "cpu_freq_mhz": np.random.normal(3200, 200, n_rows).clip(800, 4500).round(1),
        "cpu_temp_celsius": (cpu * 0.4 + 30 + np.random.normal(0, 2, n_rows)).round(1),
        "memory_percent": np.random.normal(55, 12, n_rows).clip(10, 99).round(2),
        "memory_used_mb": np.random.normal(12000, 2000, n_rows).clip(2000, 32000).round(1),
        "memory_available_mb": np.random.normal(8000, 1500, n_rows).clip(500, 20000).round(1),
        "disk_read_mb": np.random.exponential(5, n_rows).round(4),
        "disk_write_mb": np.random.exponential(3, n_rows).round(4),
        "net_sent_mb": np.random.exponential(2, n_rows).round(4),
        "net_recv_mb": np.random.exponential(8, n_rows).round(4),
        "process_count": np.random.randint(150, 350, n_rows),
        "load_avg_1m": (cpu / 100 * 4 + np.random.normal(0, 0.3, n_rows)).clip(0).round(2),
        "load_avg_5m": (cpu / 100 * 3.5 + np.random.normal(0, 0.2, n_rows)).clip(0).round(2),
        "load_avg_15m": (cpu / 100 * 3 + np.random.normal(0, 0.1, n_rows)).clip(0).round(2),
    })

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS cpu_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, cpu_percent REAL, cpu_freq_mhz REAL,
            cpu_temp_celsius REAL, memory_percent REAL, memory_used_mb REAL,
            memory_available_mb REAL, disk_read_mb REAL, disk_write_mb REAL,
            net_sent_mb REAL, net_recv_mb REAL, process_count INTEGER,
            load_avg_1m REAL, load_avg_5m REAL, load_avg_15m REAL
        )
    """)
    data.to_sql("cpu_telemetry", conn, if_exists="append", index=False)
    conn.close()
    logging.info(f"Simulated data inserted into {db_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", action="store_true", help="Score latest data with saved model")
    parser.add_argument("--fleet", action="store_true", help="Simulate 200 PCs fleet data")
    args = parser.parse_args()

    if args.fleet:
        simulate_fleet_data(DB_PATH, n_pcs=200, rows_per_pc=100)
    elif args.simulate or not Path(DB_PATH).exists():
        simulate_data_to_db(DB_PATH)

    df = load_data(DB_PATH)
    df = engineer_features(df)

    if args.predict and Path(MODEL_PATH).exists():
        clf, scaler = load_model()
        df = predict_risk(df, clf, scaler)
        high_risk = df[df["risk_level"] == "HIGH"]
        logging.info(f"\n🔴 HIGH RISK readings: {len(high_risk)}")
        print(df[["cpu_percent", "memory_percent", "anomaly_probability", "risk_level"]].tail(20))
    else:
        df, scaler = label_anomalies_with_isolation_forest(df, contamination=0.05)
        clf, importances = train_random_forest(df, scaler)
        save_model(clf, scaler)
        df = predict_risk(df, clf, scaler)
        plot_results(df, importances)
        logging.info("\n✅ Training complete. Run with --predict to score new data.")


if __name__ == "__main__":
    main()
