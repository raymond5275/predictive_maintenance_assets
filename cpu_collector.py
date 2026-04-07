"""
CPU Telemetry Collector
-----------------------
Captures CPU metrics every N minutes and logs to SQLite.
Run this continuously — it builds the dataset you'll train on.

Install deps:
    pip install psutil pandas

Usage:
    python cpu_collector.py
"""

import psutil
import sqlite3
import pandas as pd
import time
import logging
from datetime import datetime

# --- CONFIG ---
DB_PATH = "cpu_telemetry.db"
INTERVAL_SECONDS = 60        # Capture every 60 seconds (adjust as needed)
LOG_FILE = "collector.log"

# --- LOGGING ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

def init_db(db_path: str):
    """Create the telemetry table if it doesn't exist."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS cpu_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            cpu_percent REAL,
            cpu_freq_mhz REAL,
            cpu_temp_celsius REAL,
            memory_percent REAL,
            memory_used_mb REAL,
            memory_available_mb REAL,
            disk_read_mb REAL,
            disk_write_mb REAL,
            net_sent_mb REAL,
            net_recv_mb REAL,
            process_count INTEGER,
            load_avg_1m REAL,
            load_avg_5m REAL,
            load_avg_15m REAL
        )
    """)
    conn.commit()
    conn.close()
    logging.info(f"Database initialized at {db_path}")


def get_cpu_temp():
    """Try to read CPU temperature. Returns None if not available on this OS."""
    try:
        temps = psutil.sensors_temperatures()
        if not temps:
            return None
        # Try common sensor names
        for key in ["coretemp", "cpu_thermal", "k10temp", "acpitz"]:
            if key in temps:
                return temps[key][0].current
        # Fall back to first available
        first_key = next(iter(temps))
        return temps[first_key][0].current
    except (AttributeError, Exception):
        return None  # Not available on Windows without additional libraries


def collect_snapshot(prev_disk_io, prev_net_io):
    """Collect one snapshot of CPU and system metrics."""
    timestamp = datetime.now().isoformat()

    # CPU
    cpu_percent = psutil.cpu_percent(interval=1)
    cpu_freq = psutil.cpu_freq()
    cpu_freq_mhz = cpu_freq.current if cpu_freq else None
    cpu_temp = get_cpu_temp()

    # Memory
    mem = psutil.virtual_memory()
    memory_percent = mem.percent
    memory_used_mb = mem.used / (1024 ** 2)
    memory_available_mb = mem.available / (1024 ** 2)

    # Disk I/O (delta since last reading)
    disk_io = psutil.disk_io_counters()
    if prev_disk_io and disk_io:
        disk_read_mb = (disk_io.read_bytes - prev_disk_io.read_bytes) / (1024 ** 2)
        disk_write_mb = (disk_io.write_bytes - prev_disk_io.write_bytes) / (1024 ** 2)
    else:
        disk_read_mb = 0.0
        disk_write_mb = 0.0

    # Network I/O (delta)
    net_io = psutil.net_io_counters()
    if prev_net_io and net_io:
        net_sent_mb = (net_io.bytes_sent - prev_net_io.bytes_sent) / (1024 ** 2)
        net_recv_mb = (net_io.bytes_recv - prev_net_io.bytes_recv) / (1024 ** 2)
    else:
        net_sent_mb = 0.0
        net_recv_mb = 0.0

    # Processes
    process_count = len(psutil.pids())

    # Load averages (not available on Windows — returns (0,0,0))
    try:
        load_avg = psutil.getloadavg()
        load_avg_1m, load_avg_5m, load_avg_15m = load_avg
    except AttributeError:
        load_avg_1m = load_avg_5m = load_avg_15m = None

    snapshot = {
        "timestamp": timestamp,
        "cpu_percent": cpu_percent,
        "cpu_freq_mhz": cpu_freq_mhz,
        "cpu_temp_celsius": cpu_temp,
        "memory_percent": memory_percent,
        "memory_used_mb": round(memory_used_mb, 2),
        "memory_available_mb": round(memory_available_mb, 2),
        "disk_read_mb": round(disk_read_mb, 4),
        "disk_write_mb": round(disk_write_mb, 4),
        "net_sent_mb": round(net_sent_mb, 4),
        "net_recv_mb": round(net_recv_mb, 4),
        "process_count": process_count,
        "load_avg_1m": load_avg_1m,
        "load_avg_5m": load_avg_5m,
        "load_avg_15m": load_avg_15m,
    }

    return snapshot, disk_io, net_io


def insert_snapshot(db_path: str, snapshot: dict):
    """Insert a snapshot into the database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO cpu_telemetry (
            timestamp, cpu_percent, cpu_freq_mhz, cpu_temp_celsius,
            memory_percent, memory_used_mb, memory_available_mb,
            disk_read_mb, disk_write_mb, net_sent_mb, net_recv_mb,
            process_count, load_avg_1m, load_avg_5m, load_avg_15m
        ) VALUES (
            :timestamp, :cpu_percent, :cpu_freq_mhz, :cpu_temp_celsius,
            :memory_percent, :memory_used_mb, :memory_available_mb,
            :disk_read_mb, :disk_write_mb, :net_sent_mb, :net_recv_mb,
            :process_count, :load_avg_1m, :load_avg_5m, :load_avg_15m
        )
    """, snapshot)
    conn.commit()
    conn.close()


def export_to_csv(db_path: str, csv_path: str = "cpu_telemetry_export.csv"):
    """Export the full telemetry table to CSV for model training."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM cpu_telemetry", conn)
    conn.close()
    df.to_csv(csv_path, index=False)
    logging.info(f"Exported {len(df)} rows to {csv_path}")
    return df


def main():
    logging.info("=== CPU Telemetry Collector Started ===")
    logging.info(f"Capturing every {INTERVAL_SECONDS} seconds → {DB_PATH}")

    init_db(DB_PATH)

    prev_disk_io = None
    prev_net_io = None
    row_count = 0

    while True:
        try:
            snapshot, prev_disk_io, prev_net_io = collect_snapshot(prev_disk_io, prev_net_io)
            insert_snapshot(DB_PATH, snapshot)
            row_count += 1

            logging.info(
                f"[Row {row_count}] CPU: {snapshot['cpu_percent']:.1f}% | "
                f"MEM: {snapshot['memory_percent']:.1f}% | "
                f"Temp: {snapshot['cpu_temp_celsius']}°C | "
                f"Procs: {snapshot['process_count']}"
            )

        except Exception as e:
            logging.error(f"Collection error: {e}")

        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
