# Snort Data Pipeline Guide
### Making Snort Alert Logs Usable by an AI/ML Model

**Project:** AI-Based Intrusion Detection and Prevention System (IDPS)  
**Module:** Data Collection, Preprocessing & Normalization  
**Team:** 23k-0522 Lintah Farhan · 23k-0925 Momina Naeem · 23k-0548 M. Taaha  
**Language:** Python 3.x · Libraries: pandas, numpy, scikit-learn, joblib

---

## Table of Contents

1. [Overview](#1-overview)
2. [The Full Pipeline at a Glance](#2-the-full-pipeline-at-a-glance)
3. [Step 0 — Configure Snort to Write Structured Logs](#3-step-0--configure-snort-to-write-structured-logs)
4. [Step 1 — Parse the Alert Log into a DataFrame](#4-step-1--parse-the-alert-log-into-a-dataframe)
5. [Step 2 — Data Cleaning](#5-step-2--data-cleaning)
6. [Step 3 — Feature Engineering](#6-step-3--feature-engineering)
7. [Step 4 — Normalization](#7-step-4--normalization)
8. [Step 5 — Save Outputs](#8-step-5--save-outputs)
9. [Step 6 — Live Inference Pipeline](#9-step-6--live-inference-pipeline)
10. [Complete Script (All-in-One)](#10-complete-script-all-in-one)
11. [Using the Benchmark Datasets (NSL-KDD / CICIDS2017)](#11-using-the-benchmark-datasets-nsl-kdd--cicids2017)
12. [Common Mistakes & How to Fix Them](#12-common-mistakes--how-to-fix-them)
13. [Connecting to the Full IDPS System](#13-connecting-to-the-full-idps-system)

---

## 1. Overview

### What This Module Does

Your IDPS project has four main components working together:

```
Network Traffic
      ↓
   [ Snort ]            ← Watches packets, fires alerts on rule matches
      ↓
  Alert Logs            ← Snort writes structured alert data to a file
      ↓
 [ THIS GUIDE ]         ← Read → Clean → Encode → Normalize
      ↓
  [ AI Model ]          ← Random Forest classifies: Normal vs Attack
      ↓
  [ iptables/ufw ]      ← Blocks the attacker's IP automatically
```

This guide covers everything in **"THIS GUIDE"** — the data pipeline that sits between Snort's raw output and the AI model's input.

### Why This Step Is So Important

AI models are mathematical functions that only work on numbers. They cannot read raw text like:

```
[**] [1:1000003:1] ICMP Ping Detected [**]
06/19-14:23:01.123456 192.168.1.100 -> 10.0.0.1
PROTO:ICMP TTL:64 TOS:0x0 ID:1234 IpLen:20 DgmLen:84
```

They need clean, structured, scaled numbers like:

```
proto_int, src_int,     srcport, dst_int,    dstport, ttl,   dgmlen, tcpflags
2.0,       0.7512...,  0.0,     0.0390...,  0.0,     0.251, 0.327,  0.0
```

**Garbage in = Garbage out.** Even a perfect Random Forest model will fail completely if the data fed into it is messy, inconsistently encoded, or on wildly different scales. This pipeline is the foundation of the entire system.

### The Two Moments This Code Runs

Understanding this is critical for the live system:

| Moment | When | What you call | What it does |
|--------|------|---------------|--------------|
| **Offline (training time)** | Once, before deployment | `scaler.fit_transform(X)` | Scaler *learns* the min/max of every column from your dataset |
| **Online (live inference)** | Every time a new alert arrives | `scaler.transform(X_live)` | Scaler applies the already-learned min/max — never re-learns |

Never call `fit_transform` on live data. The model was trained on one scale; if you rescale live data differently, predictions will be wrong.

---

## 2. The Full Pipeline at a Glance

```
/var/log/snort/alert.csv
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│  Step 0: Configure Snort                                │
│  → output alert_csv with structured columns             │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│  Step 1: Parse                                          │
│  → pd.read_csv() with named columns                     │
│  → raw DataFrame (strings, NaNs, mixed types)           │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│  Step 2: Clean                                          │
│  → Drop duplicates and empty rows                       │
│  → Fill NaN in protocol-specific columns with 0         │
│  → Convert hex tcpflags to int                          │
│  → Parse and validate timestamp                         │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│  Step 3: Feature Engineering                            │
│  → IP addresses → integers                              │
│  → Protocol strings → integer map                       │
│  → Extract hour/weekday from timestamp                  │
│  → Select final numeric feature columns                 │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│  Step 4: Normalize                                      │
│  → MinMaxScaler: scale all features to [0, 1]           │
│  → Removes scale bias between large and small columns   │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│  Step 5: Save Outputs                                   │
│  → processed_snort.csv   (for model training)           │
│  → scaler.pkl            (for live inference)           │
│  → feature_names.pkl     (for column ordering)          │
└─────────────────────────────────────────────────────────┘
         │
         ▼
   AI Model (Random Forest) — your teammate's module
```

---

## 3. Step 0 — Configure Snort to Write Structured Logs

Before writing any Python, Snort must be configured to output structured CSV rows instead of its default human-readable alert blocks.

### 3.1 Edit snort.conf

Open `/etc/snort/snort.conf` and add this output directive:

```bash
# Add to /etc/snort/snort.conf
output alert_csv: /var/log/snort/alert.csv \
  timestamp,msg,proto,src,srcport,dst,dstport,\
  ttl,tos,id,iplen,dgmlen,icmptype,icmpcode,\
  tcpflags,tcpseq,tcpack
```

Restart Snort after changing this:

```bash
sudo systemctl restart snort
# or if running manually:
sudo snort -A csv -c /etc/snort/snort.conf -i eth0
```

### 3.2 What Each Column Means

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `timestamp` | string | Date and time the alert fired | `06/19-14:23:01.123` |
| `msg` | string | Snort rule message/description | `ICMP Ping Detected` |
| `proto` | string | Network protocol | `TCP`, `UDP`, `ICMP` |
| `src` | string | Source IP address | `192.168.1.5` |
| `srcport` | int/NaN | Source port number (NaN for ICMP) | `54321` |
| `dst` | string | Destination IP address | `10.0.0.1` |
| `dstport` | int/NaN | Destination port number (NaN for ICMP) | `22` |
| `ttl` | int | Time-To-Live value | `64` |
| `tos` | string | Type of Service (hex) | `0x0` |
| `id` | int | IP identification number | `1234` |
| `iplen` | int | IP header length in bytes | `20` |
| `dgmlen` | int | Total datagram/packet length | `84` |
| `icmptype` | int/NaN | ICMP type code (NaN for TCP/UDP) | `8` (echo request) |
| `icmpcode` | int/NaN | ICMP sub-code (NaN for TCP/UDP) | `0` |
| `tcpflags` | string/NaN | TCP flags as hex (NaN for ICMP/UDP) | `0x02` (SYN) |
| `tcpseq` | string/NaN | TCP sequence number | `0x0` |
| `tcpack` | string/NaN | TCP acknowledgement number | `0x0` |

> **Important:** ICMP packets have no port numbers or TCP fields — those columns will be `NaN`. This is normal and expected. Do NOT drop these rows; fill those cells with `0` in the cleaning step.

### 3.3 Alternative: Real-Time Log Tailing

If you want to process alerts as they arrive (instead of batch processing), use Python's `subprocess` to tail the log file:

```python
import subprocess

proc = subprocess.Popen(
    ['tail', '-F', '/var/log/snort/alert.csv'],
    stdout=subprocess.PIPE,
    text=True
)

for line in proc.stdout:
    line = line.strip()
    if line:
        process_single_alert(line)
```

### 3.4 Alternative: Unified2 Binary Format

If Snort is configured to write `unified2` binary logs (common in older setups), use `idstools`:

```bash
pip install idstools
```

```python
from idstools import unified2

reader = unified2.SpoolRecordReader(
    "/var/log/snort",
    "unified2.log",
    follow=True  # real-time, like tail -F
)

for record in reader:
    if isinstance(record, unified2.Event):
        print(record)
```

---

## 4. Step 1 — Parse the Alert Log into a DataFrame

### 4.1 Install Dependencies

```bash
pip install pandas numpy scikit-learn joblib
```

### 4.2 Load the CSV

The Snort CSV file has no header row — the column names come from your `snort.conf` output directive. You must supply them manually:

```python
import pandas as pd
import numpy as np

# Column names must match the order in your snort.conf output directive
COLUMNS = [
    'timestamp', 'msg', 'proto',
    'src', 'srcport', 'dst', 'dstport',
    'ttl', 'tos', 'id', 'iplen', 'dgmlen',
    'icmptype', 'icmpcode',
    'tcpflags', 'tcpseq', 'tcpack'
]

df = pd.read_csv(
    '/var/log/snort/alert.csv',
    names=COLUMNS,           # supply column names manually
    on_bad_lines='skip',     # skip malformed/truncated lines
    low_memory=False         # avoid mixed-type warnings on large files
)

print(f"Loaded {len(df)} alerts")
print(df.head(3))
print("\nData types:\n", df.dtypes)
```

### 4.3 What the Raw DataFrame Looks Like

After loading, you will see something like this:

```
   timestamp         msg   proto          src  srcport         dst  dstport  ttl  tcpflags
06/19-14:23:01  Port Scan    TCP  192.168.1.5    54321    10.0.0.1       22   64      0x02
06/19-14:23:05  ICMP Ping   ICMP  192.168.1.8      NaN    10.0.0.1      NaN  128       NaN
06/19-14:23:11  UDP Flood    UDP  192.168.1.9    48000    10.0.0.1     5353   64       NaN
```

Problems visible right away:

- Row 2 (ICMP): `srcport`, `dstport`, `tcpflags` are all `NaN` — expected, but must be handled
- Row 3 (UDP): `tcpflags` is `NaN` — expected for UDP, must be handled
- `tcpflags` values are hex strings like `0x02` — must be converted to integers
- `timestamp` is a plain string — must be parsed into a datetime object

All of these are fixed in Step 2.

---

## 5. Step 2 — Data Cleaning

Data cleaning has six distinct sub-tasks. Each addresses a specific problem in raw Snort data.

### 5.1 Drop Completely Empty Rows

Log rotation and file flushes can produce blank lines:

```python
df.dropna(how='all', inplace=True)
print(f"After dropping empty rows: {len(df)}")
```

### 5.2 Drop Duplicate Rows

Burst traffic can trigger the same rule multiple times in rapid succession, producing duplicate alert rows:

```python
df.drop_duplicates(inplace=True)
print(f"After dropping duplicates: {len(df)}")
```

### 5.3 Fill Protocol-Specific NaN Values with Zero

This is the most important cleaning step. ICMP packets have no ports or TCP fields. TCP/UDP packets have no ICMP fields. These `NaN` values are not missing data — they're structurally absent. Fill them with `0`:

```python
# Columns that are NaN for ICMP traffic (no ports, no TCP)
FILL_ZERO_FOR_ICMP = ['srcport', 'dstport', 'tcpflags', 'tcpseq', 'tcpack']

# Columns that are NaN for TCP/UDP traffic (no ICMP fields)
FILL_ZERO_FOR_TCP_UDP = ['icmptype', 'icmpcode']

ALL_FILL_ZERO = FILL_ZERO_FOR_ICMP + FILL_ZERO_FOR_TCP_UDP

df[ALL_FILL_ZERO] = df[ALL_FILL_ZERO].fillna(0)
```

> **Warning:** Do NOT use `df.dropna()` before handling these columns. You will delete every ICMP packet in your dataset — which includes ping sweeps, ICMP floods, and other attack patterns your model needs to learn.

### 5.4 Convert Hex tcpflags to Integer

Snort writes TCP flags as hexadecimal strings. The model needs integers:

```python
def hex_to_int(val):
    """Convert a hex string like '0x02' to an integer like 2."""
    try:
        if pd.isna(val):
            return 0
        return int(str(val), 16)
    except (ValueError, TypeError):
        return 0

df['tcpflags'] = df['tcpflags'].apply(hex_to_int)
df['tcpseq']   = df['tcpseq'].apply(hex_to_int)
df['tcpack']   = df['tcpack'].apply(hex_to_int)
df['tos']      = df['tos'].apply(hex_to_int)
```

**TCP Flag Reference:**

| Hex | Int | Flags | Attack Relevance |
|-----|-----|-------|-----------------|
| `0x02` | 2 | SYN | Port scanning — many SYN with no ACK |
| `0x12` | 18 | SYN+ACK | Normal handshake response |
| `0x04` | 4 | RST | Forced connection reset |
| `0x18` | 24 | PSH+ACK | Normal data transfer |
| `0x01` | 1 | FIN | Connection teardown |
| `0x29` | 41 | FIN+URG+PSH | Christmas Tree scan (all flags set) |
| `0x00` | 0 | None | Null scan |

### 5.5 Parse and Validate the Timestamp

Convert the timestamp string to a proper datetime object, then drop rows where parsing failed:

```python
df['timestamp'] = pd.to_datetime(
    df['timestamp'],
    format='%m/%d-%H:%M:%S.%f',
    errors='coerce'   # failed parses become NaT instead of raising
)

# Drop rows where timestamp could not be parsed
rows_before = len(df)
df.dropna(subset=['timestamp'], inplace=True)
print(f"Dropped {rows_before - len(df)} rows with invalid timestamps")
```

### 5.6 Drop Columns That Are Mostly Empty

If a column has more than 70% missing values after cleaning, it carries too little signal to be useful:

```python
threshold = len(df) * 0.3   # keep columns with at least 30% non-null values
df.dropna(thresh=int(threshold), axis=1, inplace=True)
print(f"Remaining columns: {list(df.columns)}")
```

### 5.7 Verify the Clean DataFrame

Run this check before proceeding. You should see zero nulls in any column you plan to use as a feature:

```python
print("=== Null check after cleaning ===")
print(df.isnull().sum())

print("\n=== Data types ===")
print(df.dtypes)

print(f"\n=== Shape: {df.shape} ===")
```

---

## 6. Step 3 — Feature Engineering

Feature engineering converts every remaining text/string column into a number that the AI model can actually work with.

### 6.1 Convert IP Addresses to Integers

IPv4 addresses like `192.168.1.5` are just 32-bit integers written in dotted-decimal form. Python's built-in `ipaddress` module converts them directly:

```python
import ipaddress

def ip_to_int(ip_str):
    """Convert IPv4 string to a 32-bit integer."""
    try:
        return int(ipaddress.ip_address(str(ip_str).strip()))
    except ValueError:
        return 0

df['src_int'] = df['src'].apply(ip_to_int)
df['dst_int'] = df['dst'].apply(ip_to_int)

# Examples:
# 192.168.1.5   → 3232235781
# 10.0.0.1      → 167772161
# 0.0.0.0       → 0
```

> **Why integers and not one-hot encoding?** IP addresses have too many possible values (2^32 = ~4 billion) for one-hot encoding. Treating them as integers preserves the subnet structure — IPs in the same /24 subnet will have numerically similar values, which can be a useful signal for detecting lateral movement attacks.

### 6.2 Encode Protocol as Integer

Map the three protocol strings to small integers:

```python
PROTO_MAP = {
    'TCP':  0,
    'UDP':  1,
    'ICMP': 2
}

df['proto_int'] = df['proto'].str.upper().map(PROTO_MAP)
df['proto_int'] = df['proto_int'].fillna(3)  # 3 = unknown/other protocol
```

### 6.3 Extract Time-Based Features

The hour of day and day of week are useful signals — many automated attacks happen at night or on weekends when monitoring is lighter:

```python
df['hour']    = df['timestamp'].dt.hour        # 0–23
df['minute']  = df['timestamp'].dt.minute      # 0–59
df['weekday'] = df['timestamp'].dt.weekday     # 0=Monday, 6=Sunday
```

### 6.4 Select the Final Feature Set

Choose which columns to keep for the model. Drop text columns that cannot be used directly:

```python
FEATURES = [
    # Protocol and network layer
    'proto_int',    # TCP=0, UDP=1, ICMP=2
    'src_int',      # source IP as 32-bit integer
    'srcport',      # source port (0 for ICMP)
    'dst_int',      # destination IP as 32-bit integer
    'dstport',      # destination port (0 for ICMP)

    # Packet characteristics
    'ttl',          # time-to-live (often OS-specific: Linux=64, Windows=128)
    'tos',          # type of service
    'iplen',        # IP header length
    'dgmlen',       # total datagram length

    # TCP-specific
    'tcpflags',     # flag integer (0 for non-TCP)
    'tcpseq',       # sequence number
    'tcpack',       # acknowledgement number

    # ICMP-specific
    'icmptype',     # 0=echo request, 3=unreachable, 8=echo (0 for non-ICMP)
    'icmpcode',     # sub-type code (0 for non-ICMP)

    # Time features
    'hour',
    'weekday',
]

# Build the feature matrix
X = df[FEATURES].copy()

# Verify: all columns must be numeric at this point
print("Non-numeric columns remaining:")
print(X.select_dtypes(exclude='number').columns.tolist())
# Should print: [] (empty list)
```

### 6.5 (Optional) Add a Label Column for Training

If you are building a training dataset by mapping known attack alerts to labels:

```python
# Map Snort alert message keywords to attack labels
def label_from_msg(msg):
    msg = str(msg).lower()
    if 'port scan' in msg or 'scan' in msg:
        return 'PortScan'
    elif 'ddos' in msg or 'flood' in msg or 'dos' in msg:
        return 'DoS'
    elif 'brute' in msg or 'login' in msg:
        return 'BruteForce'
    elif 'botnet' in msg or 'c2' in msg or 'command' in msg:
        return 'Botnet'
    else:
        return 'Unknown'

df['attack_type'] = df['msg'].apply(label_from_msg)

# For binary classification (Normal vs Attack), use the benchmark dataset
# labels instead — see Section 11.
```

---

## 7. Step 4 — Normalization

### 7.1 Why Normalization Is Necessary

After feature engineering, the columns have wildly different numeric ranges:

| Feature | Raw Range | Problem |
|---------|-----------|---------|
| `src_int` (IP address) | 0 – 4,294,967,295 | Billions — dominates everything |
| `srcport` | 0 – 65,535 | Thousands |
| `ttl` | 0 – 255 | Hundreds |
| `proto_int` | 0 – 3 | Tiny |
| `icmptype` | 0 – 18 | Tiny |
| `weekday` | 0 – 6 | Tiny |

Without normalization, the model treats `src_int` as billions of times more important than `proto_int` — purely because of scale, not because it's actually more predictive. This destroys model accuracy.

### 7.2 Apply MinMaxScaler

MinMaxScaler maps every feature into the range `[0, 1]`:

```
x_scaled = (x - x_min) / (x_max - x_min)
```

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

# fit_transform: the scaler LEARNS min/max from this data, then scales it
X_scaled = scaler.fit_transform(X)

# Convert back to a DataFrame so columns are named
df_scaled = pd.DataFrame(X_scaled, columns=FEATURES)

# Verify: all values should now be between 0 and 1
print(df_scaled.describe())
# min row: all 0.0
# max row: all 1.0
```

**Transformation examples:**

| Feature | Before | After |
|---------|--------|-------|
| `srcport: 54321` | 54321 | 0.829 |
| `ttl: 64` | 64 | 0.251 |
| `proto_int: 0` (TCP) | 0 | 0.000 |
| `proto_int: 2` (ICMP) | 2 | 0.667 |
| `tcpflags: 2` (SYN) | 2 | 0.008 |

### 7.3 Alternative: StandardScaler

If your data has outliers (e.g., a DoS attack sending millions of packets warps the max), use `StandardScaler` instead. It scales to mean=0, std=1 — more robust to extreme values:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

For Snort/IDS data, `MinMaxScaler` is recommended as a starting point. Switch to `StandardScaler` if your model's performance is poor and you suspect outlier-driven scale distortion.

---

## 8. Step 5 — Save Outputs

Three files must be saved. All three are needed to run the live system.

```python
import joblib

# 1. Save the processed, normalized dataset (used for model training)
df_scaled.to_csv('processed_snort.csv', index=False)
print(f"Saved processed_snort.csv — {df_scaled.shape[0]} rows, {df_scaled.shape[1]} columns")

# 2. Save the fitted scaler (CRITICAL — must be reused for every live alert)
joblib.dump(scaler, 'scaler.pkl')
print("Saved scaler.pkl")

# 3. Save the feature name list (ensures column order is always consistent)
joblib.dump(FEATURES, 'feature_names.pkl')
print("Saved feature_names.pkl")
```

**What each file is used for:**

| File | Used by | Purpose |
|------|---------|---------|
| `processed_snort.csv` | Model training script | Training data input — clean, encoded, scaled rows |
| `scaler.pkl` | Live inference script | Apply the same scaling to every new alert |
| `feature_names.pkl` | Live inference script | Ensure column order always matches training |

> **Never delete `scaler.pkl` or `feature_names.pkl` after training.** They are required at inference time. If you lose them, you must retrain the scaler and the model together from scratch.

---

## 9. Step 6 — Live Inference Pipeline

Once the model is trained, every new Snort alert that arrives at runtime must go through the same pipeline before being fed to the model.

```python
import pandas as pd
import ipaddress
import joblib

# Load all saved artifacts once at startup
model         = joblib.load('model.pkl')          # from training step (teammate)
scaler        = joblib.load('scaler.pkl')          # from this pipeline
feature_names = joblib.load('feature_names.pkl')   # from this pipeline

PROTO_MAP = {'TCP': 0, 'UDP': 1, 'ICMP': 2}

def ip_to_int(ip_str):
    try:
        return int(ipaddress.ip_address(str(ip_str).strip()))
    except ValueError:
        return 0

def hex_to_int(val):
    try:
        return int(str(val), 16)
    except (ValueError, TypeError):
        return 0


def predict_alert(raw_row: dict) -> dict:
    """
    Process one raw Snort alert dictionary and return a prediction.

    Parameters:
        raw_row: dict with keys matching COLUMNS from Step 1
                 e.g. {'proto': 'TCP', 'src': '192.168.1.5', 'srcport': 54321, ...}

    Returns:
        dict with keys: 'label' (str), 'confidence' (float), 'src' (str)
    """
    df_live = pd.DataFrame([raw_row])

    # Apply same feature engineering as training pipeline
    df_live['src_int']   = df_live['src'].apply(ip_to_int)
    df_live['dst_int']   = df_live['dst'].apply(ip_to_int)
    df_live['proto_int'] = df_live['proto'].str.upper().map(PROTO_MAP).fillna(3)
    df_live['tcpflags']  = df_live.get('tcpflags', pd.Series([0])).apply(hex_to_int)
    df_live['tos']       = df_live.get('tos',      pd.Series([0])).apply(hex_to_int)

    # Parse timestamp for time features
    df_live['timestamp'] = pd.to_datetime(
        df_live.get('timestamp', pd.Series([pd.Timestamp.now()])),
        errors='coerce'
    ).fillna(pd.Timestamp.now())
    df_live['hour']    = df_live['timestamp'].dt.hour
    df_live['weekday'] = df_live['timestamp'].dt.weekday

    # Fill missing protocol-specific fields
    FILL_ZERO = ['srcport', 'dstport', 'icmptype', 'icmpcode',
                 'tcpseq', 'tcpack', 'ttl', 'iplen', 'dgmlen']
    for col in FILL_ZERO:
        if col not in df_live.columns:
            df_live[col] = 0
    df_live[FILL_ZERO] = df_live[FILL_ZERO].fillna(0)

    # CRITICAL: reindex to match exact training column order
    # fill_value=0 handles any columns absent in this alert
    X_live = df_live.reindex(columns=feature_names, fill_value=0)

    # Apply the saved scaler (transform only — do NOT fit)
    X_scaled = scaler.transform(X_live)

    # Get prediction and confidence
    prediction   = model.predict(X_scaled)[0]
    probabilities = model.predict_proba(X_scaled)[0]
    confidence   = round(float(max(probabilities)) * 100, 1)

    label = 'Attack' if prediction == 1 else 'Normal'

    return {
        'label':      label,
        'confidence': confidence,
        'src':        raw_row.get('src', 'unknown'),
        'dst':        raw_row.get('dst', 'unknown'),
        'proto':      raw_row.get('proto', 'unknown'),
        'msg':        raw_row.get('msg', '')
    }


# Example usage
if __name__ == '__main__':
    test_alert = {
        'timestamp': '06/19-14:23:01',
        'msg':       'Port Scan Detected',
        'proto':     'TCP',
        'src':       '192.168.1.5',
        'srcport':   54321,
        'dst':       '10.0.0.1',
        'dstport':   22,
        'ttl':       64,
        'tos':       '0x0',
        'id':        1234,
        'iplen':     20,
        'dgmlen':    60,
        'icmptype':  None,
        'icmpcode':  None,
        'tcpflags':  '0x02',
        'tcpseq':    '0x0',
        'tcpack':    '0x0'
    }

    result = predict_alert(test_alert)
    print(f"Prediction: {result['label']} ({result['confidence']}% confidence)")
    print(f"Source: {result['src']} → {result['dst']} via {result['proto']}")
```

### Connecting to the IPS (Blocking) Module

After getting a prediction, trigger the firewall block if an attack is detected:

```python
import subprocess

def block_ip(ip_address: str):
    """Add iptables rule to drop all packets from this IP."""
    cmd = ['sudo', 'iptables', '-A', 'INPUT', '-s', ip_address, '-j', 'DROP']
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"[BLOCKED] {ip_address}")
    else:
        print(f"[ERROR] Failed to block {ip_address}: {result.stderr}")


# In your real-time loop
result = predict_alert(raw_row)
if result['label'] == 'Attack' and result['confidence'] > 85.0:
    block_ip(result['src'])
```

---

## 10. Complete Script (All-in-One)

This is the full, runnable pipeline in a single file. Save it as `snort_pipeline.py` and run it once to generate your training data:

```python
"""
snort_pipeline.py
-----------------
Reads Snort alert CSV logs, cleans and preprocesses the data,
engineers features, normalizes, and saves outputs for model training.

Usage:
    python snort_pipeline.py
"""

import pandas as pd
import numpy as np
import ipaddress
import joblib
from sklearn.preprocessing import MinMaxScaler


# ── Configuration ────────────────────────────────────────────────────────────

SNORT_LOG_PATH = '/var/log/snort/alert.csv'

COLUMNS = [
    'timestamp', 'msg', 'proto',
    'src', 'srcport', 'dst', 'dstport',
    'ttl', 'tos', 'id', 'iplen', 'dgmlen',
    'icmptype', 'icmpcode',
    'tcpflags', 'tcpseq', 'tcpack'
]

FEATURES = [
    'proto_int', 'src_int', 'srcport', 'dst_int', 'dstport',
    'ttl', 'tos', 'iplen', 'dgmlen',
    'tcpflags', 'tcpseq', 'tcpack',
    'icmptype', 'icmpcode',
    'hour', 'weekday',
]

PROTO_MAP = {'TCP': 0, 'UDP': 1, 'ICMP': 2}


# ── Helper Functions ──────────────────────────────────────────────────────────

def ip_to_int(ip_str):
    try:
        return int(ipaddress.ip_address(str(ip_str).strip()))
    except ValueError:
        return 0

def hex_to_int(val):
    try:
        if pd.isna(val):
            return 0
        return int(str(val), 16)
    except (ValueError, TypeError):
        return 0


# ── Step 1: Parse ─────────────────────────────────────────────────────────────

def load_snort_log(path: str) -> pd.DataFrame:
    print(f"[1/5] Loading Snort log from: {path}")
    df = pd.read_csv(path, names=COLUMNS, on_bad_lines='skip', low_memory=False)
    print(f"      Loaded {len(df)} raw rows")
    return df


# ── Step 2: Clean ─────────────────────────────────────────────────────────────

def clean(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/5] Cleaning data...")
    n = len(df)

    df.dropna(how='all', inplace=True)
    df.drop_duplicates(inplace=True)

    FILL_ZERO = [
        'srcport', 'dstport',
        'tcpflags', 'tcpseq', 'tcpack',
        'icmptype', 'icmpcode'
    ]
    df[FILL_ZERO] = df[FILL_ZERO].fillna(0)

    df['tcpflags'] = df['tcpflags'].apply(hex_to_int)
    df['tcpseq']   = df['tcpseq'].apply(hex_to_int)
    df['tcpack']   = df['tcpack'].apply(hex_to_int)
    df['tos']      = df['tos'].apply(hex_to_int)

    df['timestamp'] = pd.to_datetime(
        df['timestamp'], format='%m/%d-%H:%M:%S.%f', errors='coerce'
    )
    df.dropna(subset=['timestamp'], inplace=True)

    threshold = len(df) * 0.3
    df.dropna(thresh=int(threshold), axis=1, inplace=True)

    print(f"      {n - len(df)} rows removed. {len(df)} rows remain.")
    return df


# ── Step 3: Feature Engineering ───────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("[3/5] Engineering features...")

    df['src_int']   = df['src'].apply(ip_to_int)
    df['dst_int']   = df['dst'].apply(ip_to_int)
    df['proto_int'] = df['proto'].str.upper().map(PROTO_MAP).fillna(3)
    df['hour']      = df['timestamp'].dt.hour
    df['weekday']   = df['timestamp'].dt.weekday

    X = df[FEATURES].copy()
    non_numeric = X.select_dtypes(exclude='number').columns.tolist()
    if non_numeric:
        print(f"      WARNING: non-numeric columns found: {non_numeric}")

    print(f"      Feature matrix shape: {X.shape}")
    return X


# ── Step 4: Normalize ─────────────────────────────────────────────────────────

def normalize(X: pd.DataFrame):
    print("[4/5] Normalizing features (MinMaxScaler)...")
    scaler   = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    df_scaled = pd.DataFrame(X_scaled, columns=FEATURES)
    print(f"      All features scaled to [0, 1]")
    return df_scaled, scaler


# ── Step 5: Save ──────────────────────────────────────────────────────────────

def save_outputs(df_scaled: pd.DataFrame, scaler: MinMaxScaler):
    print("[5/5] Saving outputs...")

    df_scaled.to_csv('processed_snort.csv', index=False)
    print("      Saved: processed_snort.csv")

    joblib.dump(scaler, 'scaler.pkl')
    print("      Saved: scaler.pkl")

    joblib.dump(FEATURES, 'feature_names.pkl')
    print("      Saved: feature_names.pkl")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    df       = load_snort_log(SNORT_LOG_PATH)
    df       = clean(df)
    X        = engineer_features(df)
    X_scaled, scaler = normalize(X)
    save_outputs(X_scaled, scaler)

    print("\n=== Pipeline Complete ===")
    print(f"Output shape : {X_scaled.shape}")
    print(f"Output files : processed_snort.csv, scaler.pkl, feature_names.pkl")
```

---

## 11. Using the Benchmark Datasets (NSL-KDD / CICIDS2017)

If you don't have live Snort data yet (e.g., you're in the development/testing phase), use the benchmark datasets to build and validate your model. These datasets are pre-labeled with Normal/Attack ground truth.

### 11.1 NSL-KDD — Recommended Starting Point

**Download from:** `https://github.com/HoaNP/NSL-KDD-DataSet`

Files you need: `KDDTrain+.txt` and `KDDTest+.txt`

```python
NSL_KDD_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag',
    'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent',
    'hot', 'num_failed_logins', 'logged_in', 'num_compromised',
    'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count',
    'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

df = pd.read_csv('KDDTrain+.txt', names=NSL_KDD_COLUMNS)
df.drop(columns=['difficulty'], inplace=True)

# One-hot encode the 3 categorical columns
df = pd.get_dummies(df, columns=['protocol_type', 'service', 'flag'])

# Binary label: 0 = Normal, 1 = Attack
df['label_binary'] = df['label'].apply(lambda x: 0 if x == 'normal' else 1)
df.drop(columns=['label'], inplace=True)

# Normalize
X = df.drop(columns=['label_binary'])
y = df['label_binary']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
```

### 11.2 CICIDS2017 — More Realistic, Modern Dataset

**Download from:** `https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset`

```python
import glob

# Load all 5 CSV files
all_files = glob.glob('MachineLearningCVE/*.csv')
df = pd.concat([pd.read_csv(f) for f in all_files], ignore_index=True)

# Strip leading spaces from column names (known issue in this dataset)
df.columns = df.columns.str.strip()

# CICIDS2017-specific issue: infinity values in two columns
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Drop duplicates
df.drop_duplicates(inplace=True)

# Fill NaN in rate columns with median (not 0 — these are flow rates)
for col in ['Flow Bytes/s', 'Flow Packets/s']:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

# Drop remaining NaN rows
df.dropna(inplace=True)

# Binary label
df['label_binary'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
df.drop(columns=['Label'], inplace=True)

# Normalize
X = df.drop(columns=['label_binary'])
y = df['label_binary']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
```

---

## 12. Common Mistakes & How to Fix Them

### Mistake 1 — Dropping ICMP rows because of NaN ports

**Wrong:**
```python
df.dropna(inplace=True)  # Deletes all ICMP rows!
```

**Right:**
```python
# Fill protocol-specific NaN with 0 first
df[['srcport', 'dstport', 'tcpflags', 'icmptype', 'icmpcode']] = \
    df[['srcport', 'dstport', 'tcpflags', 'icmptype', 'icmpcode']].fillna(0)
# Then drop only rows where critical columns (src, dst, proto) are missing
df.dropna(subset=['src', 'dst', 'proto'], inplace=True)
```

### Mistake 2 — Not converting hex tcpflags

**Wrong:**
```python
X = df[['tcpflags', 'src_int', ...]].copy()
# tcpflags is still a string '0x02' — model will crash or silently produce NaN
```

**Right:**
```python
df['tcpflags'] = df['tcpflags'].apply(hex_to_int)
# Now tcpflags is an integer: 2
```

### Mistake 3 — Fitting a new scaler on live data

**Wrong:**
```python
# At inference time:
scaler = MinMaxScaler()
X_live_scaled = scaler.fit_transform(X_live)  # New scale! Model will fail.
```

**Right:**
```python
# At inference time — load the scaler saved during training:
scaler = joblib.load('scaler.pkl')
X_live_scaled = scaler.transform(X_live)  # transform only, no fit
```

### Mistake 4 — Missing the reindex step for live data

**Wrong:**
```python
X_live_scaled = scaler.transform(df_live[FEATURES])
# If df_live is missing a column, this crashes with a shape mismatch error
```

**Right:**
```python
X_live = df_live.reindex(columns=feature_names, fill_value=0)
X_live_scaled = scaler.transform(X_live)
# reindex adds missing columns with 0, drops extra ones — shape always matches
```

### Mistake 5 — Column name mismatch between training and inference

**Wrong:**
```python
# Training used column 'src_int', but inference creates 'src_encoded'
# Model sees a completely different feature set
```

**Right:**
```python
# Always load feature_names.pkl and use it in reindex
feature_names = joblib.load('feature_names.pkl')
X_live = df_live.reindex(columns=feature_names, fill_value=0)
```

---

## 13. Connecting to the Full IDPS System

Your module produces three files. Here is how they connect to the rest of the system:

```
┌──────────────────┐     processed_snort.csv     ┌────────────────────────┐
│  THIS PIPELINE   │ ─────────────────────────►  │  Model Training Script  │
│  (your module)   │                             │  (teammate's module)    │
│                  │ ─────────────────────────►  │                         │
│                  │     scaler.pkl              │  Outputs: model.pkl     │
│                  │ ─────────────────────────►  └────────────────────────┘
│                  │     feature_names.pkl
└──────────────────┘
         │
         │  (at runtime)
         ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  Live Inference Loop                                                      │
│                                                                           │
│  Snort alert.csv ──► parse ──► clean ──► encode                          │
│                                                    │                     │
│                                         scaler.pkl ──► transform         │
│                                                    │                     │
│                                          model.pkl ──► predict           │
│                                                    │                     │
│                                    If Attack ──► iptables block IP       │
└──────────────────────────────────────────────────────────────────────────┘
```

### Module Handoff Summary

| What you produce | What it's used for | Who uses it |
|-----------------|-------------------|-------------|
| `processed_snort.csv` | Training data input | Teammate running `sklearn` Random Forest |
| `scaler.pkl` | Scaling live alert data | Live inference script at runtime |
| `feature_names.pkl` | Column order consistency | Live inference script's `reindex()` call |
| `predict_alert()` function | Wraps the full live pipeline | IPS blocking module |

---

*End of guide. For questions on the model training step (Random Forest), evaluation metrics (accuracy, F1, precision, recall), or the IPS blocking module (iptables integration), refer to the corresponding module documentation.*