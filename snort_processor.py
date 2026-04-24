"""
snort_processor.py
-----------------
Reads Snort alert CSV logs, cleans and preprocesses the data,
engineers features, normalizes, and saves outputs for model training.
"""

import pandas as pd
import numpy as np
import ipaddress
import joblib
import os
from sklearn.preprocessing import MinMaxScaler

# -- Configuration ------------------------------------------------------------

SNORT_LOG_PATH = 'alert.csv'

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


# -- Helper Functions ----------------------------------------------------------

def ip_to_int(ip_str):
    try:
        return int(ipaddress.ip_address(str(ip_str).strip()))
    except ValueError:
        return 0

def hex_to_int(val):
    try:
        if pd.isna(val) or val == '':
            return 0
        return int(str(val), 16)
    except (ValueError, TypeError):
        return 0


# -- Step 1: Parse -------------------------------------------------------------

def load_snort_log(path: str) -> pd.DataFrame:
    print(f"[1/5] Loading Snort log from: {path}")
    if not os.path.exists(path):
        print(f"ERROR: File {path} not found.")
        return pd.DataFrame()
    df = pd.read_csv(path, names=COLUMNS, on_bad_lines='skip', low_memory=False)
    print(f"      Loaded {len(df)} raw rows")
    return df


# -- Step 2: Clean -------------------------------------------------------------

def clean(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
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
    # Replace empty strings with 0 as well for port columns if any
    for col in FILL_ZERO:
        df[col] = df[col].replace('', 0)

    df['tcpflags'] = df['tcpflags'].apply(hex_to_int)
    df['tcpseq']   = df['tcpseq'].apply(hex_to_int)
    df['tcpack']   = df['tcpack'].apply(hex_to_int)
    df['tos']      = df['tos'].apply(hex_to_int)

    # Some versions of Snort use month/day, some use full year. 
    # The plan.md uses %m/%d-%H:%M:%S.%f
    df['timestamp'] = pd.to_datetime(
        df['timestamp'], format='%m/%d-%H:%M:%S.%f', errors='coerce'
    )
    
    # If year is missing, it defaults to 1900. Let's fix it to current year if needed.
    # But for now we follow the plan.
    
    df.dropna(subset=['timestamp'], inplace=True)

    # threshold = len(df) * 0.3
    # df.dropna(thresh=int(threshold), axis=1, inplace=True)

    print(f"      {n - len(df)} rows removed or cleaned. {len(df)} rows remain.")
    return df


# -- Step 3: Feature Engineering -----------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    print("[3/5] Engineering features...")

    df['src_int']   = df['src'].apply(ip_to_int)
    df['dst_int']   = df['dst'].apply(ip_to_int)
    df['proto_int'] = df['proto'].str.upper().map(PROTO_MAP).fillna(3)
    df['hour']      = df['timestamp'].dt.hour
    df['weekday']   = df['timestamp'].dt.weekday

    # Ensure all required features exist, filling with 0 if missing
    for col in FEATURES:
        if col not in df.columns:
            df[col] = 0

    X = df[FEATURES].copy()
    
    # Convert all to numeric to be sure
    for col in FEATURES:
        X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)

    non_numeric = X.select_dtypes(exclude='number').columns.tolist()
    if non_numeric:
        print(f"      WARNING: non-numeric columns found: {non_numeric}")

    print(f"      Feature matrix shape: {X.shape}")
    return X


# -- Step 4: Normalize ---------------------------------------------------------

def normalize(X: pd.DataFrame):
    if X.empty:
        return X, None
    print("[4/5] Normalizing features (MinMaxScaler)...")
    scaler   = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    df_scaled = pd.DataFrame(X_scaled, columns=FEATURES)
    print(f"      All features scaled to [0, 1]")
    return df_scaled, scaler


# -- Step 5: Save --------------------------------------------------------------

def save_outputs(df_scaled: pd.DataFrame, scaler: MinMaxScaler):
    if df_scaled.empty:
        return
    print("[5/5] Saving outputs...")

    df_scaled.to_csv('processed_snort.csv', index=False)
    print("      Saved: processed_snort.csv")

    if scaler:
        joblib.dump(scaler, 'scaler.pkl')
        print("      Saved: scaler.pkl")

    joblib.dump(FEATURES, 'feature_names.pkl')
    print("      Saved: feature_names.pkl")


# -- Main ----------------------------------------------------------------------

if __name__ == '__main__':
    df       = load_snort_log(SNORT_LOG_PATH)
    if not df.empty:
        df       = clean(df)
        X        = engineer_features(df)
        X_scaled, scaler = normalize(X)
        save_outputs(X_scaled, scaler)

        print("\n=== Pipeline Complete ===")
        print(f"Output shape : {X_scaled.shape}")
        print(f"Output files : processed_snort.csv, scaler.pkl, feature_names.pkl")
    else:
        print("No data to process.")
