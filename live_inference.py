"""
live_inference.py
-----------------
Demonstrates how to use the saved scaler and feature names to 
process a single incoming alert for the AI model.
"""

import pandas as pd
import ipaddress
import joblib
import numpy as np

# Load artifacts
try:
    scaler = joblib.load('scaler.pkl')
    feature_names = joblib.load('feature_names.pkl')
    print("Artifacts loaded successfully.")
except FileNotFoundError:
    print("Error: scaler.pkl or feature_names.pkl not found. Run snort_processor.py first.")
    exit(1)

PROTO_MAP = {'TCP': 0, 'UDP': 1, 'ICMP': 2}

def ip_to_int(ip_str):
    try:
        return int(ipaddress.ip_address(str(ip_str).strip()))
    except ValueError:
        return 0

def hex_to_int(val):
    try:
        if pd.isna(val) or val == '' or val is None:
            return 0
        return int(str(val), 16)
    except (ValueError, TypeError):
        return 0

def preprocess_single_alert(raw_row: dict) -> pd.DataFrame:
    """
    Converts a raw alert dictionary into a normalized feature vector.
    """
    df_live = pd.DataFrame([raw_row])

    # Feature Engineering
    df_live['src_int']   = df_live['src'].apply(ip_to_int)
    df_live['dst_int']   = df_live['dst'].apply(ip_to_int)
    df_live['proto_int'] = df_live['proto'].str.upper().map(PROTO_MAP).fillna(3)
    
    # Handle hex fields
    for col in ['tcpflags', 'tcpseq', 'tcpack', 'tos']:
        if col in df_live.columns:
            df_live[col] = df_live[col].apply(hex_to_int)
        else:
            df_live[col] = 0

    # Parse timestamp
    df_live['timestamp'] = pd.to_datetime(
        df_live.get('timestamp', pd.Series([pd.Timestamp.now()])),
        format='%m/%d-%H:%M:%S.%f',
        errors='coerce'
    ).fillna(pd.Timestamp.now())
    
    df_live['hour']    = df_live['timestamp'].dt.hour
    df_live['weekday'] = df_live['timestamp'].dt.weekday

    # Fill missing columns with 0
    for col in feature_names:
        if col not in df_live.columns:
            df_live[col] = 0
    
    # Reorder columns to match training
    X_live = df_live.reindex(columns=feature_names, fill_value=0)
    X_live = X_live.fillna(0)
    
    # Scale
    X_scaled = scaler.transform(X_live)
    
    return pd.DataFrame(X_scaled, columns=feature_names)

if __name__ == '__main__':
    # Example alert
    test_alert = {
        'timestamp': '04/24-11:00:00.123456',
        'msg':       'Potential SQL Injection',
        'proto':     'TCP',
        'src':       '192.168.1.50',
        'srcport':   12345,
        'dst':       '10.0.0.5',
        'dstport':   80,
        'ttl':       64,
        'tos':       '0x0',
        'id':        9999,
        'iplen':     20,
        'dgmlen':    1500,
        'icmptype':  None,
        'icmpcode':  None,
        'tcpflags':  '0x18',
        'tcpseq':    '0x10',
        'tcpack':    '0x20'
    }

    processed = preprocess_single_alert(test_alert)
    print("\nProcessed Alert (Normalized):")
    print(processed)
