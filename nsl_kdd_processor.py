"""
nsl_kdd_processor.py
-----------------
Processes the NSL-KDD benchmark dataset (KDDTrain+.txt) 
for AI model training.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler

# -- Configuration ------------------------------------------------------------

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

TRAIN_FILE = 'KDDTrain+.txt'
TEST_FILE  = 'KDDTest+.txt'

def process_nsl_kdd(file_path, is_training=True, scaler=None, train_columns=None):
    print(f"Processing: {file_path}")
    
    # Load dataset
    df = pd.read_csv(file_path, names=NSL_KDD_COLUMNS)
    
    # Drop difficulty column as per plan
    df.drop(columns=['difficulty'], inplace=True)
    
    # One-hot encode the 3 categorical columns
    categorical_cols = ['protocol_type', 'service', 'flag']
    df = pd.get_dummies(df, columns=categorical_cols)
    
    # Binary label: 0 = Normal, 1 = Attack
    df['label_binary'] = df['label'].apply(lambda x: 0 if x == 'normal' else 1)
    
    # Split features and label
    X = df.drop(columns=['label', 'label_binary'])
    y = df['label_binary']
    
    # If this is test data, ensure columns match training data
    if not is_training and train_columns is not None:
        X = X.reindex(columns=train_columns, fill_value=0)
    
    # Normalize
    if is_training:
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
        
    # Convert back to DataFrame
    df_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    df_scaled['target_label'] = y.values
    
    return df_scaled, scaler, X.columns.tolist()

if __name__ == '__main__':
    # 1. Process Training Data
    train_df, scaler, feature_cols = process_nsl_kdd(TRAIN_FILE, is_training=True)
    
    # 2. Save Outputs
    train_df.to_csv('processed_nsl_kdd_train.csv', index=False)
    joblib.dump(scaler, 'nsl_kdd_scaler.pkl')
    joblib.dump(feature_cols, 'nsl_kdd_features.pkl')
    
    print("\n=== NSL-KDD Processing Complete ===")
    print(f"Training Data Shape: {train_df.shape}")
    print(f"Saved: processed_nsl_kdd_train.csv, nsl_kdd_scaler.pkl, nsl_kdd_features.pkl")
    
    # 3. Process Test Data (Optional)
    test_df, _, _ = process_nsl_kdd(TEST_FILE, is_training=False, scaler=scaler, train_columns=feature_cols)
    test_df.to_csv('processed_nsl_kdd_test.csv', index=False)
    print(f"Test Data Shape: {test_df.shape}")
    print(f"Saved: processed_nsl_kdd_test.csv")
