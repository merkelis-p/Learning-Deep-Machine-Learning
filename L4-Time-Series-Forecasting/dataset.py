import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler



class CAMELSDataset(Dataset):
    def __init__(self, data_dir, catchment_id, seq_len=30, scaler=None):
        self.data_dir = data_dir
        self.catchment_id = catchment_id
        self.seq_len = seq_len
        self.scaler = scaler if scaler else StandardScaler()
        self.data = self.load_data()
        self.data = self.create_sequences(self.data, seq_len)
    
    def load_data(self):
        filepath = os.path.join(self.data_dir, f'CAMELS_GB_hydromet_timeseries_{self.catchment_id}_19701001-20150930.csv')
        df = pd.read_csv(filepath, parse_dates=['date'], index_col='date')
        df.fillna(method='ffill', inplace=True)
        df.fillna(method='bfill', inplace=True)
        df.fillna(df.mean(), inplace=True)
        assert not df.isnull().values.any(), "There are still NaN values in the data"
        scaled_data = self.scaler.fit_transform(df)
        new_df = pd.DataFrame(scaled_data, columns=df.columns, index=df.index)
        print("Index type after loading and transforming:", type(new_df.index))
        return new_df
    
    def create_sequences(self, data, seq_len):
        sequences = []
        for i in range(len(data) - seq_len):
            seq = data.iloc[i:i + seq_len].values
            label = data.iloc[i + seq_len].values
            sequences.append((seq, label))
        return sequences
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        seq, label = self.data[idx]
        return torch.tensor(seq, dtype=torch.float32), torch.tensor(label, dtype=torch.float32)