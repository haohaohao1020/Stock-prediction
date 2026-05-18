import pandas as pd
import numpy as np


class StockDataProcessor:
    def __init__(self):
        pass
    
    def clean_data(self, df):
        df = df.copy()
        
        df = df.dropna()
        
        df = df.sort_values('date').reset_index(drop=True)
        
        df['price_change'] = df['close'].pct_change()
        df = df[np.abs(df['price_change']) < 0.2]
        df = df.drop('price_change', axis=1)
        
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col in df.columns:
                q1 = df[col].quantile(0.01)
                q3 = df[col].quantile(0.99)
                df = df[(df[col] >= q1) & (df[col] <= q3)]
        
        return df.reset_index(drop=True)
    
    def calculate_ma(self, df, periods=[5, 10, 20, 60]):
        df = df.copy()
        for period in periods:
            df[f'MA{period}'] = df['close'].rolling(window=period).mean()
        return df
    
    def calculate_macd(self, df, fast=12, slow=26, signal=9):
        df = df.copy()
        df['EMA_fast'] = df['close'].ewm(span=fast, adjust=False).mean()
        df['EMA_slow'] = df['close'].ewm(span=slow, adjust=False).mean()
        df['MACD'] = df['EMA_fast'] - df['EMA_slow']
        df['Signal_Line'] = df['MACD'].ewm(span=signal, adjust=False).mean()
        df['MACD_Hist'] = df['MACD'] - df['Signal_Line']
        df = df.drop(['EMA_fast', 'EMA_slow'], axis=1)
        return df
    
    def calculate_rsi(self, df, period=14):
        df = df.copy()
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        return df
    
    def calculate_bollinger_bands(self, df, period=20, std=2):
        df = df.copy()
        df['BB_middle'] = df['close'].rolling(window=period).mean()
        df['BB_std'] = df['close'].rolling(window=period).std()
        df['BB_upper'] = df['BB_middle'] + (df['BB_std'] * std)
        df['BB_lower'] = df['BB_middle'] - (df['BB_std'] * std)
        df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle']
        df = df.drop('BB_std', axis=1)
        return df
    
    def calculate_volume_indicators(self, df, periods=[5, 10, 20]):
        df = df.copy()
        for period in periods:
            df[f'Vol_MA{period}'] = df['volume'].rolling(window=period).mean()
        
        df['Vol_Change'] = df['volume'].pct_change()
        
        if 'amount' in df.columns:
            df['Amount_Change'] = df['amount'].pct_change()
        
        return df
    
    def calculate_kdj(self, df, n=9, m1=3, m2=3):
        df = df.copy()
        low_list = df['low'].rolling(n, min_periods=n).min()
        high_list = df['high'].rolling(n, min_periods=n).max()
        
        rsv = (df['close'] - low_list) / (high_list - low_list) * 100
        
        df['K'] = rsv.ewm(com=m1-1, adjust=False).mean()
        df['D'] = df['K'].ewm(com=m2-1, adjust=False).mean()
        df['J'] = 3 * df['K'] - 2 * df['D']
        
        return df
    
    def create_price_features(self, df):
        df = df.copy()
        
        df['High_Low_Ratio'] = df['high'] / df['low']
        df['Close_Open_Ratio'] = df['close'] / df['open']
        df['High_Close_Ratio'] = df['high'] / df['close']
        df['Low_Close_Ratio'] = df['low'] / df['close']
        
        for i in range(1, 6):
            df[f'Prev_Close_{i}'] = df['close'].shift(i)
            df[f'Prev_Pct_Chg_{i}'] = df['pctChg'].shift(i) if 'pctChg' in df.columns else df['close'].pct_change().shift(i)
        
        return df
    
    def create_target_variables(self, df, target_type='both'):
        df = df.copy()
        
        if target_type in ['price', 'both']:
            df['Target_Price'] = df['close'].shift(-1)
        
        if target_type in ['direction', 'both']:
            df['Target_Direction'] = (df['close'].shift(-1) > df['close']).astype(int)
        
        return df
    
    def process_data(self, df, target_type='both'):
        df = self.clean_data(df)
        
        df = self.calculate_ma(df)
        df = self.calculate_macd(df)
        df = self.calculate_rsi(df)
        df = self.calculate_bollinger_bands(df)
        df = self.calculate_volume_indicators(df)
        df = self.calculate_kdj(df)
        df = self.create_price_features(df)
        df = self.create_target_variables(df, target_type)
        
        df = df.dropna().reset_index(drop=True)
        
        return df
    
    def split_data(self, df, feature_cols, target_col, test_size=0.2, time_based=True):
        if time_based:
            split_idx = int(len(df) * (1 - test_size))
            train_df = df.iloc[:split_idx]
            test_df = df.iloc[split_idx:]
            
            X_train = train_df[feature_cols].values
            y_train = train_df[target_col].values
            X_test = test_df[feature_cols].values
            y_test = test_df[target_col].values
            
            return X_train, X_test, y_train, y_test, train_df, test_df
        else:
            from sklearn.model_selection import train_test_split
            X = df[feature_cols].values
            y = df[target_col].values
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=False)
            return X_train, X_test, y_train, y_test, None, None
    
    def merge_sector_features(self, df, sector_df, sector_name):
        df = df.copy()
        sector_df = sector_df.copy()
        
        merged = pd.merge(df, sector_df[['date', f'{sector_name}_avg_pctChg', f'{sector_name}_avg_close']], 
                         on='date', how='left')
        
        for i in range(1, 6):
            merged[f'{sector_name}_lag_{i}_pctChg'] = merged[f'{sector_name}_avg_pctChg'].shift(i)
        
        merged[f'{sector_name}_ma5_pctChg'] = merged[f'{sector_name}_avg_pctChg'].rolling(window=5).mean()
        merged[f'{sector_name}_ma10_pctChg'] = merged[f'{sector_name}_avg_pctChg'].rolling(window=10).mean()
        
        merged['sector_correlation'] = merged['pctChg'].rolling(window=20).corr(merged[f'{sector_name}_avg_pctChg'])
        
        return merged
    
    def calculate_net_value(self, df, initial_investment=10000):
        df = df.copy()
        df['daily_return'] = df['pctChg'] / 100
        df['net_value'] = initial_investment * (1 + df['daily_return']).cumprod()
        df['net_value'] = df['net_value'].fillna(initial_investment)
        return df
    
    def get_feature_columns(self, df):
        exclude_cols = ['date', 'code', 'Target_Price', 'Target_Direction', 'adjustflag', 'peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM', 'turn']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols


if __name__ == '__main__':
    from data_fetcher import StockDataFetcher
    
    fetcher = StockDataFetcher()
    raw_df = fetcher.get_stock_data('sh.600000')
    
    if raw_df is not None:
        processor = StockDataProcessor()
        processed_df = processor.process_data(raw_df)
        print(f"处理后数据形状: {processed_df.shape}")
        print(f"特征列: {processor.get_feature_columns(processed_df)}")
        print(processed_df[['date', 'close', 'MA5', 'MA20', 'MACD', 'RSI', 'Target_Direction']].tail())
