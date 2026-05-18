import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')


class StockModelTrainer:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        self.scaler = StandardScaler()
        self.model = None
        self.model_type = None
    
    def train_random_forest_regressor(self, X_train, y_train, n_estimators=100, max_depth=10, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        self.model_type = 'rf_regressor'
        return self.model
    
    def train_random_forest_classifier(self, X_train, y_train, n_estimators=100, max_depth=10, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        self.model_type = 'rf_classifier'
        return self.model
    
    def train_xgboost_regressor(self, X_train, y_train, n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42):
        try:
            import xgboost as xgb
            self.model = xgb.XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=random_state,
                n_jobs=-1
            )
            self.model.fit(X_train, y_train)
            self.model_type = 'xgb_regressor'
            return self.model
        except ImportError:
            print("XGBoost 未安装，使用随机森林替代")
            return self.train_random_forest_regressor(X_train, y_train)
    
    def train_xgboost_classifier(self, X_train, y_train, n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42):
        try:
            import xgboost as xgb
            self.model = xgb.XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=random_state,
                n_jobs=-1,
                use_label_encoder=False,
                eval_metric='logloss'
            )
            self.model.fit(X_train, y_train)
            self.model_type = 'xgb_classifier'
            return self.model
        except ImportError:
            print("XGBoost 未安装，使用随机森林替代")
            return self.train_random_forest_classifier(X_train, y_train)
    
    def create_lstm_data(self, X, y, time_steps=30):
        Xs, ys = [], []
        for i in range(len(X) - time_steps):
            Xs.append(X[i:(i + time_steps)])
            ys.append(y[i + time_steps])
        return np.array(Xs), np.array(ys)
    
    def train_lstm_regressor(self, X_train, y_train, X_test=None, y_test=None, time_steps=30, epochs=50, batch_size=32):
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.optimizers import Adam
            
            X_train_scaled = self.scaler.fit_transform(X_train)
            if X_test is not None:
                X_test_scaled = self.scaler.transform(X_test)
            
            X_train_lstm, y_train_lstm = self.create_lstm_data(X_train_scaled, y_train, time_steps)
            
            self.model = Sequential([
                LSTM(units=50, return_sequences=True, input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])),
                Dropout(0.2),
                LSTM(units=50, return_sequences=False),
                Dropout(0.2),
                Dense(units=25),
                Dense(units=1)
            ])
            
            self.model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
            
            self.model.fit(
                X_train_lstm, y_train_lstm,
                batch_size=batch_size,
                epochs=epochs,
                validation_split=0.1,
                verbose=1
            )
            
            self.model_type = 'lstm_regressor'
            self.time_steps = time_steps
            return self.model
        except ImportError:
            print("TensorFlow 未安装，使用随机森林替代")
            return self.train_random_forest_regressor(X_train, y_train)
    
    def train_lstm_classifier(self, X_train, y_train, X_test=None, y_test=None, time_steps=30, epochs=50, batch_size=32):
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.optimizers import Adam
            
            X_train_scaled = self.scaler.fit_transform(X_train)
            if X_test is not None:
                X_test_scaled = self.scaler.transform(X_test)
            
            X_train_lstm, y_train_lstm = self.create_lstm_data(X_train_scaled, y_train, time_steps)
            
            self.model = Sequential([
                LSTM(units=50, return_sequences=True, input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])),
                Dropout(0.2),
                LSTM(units=50, return_sequences=False),
                Dropout(0.2),
                Dense(units=25, activation='relu'),
                Dense(units=1, activation='sigmoid')
            ])
            
            self.model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
            
            self.model.fit(
                X_train_lstm, y_train_lstm,
                batch_size=batch_size,
                epochs=epochs,
                validation_split=0.1,
                verbose=1
            )
            
            self.model_type = 'lstm_classifier'
            self.time_steps = time_steps
            return self.model
        except ImportError:
            print("TensorFlow 未安装，使用随机森林替代")
            return self.train_random_forest_classifier(X_train, y_train)
    
    def predict(self, X):
        if self.model is None:
            raise Exception("模型未训练，请先训练模型")
        
        if 'lstm' in self.model_type:
            X_scaled = self.scaler.transform(X)
            if len(X_scaled) < self.time_steps:
                raise Exception(f"LSTM 模型需要至少 {self.time_steps} 条数据进行预测")
            
            X_lstm, _ = self.create_lstm_data(X_scaled, np.zeros(len(X_scaled)), self.time_steps)
            predictions = self.model.predict(X_lstm, verbose=0)
            
            pad_length = len(X) - len(predictions)
            predictions = np.pad(predictions.flatten(), (pad_length, 0), mode='constant', constant_values=np.nan)
            
            if 'classifier' in self.model_type:
                return (predictions > 0.5).astype(int)
            return predictions
        else:
            return self.model.predict(X)
    
    def evaluate_regressor(self, X_test, y_test):
        predictions = self.predict(X_test)
        
        mask = ~np.isnan(predictions)
        y_test_clean = y_test[mask]
        predictions_clean = predictions[mask]
        
        mse = mean_squared_error(y_test_clean, predictions_clean)
        mae = mean_absolute_error(y_test_clean, predictions_clean)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_clean, predictions_clean)
        
        metrics = {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2
        }
        
        print("回归模型评估结果:")
        print(f"均方误差 (MSE): {mse:.4f}")
        print(f"平均绝对误差 (MAE): {mae:.4f}")
        print(f"均方根误差 (RMSE): {rmse:.4f}")
        print(f"决定系数 (R²): {r2:.4f}")
        
        return metrics
    
    def evaluate_classifier(self, X_test, y_test):
        predictions = self.predict(X_test)
        
        mask = ~np.isnan(predictions)
        y_test_clean = y_test[mask]
        predictions_clean = predictions[mask].astype(int)
        
        accuracy = accuracy_score(y_test_clean, predictions_clean)
        
        print("分类模型评估结果:")
        print(f"准确率: {accuracy:.4f}")
        print("\n分类报告:")
        print(classification_report(y_test_clean, predictions_clean))
        
        return {'accuracy': accuracy}
    
    def save_model(self, filename):
        filepath = f"{self.model_dir}/{filename}"
        
        if 'lstm' in self.model_type:
            self.model.save(f"{filepath}_model.h5")
            with open(f"{filepath}_scaler.pkl", 'wb') as f:
                pickle.dump({'scaler': self.scaler, 'model_type': self.model_type, 'time_steps': self.time_steps}, f)
        else:
            with open(f"{filepath}.pkl", 'wb') as f:
                pickle.dump({'model': self.model, 'model_type': self.model_type}, f)
        
        print(f"模型已保存到: {filepath}")
    
    def load_model(self, filename):
        filepath = f"{self.model_dir}/{filename}"
        
        if os.path.exists(f"{filepath}_scaler.pkl"):
            from tensorflow.keras.models import load_model
            self.model = load_model(f"{filepath}_model.h5")
            with open(f"{filepath}_scaler.pkl", 'rb') as f:
                data = pickle.load(f)
                self.scaler = data['scaler']
                self.model_type = data['model_type']
                self.time_steps = data['time_steps']
        elif os.path.exists(f"{filepath}.pkl"):
            with open(f"{filepath}.pkl", 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.model_type = data['model_type']
        else:
            raise FileNotFoundError(f"模型文件不存在: {filepath}")
        
        print(f"模型已加载: {self.model_type}")
        return self.model
    
    def get_feature_importance(self, feature_names):
        if hasattr(self.model, 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            return importance
        else:
            print("当前模型不支持特征重要性分析")
            return None


if __name__ == '__main__':
    from data_fetcher import StockDataFetcher
    from data_processor import StockDataProcessor
    
    fetcher = StockDataFetcher()
    processor = StockDataProcessor()
    
    raw_df = fetcher.get_stock_data('sh.600000')
    if raw_df is not None:
        processed_df = processor.process_data(raw_df)
        feature_cols = processor.get_feature_columns(processed_df)
        
        X_train, X_test, y_train, y_test, _, _ = processor.split_data(
            processed_df, feature_cols, 'Target_Price'
        )
        
        trainer = StockModelTrainer()
        trainer.train_random_forest_regressor(X_train, y_train)
        trainer.evaluate_regressor(X_test, y_test)
