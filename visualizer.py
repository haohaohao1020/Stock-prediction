import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import os
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class StockVisualizer:
    def __init__(self, output_dir='plots'):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def plot_price_with_ma(self, df, stock_code=''):
        fig, ax = plt.subplots(figsize=(15, 8))
        
        ax.plot(df['date'], df['close'], label='收盘价', color='blue', linewidth=1.5)
        
        if 'MA5' in df.columns:
            ax.plot(df['date'], df['MA5'], label='MA5', color='orange', linewidth=1, alpha=0.8)
        if 'MA10' in df.columns:
            ax.plot(df['date'], df['MA10'], label='MA10', color='green', linewidth=1, alpha=0.8)
        if 'MA20' in df.columns:
            ax.plot(df['date'], df['MA20'], label='MA20', color='red', linewidth=1, alpha=0.8)
        if 'MA60' in df.columns:
            ax.plot(df['date'], df['MA60'], label='MA60', color='purple', linewidth=1, alpha=0.8)
        
        ax.set_title(f'{stock_code} 股价走势与均线', fontsize=14, pad=20)
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('价格', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        filename = f"{self.output_dir}/price_ma_{stock_code.replace('.', '_')}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"图表已保存: {filename}")
        plt.close()
    
    def plot_bollinger_bands(self, df, stock_code=''):
        if 'BB_upper' not in df.columns:
            print("没有布林带数据，跳过绘图")
            return
        
        fig, ax = plt.subplots(figsize=(15, 8))
        
        ax.plot(df['date'], df['close'], label='收盘价', color='blue', linewidth=1.5)
        ax.plot(df['date'], df['BB_upper'], label='上轨', color='red', linewidth=1, linestyle='--')
        ax.plot(df['date'], df['BB_middle'], label='中轨', color='orange', linewidth=1)
        ax.plot(df['date'], df['BB_lower'], label='下轨', color='green', linewidth=1, linestyle='--')
        
        ax.fill_between(df['date'], df['BB_upper'], df['BB_lower'], alpha=0.1, color='gray')
        
        ax.set_title(f'{stock_code} 布林带', fontsize=14, pad=20)
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('价格', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        filename = f"{self.output_dir}/bollinger_{stock_code.replace('.', '_')}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_macd(self, df, stock_code=''):
        if 'MACD' not in df.columns:
            print("没有MACD数据，跳过绘图")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        
        ax1.plot(df['date'], df['close'], label='收盘价', color='blue', linewidth=1.5)
        ax1.set_title(f'{stock_code} 股价与MACD', fontsize=14, pad=20)
        ax1.set_ylabel('价格', fontsize=12)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(df['date'], df['MACD'], label='MACD', color='red', linewidth=1.5)
        ax2.plot(df['date'], df['Signal_Line'], label='信号线', color='blue', linewidth=1.5)
        
        colors = ['green' if x > 0 else 'red' for x in df['MACD_Hist']]
        ax2.bar(df['date'], df['MACD_Hist'], label='MACD柱', color=colors, alpha=0.5, width=1)
        
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_ylabel('MACD', fontsize=12)
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        filename = f"{self.output_dir}/macd_{stock_code.replace('.', '_')}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_rsi(self, df, stock_code=''):
        if 'RSI' not in df.columns:
            print("没有RSI数据，跳过绘图")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        
        ax1.plot(df['date'], df['close'], label='收盘价', color='blue', linewidth=1.5)
        ax1.set_title(f'{stock_code} 股价与RSI', fontsize=14, pad=20)
        ax1.set_ylabel('价格', fontsize=12)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(df['date'], df['RSI'], label='RSI', color='purple', linewidth=1.5)
        ax2.axhline(y=70, color='red', linestyle='--', linewidth=1, label='超买线(70)')
        ax2.axhline(y=30, color='green', linestyle='--', linewidth=1, label='超卖线(30)')
        ax2.axhline(y=50, color='gray', linestyle='-', linewidth=0.5)
        
        ax2.fill_between(df['date'], 70, 100, alpha=0.1, color='red')
        ax2.fill_between(df['date'], 0, 30, alpha=0.1, color='green')
        
        ax2.set_ylim(0, 100)
        ax2.set_ylabel('RSI', fontsize=12)
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        filename = f"{self.output_dir}/rsi_{stock_code.replace('.', '_')}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_kdj(self, df, stock_code=''):
        if 'K' not in df.columns:
            print("没有KDJ数据，跳过绘图")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        
        ax1.plot(df['date'], df['close'], label='收盘价', color='blue', linewidth=1.5)
        ax1.set_title(f'{stock_code} 股价与KDJ', fontsize=14, pad=20)
        ax1.set_ylabel('价格', fontsize=12)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(df['date'], df['K'], label='K', color='yellow', linewidth=1.5)
        ax2.plot(df['date'], df['D'], label='D', color='blue', linewidth=1.5)
        ax2.plot(df['date'], df['J'], label='J', color='purple', linewidth=1.5)
        
        ax2.axhline(y=80, color='red', linestyle='--', linewidth=1, label='超买线(80)')
        ax2.axhline(y=20, color='green', linestyle='--', linewidth=1, label='超卖线(20)')
        
        ax2.set_ylabel('KDJ', fontsize=12)
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        filename = f"{self.output_dir}/kdj_{stock_code.replace('.', '_')}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_volume(self, df, stock_code=''):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        
        ax1.plot(df['date'], df['close'], label='收盘价', color='blue', linewidth=1.5)
        ax1.set_title(f'{stock_code} 股价与成交量', fontsize=14, pad=20)
        ax1.set_ylabel('价格', fontsize=12)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        colors = ['red' if df['close'].iloc[i] >= df['open'].iloc[i] else 'green' for i in range(len(df))]
        ax2.bar(df['date'], df['volume'], label='成交量', color=colors, alpha=0.7, width=1)
        
        if 'Vol_MA5' in df.columns:
            ax2.plot(df['date'], df['Vol_MA5'], label='成交量MA5', color='orange', linewidth=1)
        if 'Vol_MA10' in df.columns:
            ax2.plot(df['date'], df['Vol_MA10'], label='成交量MA10', color='blue', linewidth=1)
        
        ax2.set_ylabel('成交量', fontsize=12)
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        filename = f"{self.output_dir}/volume_{stock_code.replace('.', '_')}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_predictions(self, dates, actual, predicted, stock_code='', model_name=''):
        fig, ax = plt.subplots(figsize=(15, 8))
        
        ax.plot(dates, actual, label='实际价格', color='blue', linewidth=1.5)
        ax.plot(dates, predicted, label='预测价格', color='red', linewidth=1.5, linestyle='--')
        
        ax.set_title(f'{stock_code} {model_name} 预测结果对比', fontsize=14, pad=20)
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('价格', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        filename = f"{self.output_dir}/prediction_{model_name}_{stock_code.replace('.', '_')}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"预测对比图已保存: {filename}")
        plt.close()
    
    def plot_feature_importance(self, importance_df, stock_code='', top_n=20):
        if importance_df is None or len(importance_df) == 0:
            print("没有特征重要性数据")
            return
        
        top_features = importance_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_pos = np.arange(len(top_features))
        ax.barh(y_pos, top_features['importance'], color='steelblue')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features['feature'], fontsize=10)
        ax.invert_yaxis()
        
        ax.set_title(f'{stock_code} 特征重要性 Top {top_n}', fontsize=14, pad=20)
        ax.set_xlabel('重要性', fontsize=12)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        filename = f"{self.output_dir}/feature_importance_{stock_code.replace('.', '_')}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_all_indicators(self, df, stock_code=''):
        self.plot_price_with_ma(df, stock_code)
        self.plot_bollinger_bands(df, stock_code)
        self.plot_macd(df, stock_code)
        self.plot_rsi(df, stock_code)
        self.plot_kdj(df, stock_code)
        self.plot_volume(df, stock_code)
        print(f"所有技术指标图表已保存到 {self.output_dir} 目录")


if __name__ == '__main__':
    from data_fetcher import StockDataFetcher
    from data_processor import StockDataProcessor
    
    fetcher = StockDataFetcher()
    processor = StockDataProcessor()
    
    raw_df = fetcher.get_stock_data('sh.600000')
    if raw_df is not None:
        processed_df = processor.process_data(raw_df)
        
        visualizer = StockVisualizer()
        visualizer.plot_all_indicators(processed_df, 'sh.600000')
