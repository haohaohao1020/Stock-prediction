import argparse
import os
import logging
from datetime import datetime
import pandas as pd

from data_fetcher import StockDataFetcher
from data_processor import StockDataProcessor
from model_trainer import StockModelTrainer
from visualizer import StockVisualizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('stock_prediction.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class StockPredictionPipeline:
    def __init__(self, stock_code, model_type='random_forest', task_type='price', data_source='baostock'):
        self.stock_code = stock_code
        self.model_type = model_type
        self.task_type = task_type
        self.data_source = data_source
        
        self.fetcher = StockDataFetcher()
        self.processor = StockDataProcessor()
        self.trainer = StockModelTrainer()
        self.visualizer = StockVisualizer()
        
        self.raw_data = None
        self.processed_data = None
        self.feature_cols = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.train_df = None
        self.test_df = None
    
    def fetch_data(self, start_date=None, end_date=None):
        logger.info(f"开始获取 {self.stock_code} 的股票数据...")
        self.raw_data = self.fetcher.get_stock_data(
            self.stock_code, 
            start_date=start_date, 
            end_date=end_date,
            source=self.data_source
        )
        if self.raw_data is None:
            raise Exception("数据获取失败")
        logger.info(f"成功获取 {len(self.raw_data)} 条数据")
        return self
    
    def load_local_data(self, filepath):
        logger.info(f"从本地加载数据: {filepath}")
        self.raw_data = self.fetcher.load_local_data(filepath)
        if self.raw_data is None:
            raise Exception("数据加载失败")
        logger.info(f"成功加载 {len(self.raw_data)} 条数据")
        return self
    
    def preprocess_data(self):
        logger.info("开始数据预处理...")
        self.processed_data = self.processor.process_data(self.raw_data)
        self.feature_cols = self.processor.get_feature_columns(self.processed_data)
        logger.info(f"预处理完成，共 {len(self.processed_data)} 条数据，{len(self.feature_cols)} 个特征")
        return self
    
    def split_data(self, test_size=0.2):
        logger.info(f"开始划分数据集，测试集比例: {test_size}")
        target_col = 'Target_Price' if self.task_type == 'price' else 'Target_Direction'
        self.X_train, self.X_test, self.y_train, self.y_test, self.train_df, self.test_df = \
            self.processor.split_data(self.processed_data, self.feature_cols, target_col, test_size)
        logger.info(f"训练集: {len(self.X_train)} 条，测试集: {len(self.X_test)} 条")
        return self
    
    def train_model(self, **kwargs):
        logger.info(f"开始训练 {self.model_type} 模型...")
        
        if self.task_type == 'price':
            if self.model_type == 'random_forest':
                self.trainer.train_random_forest_regressor(self.X_train, self.y_train, **kwargs)
            elif self.model_type == 'xgboost':
                self.trainer.train_xgboost_regressor(self.X_train, self.y_train, **kwargs)
            elif self.model_type == 'lstm':
                self.trainer.train_lstm_regressor(self.X_train, self.y_train, self.X_test, self.y_test, **kwargs)
            else:
                raise ValueError(f"不支持的模型类型: {self.model_type}")
        else:
            if self.model_type == 'random_forest':
                self.trainer.train_random_forest_classifier(self.X_train, self.y_train, **kwargs)
            elif self.model_type == 'xgboost':
                self.trainer.train_xgboost_classifier(self.X_train, self.y_train, **kwargs)
            elif self.model_type == 'lstm':
                self.trainer.train_lstm_classifier(self.X_train, self.y_train, self.X_test, self.y_test, **kwargs)
            else:
                raise ValueError(f"不支持的模型类型: {self.model_type}")
        
        logger.info("模型训练完成")
        return self
    
    def evaluate_model(self):
        logger.info("开始评估模型...")
        if self.task_type == 'price':
            metrics = self.trainer.evaluate_regressor(self.X_test, self.y_test)
        else:
            metrics = self.trainer.evaluate_classifier(self.X_test, self.y_test)
        return metrics
    
    def save_model(self, model_name=None):
        if model_name is None:
            model_name = f"{self.stock_code.replace('.', '_')}_{self.model_type}_{self.task_type}"
        self.trainer.save_model(model_name)
        return self
    
    def load_model(self, model_name):
        logger.info(f"加载模型: {model_name}")
        self.trainer.load_model(model_name)
        return self
    
    def predict_next_day(self):
        logger.info("预测下一个交易日...")
        latest_data = self.processed_data.iloc[-1]
        
        X_latest = self.processed_data[self.feature_cols].values
        predictions = self.trainer.predict(X_latest)
        
        if self.task_type == 'price':
            next_price = predictions[-1]
            current_price = latest_data['close']
            change_pct = (next_price - current_price) / current_price * 100
            logger.info(f"当前收盘价: {current_price:.2f}")
            logger.info(f"预测下一日收盘价: {next_price:.2f}")
            logger.info(f"预测涨跌幅: {change_pct:.2f}%")
            return {'current_price': current_price, 'predicted_price': next_price, 'change_pct': change_pct}
        else:
            direction = int(predictions[-1])
            direction_text = '上涨' if direction == 1 else '下跌'
            logger.info(f"预测下一日走势: {direction_text}")
            return {'direction': direction, 'direction_text': direction_text}
    
    def visualize(self):
        logger.info("开始生成可视化图表...")
        self.visualizer.plot_all_indicators(self.processed_data, self.stock_code)
        
        if self.test_df is not None:
            test_predictions = self.trainer.predict(self.X_test)
            
            mask = ~pd.isna(pd.Series(test_predictions))
            dates = self.test_df['date'].values[mask]
            actual = self.y_test[mask]
            predicted = test_predictions[mask]
            
            self.visualizer.plot_predictions(
                dates, actual, predicted, 
                self.stock_code, f'{self.model_type}_{self.task_type}'
            )
        
        if self.model_type in ['random_forest', 'xgboost']:
            importance = self.trainer.get_feature_importance(self.feature_cols)
            if importance is not None:
                self.visualizer.plot_feature_importance(importance, self.stock_code)
        
        logger.info("可视化完成")
        return self
    
    def run_full_pipeline(self, test_size=0.2, save_model=True, visualize=True, **model_kwargs):
        logger.info("=" * 50)
        logger.info(f"开始运行完整预测流程 - {self.stock_code}")
        logger.info("=" * 50)
        
        try:
            self.fetch_data()
            self.preprocess_data()
            self.split_data(test_size)
            self.train_model(**model_kwargs)
            self.evaluate_model()
            self.predict_next_day()
            
            if save_model:
                self.save_model()
            
            if visualize:
                self.visualize()
            
            logger.info("=" * 50)
            logger.info("流程执行完成！")
            logger.info("=" * 50)
            
        except Exception as e:
            logger.error(f"流程执行失败: {str(e)}", exc_info=True)
            raise


def main():
    parser = argparse.ArgumentParser(description='股票预测小程序')
    parser.add_argument('--stock', type=str, default='sh.600000', help='股票代码，如 sh.600000')
    parser.add_argument('--model', type=str, default='random_forest', choices=['random_forest', 'xgboost', 'lstm'], help='模型类型')
    parser.add_argument('--task', type=str, default='price', choices=['price', 'direction'], help='预测任务：price价格预测，direction涨跌预测')
    parser.add_argument('--source', type=str, default='baostock', choices=['baostock', 'tushare', 'akshare'], help='数据源')
    parser.add_argument('--test_size', type=float, default=0.2, help='测试集比例')
    parser.add_argument('--load_model', type=str, default=None, help='加载已训练的模型文件名')
    parser.add_argument('--no_train', action='store_true', help='不训练模型，仅加载预测')
    parser.add_argument('--no_plot', action='store_true', help='不生成图表')
    
    args = parser.parse_args()
    
    pipeline = StockPredictionPipeline(
        stock_code=args.stock,
        model_type=args.model,
        task_type=args.task,
        data_source=args.source
    )
    
    if args.load_model:
        pipeline.fetch_data()
        pipeline.preprocess_data()
        pipeline.load_model(args.load_model)
        pipeline.predict_next_day()
        if not args.no_plot:
            pipeline.visualize()
    else:
        pipeline.run_full_pipeline(
            test_size=args.test_size,
            save_model=True,
            visualize=not args.no_plot
        )


if __name__ == '__main__':
    main()
