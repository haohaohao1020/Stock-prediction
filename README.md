# 股票预测小程序

基于 Python 的股票预测工具，支持传统机器学习和深度学习模型，集成多种数据源和技术指标分析。

## 功能特点

- **多数据源支持**: Baostock、Tushare、AkShare
- **丰富的技术指标**: MA、MACD、RSI、布林带、KDJ 等
- **多种预测模型**: 随机森林、XGBoost、LSTM
- **两种预测任务**: 价格预测、涨跌方向预测
- **可视化展示**: 股价走势、技术指标、预测对比等
- **模型保存加载**: 支持模型持久化，无需重复训练

## 项目结构

```
Stock prediction/
├── main.py              # 主程序入口
├── data_fetcher.py      # 数据获取模块
├── data_processor.py    # 数据预处理模块
├── model_trainer.py     # 模型训练模块
├── visualizer.py        # 可视化模块
├── requirements.txt     # 依赖库列表
├── README.md           # 使用说明
├── data/              # 数据保存目录
├── models/            # 模型保存目录
├── plots/             # 图表保存目录
└── stock_prediction.log  # 日志文件
```

## 安装依赖

```bash
pip install -r requirements.txt
```

**可选安装**:
- TensorFlow (LSTM 模型需要): `pip install tensorflow`
- XGBoost: `pip install xgboost`

## 快速开始

### 方式一：使用 Streamlit Web 界面（推荐）

启动可视化 Web 界面，支持美股和 A股：

```bash
streamlit run app.py
```

浏览器会自动打开预测系统，支持：
- 实时输入股票代码（美股如 AAPL, MSFT；A股如 sh.600000）
- 选择预测模型（随机森林、XGBoost、LSTM）
- 交互式 K线图和技术指标
- 实时预测结果展示
- 板块特征自动识别和融合

### 方式二：命令行运行

使用默认参数运行（随机森林预测价格，浦发银行 sh.600000）：

```bash
python main.py
```

### 股票代码格式说明:
- **美股**：直接输入代码，如 `AAPL` (苹果), `MSFT` (微软), `GOOGL` (谷歌), `AMZN` (亚马逊), `NVDA` (英伟达), `TSLA` (特斯拉)
- **A股-上海**：`sh.` + 6位代码，如 `sh.600000` (浦发银行)
- **A股-深圳**：`sz.` + 6位代码，如 `sz.000001` (平安银行)

### 3. 选择模型类型

```bash
# 随机森林（默认）
python main.py --model random_forest

# XGBoost
python main.py --model xgboost

# LSTM 神经网络
python main.py --model lstm
```

### 4. 选择预测任务

```bash
# 预测明日收盘价（默认）
python main.py --task price

# 预测明日涨跌方向
python main.py --task direction
```

### 5. 选择数据源

```bash
# Baostock（默认，推荐）
python main.py --source baostock

# Tushare（需要注册获取 token）
python main.py --source tushare

# AkShare
python main.py --source akshare
```

### 6. 加载已训练模型进行预测

```bash
python main.py --stock sh.600000 --load_model sh_600000_random_forest_price
```

### 7. 不生成图表（加快运行速度）

```bash
python main.py --no_plot
```

## 模块说明

### 数据获取模块 (data_fetcher.py)
- `StockDataFetcher` 类：负责从不同数据源获取股票数据
- 支持 Baostock、Tushare、AkShare 三种数据源
- 自动保存数据到本地 CSV 文件

### 数据预处理模块 (data_processor.py)
- `StockDataProcessor` 类：数据清洗和特征工程
- 计算常用技术指标：MA、MACD、RSI、布林带、KDJ 等
- 生成训练目标变量（下一日收盘价、涨跌方向）
- 按时间顺序划分训练集和测试集

### 模型训练模块 (model_trainer.py)
- `StockModelTrainer` 类：模型训练和评估
- 支持回归和分类两种任务
- 集成随机森林、XGBoost、LSTM 三种模型
- 模型保存和加载功能
- 特征重要性分析

### 可视化模块 (visualizer.py)
- `StockVisualizer` 类：生成各类图表
- 股价与均线走势图
- MACD、RSI、KDJ 等技术指标图
- 布林带、成交量分析图
- 预测结果对比图
- 特征重要性柱状图

## 代码修改指南

### 更换数据源

在 `data_fetcher.py` 中：
- 修改 `fetch_baostock()`、`fetch_tushare()`、`fetch_akshare()` 方法
- 或新增其他数据源接口

### 调整技术指标

在 `data_processor.py` 中：
- 修改现有的指标计算方法
- 或新增 `calculate_xxx()` 方法计算新指标
- 在 `process_data()` 方法中调用新方法

### 更换预测模型

在 `model_trainer.py` 中：
- 新增 `train_xxx_regressor()` 或 `train_xxx_classifier()` 方法
- 在 `train_model()` 方法中添加新模型的分支
- 如支持 SVM、LightGBM 等

### 调整模型参数

在 `main.py` 的 `run_full_pipeline()` 调用中添加参数：

```python
pipeline.run_full_pipeline(
    n_estimators=200,  # 树的数量
    max_depth=15,      # 最大深度
    learning_rate=0.05 # 学习率（XGBoost/LSTM）
)
```

## 注意事项

1. **数据来源**: 免费数据源可能存在延迟或缺失，仅供学习使用
2. **模型局限性**: 股票市场受多种因素影响，预测结果仅供参考，不构成投资建议
3. **训练数据**: 建议使用至少 2 年以上的历史数据训练模型
4. **过拟合风险**: 深度学习模型容易过拟合，注意调整参数
5. **实盘交易**: 切勿直接使用本程序进行实盘交易

## 常见问题

### Q: 中文显示乱码怎么办？
A: 程序已配置中文字体，如仍有问题，请安装 SimHei 或 Microsoft YaHei 字体。

### Q: Baostock 连接失败？
A: 检查网络连接，Baostock 服务器有时会维护，可以换用 AkShare。

### Q: LSTM 模型训练很慢？
A: LSTM 需要更多计算资源，建议使用随机森林或 XGBoost 快速验证。

### Q: 如何查看生成的图表？
A: 所有图表保存在 `plots/` 目录下，使用图片浏览器打开即可。

## 更新日志

### v1.0.0 (2024-01-01)
- 初始版本发布
- 支持三种数据源
- 支持三种预测模型
- 支持多种技术指标可视化

## 免责声明

本程序仅供学习和研究使用，不构成任何投资建议。股市有风险，投资需谨慎。使用本程序进行交易所产生的任何损失，作者不承担任何责任。
