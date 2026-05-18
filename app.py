import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import os
import pickle

from data_fetcher import StockDataFetcher
from data_processor import StockDataProcessor
from model_trainer import StockModelTrainer

st.set_page_config(
    page_title="智能股票预测系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📈 智能股票预测系统")
st.markdown("---")

if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'model_results' not in st.session_state:
    st.session_state.model_results = {}
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'feature_cols' not in st.session_state:
    st.session_state.feature_cols = None
if 'stock_code' not in st.session_state:
    st.session_state.stock_code = None
if 'stock_name' not in st.session_state:
    st.session_state.stock_name = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'test_df' not in st.session_state:
    st.session_state.test_df = None

with st.sidebar:
    st.header("⚙️ 设置")
    
    stock_code = st.text_input("股票代码", value="sh.600000", 
                              help="美股如 AAPL, MSFT, GOOGL；A股如 sh.600000")
    
    prediction_type = st.selectbox(
        "预测类型",
        ["价格预测", "涨跌预测"]
    )
    
    train_days = st.slider("训练数据天数", min_value=180, max_value=1825, value=730, step=90)
    
    use_sector_features = st.checkbox("使用板块特征", value=True,
                                      help="加入同板块股票涨跌幅作为特征")
    
    train_all_models = st.checkbox("同时训练三种模型", value=True,
                                   help="训练随机森林、XGBoost、LSTM三种模型并对比结果")
    
    st.markdown("---")
    
    train_button = st.button("🚀 开始训练预测", type="primary", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 🔥 热门股票")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 美股")
        us_stocks = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "V", "NFLX"]
        for stock in us_stocks:
            if st.button(stock, use_container_width=True, key=f"us_{stock}"):
                stock_code = stock
    
    with col2:
        st.markdown("#### A股")
        cn_stocks = ["sh.600000", "sh.600519", "sz.000001", "sz.002594", "sh.601318", "sh.600036"]
        for stock in cn_stocks:
            if st.button(stock, use_container_width=True, key=f"cn_{stock}"):
                stock_code = stock

fetcher = StockDataFetcher()
processor = StockDataProcessor()

def train_single_model(model_name, X_train, y_train, X_test, y_test, task_type):
    trainer = StockModelTrainer()
    
    try:
        if task_type == 'price':
            if model_name == 'random_forest':
                trainer.train_random_forest_regressor(X_train, y_train)
            elif model_name == 'xgboost':
                trainer.train_xgboost_regressor(X_train, y_train)
            elif model_name == 'lstm':
                trainer.train_lstm_regressor(X_train, y_train)
        else:
            if model_name == 'random_forest':
                trainer.train_random_forest_classifier(X_train, y_train)
            elif model_name == 'xgboost':
                trainer.train_xgboost_classifier(X_train, y_train)
            elif model_name == 'lstm':
                trainer.train_lstm_classifier(X_train, y_train)
        
        predictions = trainer.predict(X_test)
        
        mask = ~pd.isna(pd.Series(predictions))
        predictions_clean = predictions[mask]
        y_test_clean = y_test[mask]
        
        metrics = {}
        if task_type == 'price':
            metrics['RMSE'] = np.sqrt(np.mean((predictions_clean - y_test_clean) ** 2))
            metrics['MAE'] = np.mean(np.abs(predictions_clean - y_test_clean))
            metrics['R2'] = 1 - np.sum((y_test_clean - predictions_clean) ** 2) / np.sum((y_test_clean - np.mean(y_test_clean)) ** 2)
        else:
            accuracy = np.mean(predictions_clean == y_test_clean)
            metrics['accuracy'] = accuracy
        
        full_predictions = trainer.predict(np.vstack([X_train, X_test]))
        
        return {
            'trainer': trainer,
            'metrics': metrics,
            'test_predictions': predictions,
            'full_predictions': full_predictions,
            'success': True
        }
    except Exception as e:
        st.warning(f"{model_name} 训练失败: {str(e)}")
        return {'success': False}

if train_button:
    with st.spinner("正在获取数据并训练模型..."):
        st.session_state.stock_code = stock_code
        st.session_state.stock_name = fetcher.get_stock_name(stock_code)
        
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=train_days)).strftime('%Y-%m-%d')
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text(f"正在获取 {st.session_state.stock_name} ({stock_code}) 的数据...")
        df = fetcher.get_stock_data(stock_code, start_date, end_date)
        progress_bar.progress(20)
        
        if df is None or len(df) < 100:
            st.error("获取数据失败或数据不足，请检查股票代码是否正确")
            st.stop()
        
        status_text.text(f"已获取 {len(df)} 条数据，正在处理数据...")
        processed_df = processor.process_data(df)
        progress_bar.progress(40)
        
        if use_sector_features:
            status_text.text("正在获取板块数据...")
            sector = fetcher.get_stock_sector(stock_code)
            try:
                sector_df = fetcher.get_sector_data(sector, start_date, end_date)
                if sector_df is not None:
                    processed_df = processor.merge_sector_features(processed_df, sector_df, sector)
                    processed_df = processed_df.dropna()
                    st.info(f"✓ 识别板块: {sector}，已添加板块特征")
            except:
                st.warning("板块数据获取失败，将使用个股特征进行训练")
        progress_bar.progress(50)
        
        processed_df = processor.calculate_net_value(processed_df, initial_investment=10000)
        st.session_state.processed_data = processed_df
        st.session_state.feature_cols = processor.get_feature_columns(processed_df)
        
        task = 'price' if prediction_type == "价格预测" else 'direction'
        target_col = 'Target_Price' if task == 'price' else 'Target_Direction'
        
        status_text.text("正在划分训练集和测试集...")
        X_train, X_test, y_train, y_test, train_df, test_df = processor.split_data(
            processed_df, st.session_state.feature_cols, target_col
        )
        
        st.session_state.X_train = X_train
        st.session_state.X_test = X_test
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test
        st.session_state.test_df = test_df
        progress_bar.progress(60)
        
        models_to_train = ['random_forest', 'xgboost', 'lstm'] if train_all_models else ['random_forest']
        model_results = {}
        
        total_models = len(models_to_train)
        for i, model_name in enumerate(models_to_train):
            model_display = {
                'random_forest': '随机森林',
                'xgboost': 'XGBoost',
                'lstm': 'LSTM神经网络'
            }
            status_text.text(f"正在训练 {model_display[model_name]} ({i+1}/{total_models})...")
            result = train_single_model(model_name, X_train, y_train, X_test, y_test, task)
            if result['success']:
                model_results[model_name] = result
            progress_bar.progress(60 + (i + 1) * 40 // total_models)
        
        st.session_state.model_results = model_results
        st.session_state.models_trained = True
        st.session_state.task = task
        
        status_text.text("训练完成！")
        progress_bar.progress(100)
        
        st.success(f"✅ {st.session_state.stock_name} ({stock_code}) 模型训练完成！")

if st.session_state.models_trained and st.session_state.stock_code == stock_code:
    processed_df = st.session_state.processed_data
    
    st.subheader(f"📊 {st.session_state.stock_name} ({stock_code}) 分析")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        latest_close = processed_df['close'].iloc[-1]
        st.metric("最新收盘价", f"${latest_close:.2f}" if '.' not in stock_code else f"¥{latest_close:.2f}")
    with col2:
        latest_pct = processed_df['pctChg'].iloc[-1]
        st.metric("最新涨跌幅", f"{latest_pct:.2f}%", delta=f"{latest_pct:.2f}%")
    with col3:
        net_value = processed_df['net_value'].iloc[-1]
        initial_value = 10000
        net_return = (net_value - initial_value) / initial_value * 100
        st.metric("当前净值", f"${net_value:.2f}" if '.' not in stock_code else f"¥{net_value:.2f}", 
                 delta=f"{net_return:.2f}%")
    with col4:
        st.metric("数据条数", len(processed_df))
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 模型对比预测", "📊 历史走势", "📉 技术指标", "🏆 特征重要性"])
    
    with tab1:
        st.subheader("三种模型预测结果对比")
        
        if len(st.session_state.model_results) > 0:
            col_metrics1, col_metrics2, col_metrics3 = st.columns(3)
            
            model_display = {
                'random_forest': '随机森林',
                'xgboost': 'XGBoost',
                'lstm': 'LSTM神经网络'
            }
            
            model_colors = {
                'random_forest': '#1f77b4',
                'xgboost': '#ff7f0e',
                'lstm': '#2ca02c'
            }
            
            cols = [col_metrics1, col_metrics2, col_metrics3]
            for i, (model_name, result) in enumerate(st.session_state.model_results.items()):
                if i < len(cols):
                    with cols[i]:
                        st.markdown(f"### <span style='color:{model_colors[model_name]}'>{model_display[model_name]}</span>", unsafe_allow_html=True)
                        metrics = result['metrics']
                        if st.session_state.task == 'price':
                            st.metric("RMSE", f"{metrics['RMSE']:.4f}")
                            st.metric("MAE", f"{metrics['MAE']:.4f}")
                            st.metric("R²", f"{metrics['R2']:.4f}")
                        else:
                            st.metric("准确率", f"{metrics['accuracy']:.4f}")
            
            st.markdown("---")
            st.subheader("测试集预测对比图")
            
            test_dates = st.session_state.test_df['date'].values
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=test_dates, 
                y=st.session_state.y_test, 
                name='实际价格' if st.session_state.task == 'price' else '实际涨跌',
                line=dict(color='#d62728', width=2)
            ))
            
            for model_name, result in st.session_state.model_results.items():
                predictions = result['test_predictions']
                fig.add_trace(go.Scatter(
                    x=test_dates, 
                    y=predictions, 
                    name=model_display[model_name],
                    line=dict(color=model_colors[model_name], width=1.5, dash='dot')
                ))
            
            fig.update_layout(
                title="三种模型预测结果对比",
                xaxis_title="日期",
                yaxis_title="价格" if st.session_state.task == 'price' else "涨跌方向",
                height=500,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            st.subheader("🔮 明日预测对比")
            
            latest_features = processed_df[st.session_state.feature_cols].values
            current_price = processed_df['close'].iloc[-1]
            current_net_value = processed_df['net_value'].iloc[-1]
            
            pred_data = []
            for model_name, result in st.session_state.model_results.items():
                all_preds = result['trainer'].predict(latest_features)
                next_pred = all_preds[-1]
                
                if st.session_state.task == 'price':
                    predicted_change = (next_pred - current_price) / current_price * 100
                    predicted_net_value = current_net_value * (1 + predicted_change / 100)
                    pred_data.append({
                        '模型': model_display[model_name],
                        '预测收盘价': f"{next_pred:.2f}",
                        '预测涨跌幅': f"{predicted_change:.2f}%",
                        '预测净值': f"{predicted_net_value:.2f}"
                    })
                else:
                    direction = "上涨📈" if next_pred == 1 else "下跌📉"
                    pred_data.append({
                        '模型': model_display[model_name],
                        '预测方向': direction
                    })
            
            pred_df = pd.DataFrame(pred_data)
            st.table(pred_df.style.apply(lambda x: ['background: #d4edda' if '涨' in str(v) else 'background: #f8d7da' if '跌' in str(v) else '' for v in x], axis=1))
            
            if st.session_state.task == 'price':
                avg_pred = np.mean([float(d['预测收盘价']) for d in pred_data])
                avg_change = (avg_pred - current_price) / current_price * 100
                avg_net_value = current_net_value * (1 + avg_change / 100)
                
                st.markdown(f"### 🎯 综合预测 (三模型平均)")
                col_avg1, col_avg2, col_avg3 = st.columns(3)
                with col_avg1:
                    st.metric("平均预测收盘价", f"{avg_pred:.2f}", delta=f"{avg_change:.2f}%")
                with col_avg2:
                    st.metric("平均预测涨跌幅", f"{avg_change:.2f}%")
                with col_avg3:
                    st.metric("平均预测净值", f"{avg_net_value:.2f}")
    
    with tab2:
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=processed_df['date'],
            open=processed_df['open'],
            high=processed_df['high'],
            low=processed_df['low'],
            close=processed_df['close'],
            name='K线'
        ))
        fig.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['MA5'], name='MA5', line=dict(color='orange')))
        fig.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['MA20'], name='MA20', line=dict(color='red')))
        
        fig.update_layout(title=f"{st.session_state.stock_name} 股价走势", xaxis_title="日期", yaxis_title="价格", height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['net_value'], name='净值', line=dict(color='purple')))
        fig2.update_layout(title="净值曲线 (初始投资 10000)", xaxis_title="日期", yaxis_title="净值", height=350)
        st.plotly_chart(fig2, use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            fig_macd = go.Figure()
            fig_macd.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['MACD'], name='MACD'))
            fig_macd.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['Signal_Line'], name='信号线'))
            colors = ['red' if x < 0 else 'green' for x in processed_df['MACD_Hist']]
            fig_macd.add_trace(go.Bar(x=processed_df['date'], y=processed_df['MACD_Hist'], name='MACD柱', marker_color=colors))
            fig_macd.update_layout(title="MACD 指标", height=300)
            st.plotly_chart(fig_macd, use_container_width=True)
        
        with col2:
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['RSI'], name='RSI', line=dict(color='purple')))
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="超买线")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="超卖线")
            fig_rsi.update_layout(title="RSI 指标", height=300)
            st.plotly_chart(fig_rsi, use_container_width=True)
        
        col3, col4 = st.columns(2)
        
        with col3:
            fig_kdj = go.Figure()
            fig_kdj.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['K'], name='K', line=dict(color='yellow')))
            fig_kdj.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['D'], name='D', line=dict(color='blue')))
            fig_kdj.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['J'], name='J', line=dict(color='purple')))
            fig_kdj.update_layout(title="KDJ 指标", height=300)
            st.plotly_chart(fig_kdj, use_container_width=True)
        
        with col4:
            volume_colors = ['red' if processed_df['close'].iloc[i] >= processed_df['open'].iloc[i] 
                           else 'green' for i in range(len(processed_df))]
            fig_vol = go.Figure()
            fig_vol.add_trace(go.Bar(x=processed_df['date'], y=processed_df['volume'], 
                                    marker_color=volume_colors, name='成交量'))
            if 'Vol_MA5' in processed_df.columns:
                fig_vol.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['Vol_MA5'], 
                                            name='成交量MA5', line=dict(color='orange')))
            fig_vol.update_layout(title="成交量", height=300)
            st.plotly_chart(fig_vol, use_container_width=True)
    
    with tab4:
        st.subheader("特征重要性分析")
        
        if 'random_forest' in st.session_state.model_results:
            trainer = st.session_state.model_results['random_forest']['trainer']
            if hasattr(trainer.model, 'feature_importances_'):
                importance = pd.DataFrame({
                    'feature': st.session_state.feature_cols,
                    'importance': trainer.model.feature_importances_
                }).sort_values('importance', ascending=False).head(20)
                
                fig = px.bar(importance, x='importance', y='feature', orientation='h',
                            title='Top 20 特征重要性 (基于随机森林模型)', height=600)
                fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(importance, use_container_width=True)
            else:
                st.info("当前模型不支持特征重要性分析")
        else:
            st.info("请训练随机森林模型以查看特征重要性")

st.markdown("---")
st.markdown("### 💡 使用说明")
st.markdown("""
1. **输入股票代码**：在左侧输入框输入股票代码，或点击下方热门股票快速选择
2. **设置参数**：选择预测类型、训练数据天数，是否使用板块特征和是否同时训练三种模型
3. **开始训练**：点击"开始训练预测"按钮，系统会自动获取数据并训练模型
4. **查看结果**：在各标签页查看历史走势、预测对比、技术指标和特征重要性

**支持的股票代码格式**：
- 🇺🇸 美股：直接输入代码，如 `AAPL` (苹果), `MSFT` (微软), `GOOGL` (谷歌)
- 🇨🇳 A股-上海：`sh.` + 6位代码，如 `sh.600000` (浦发银行)
- 🇨🇳 A股-深圳：`sz.` + 6位代码，如 `sz.000001` (平安银行)
""")

st.markdown("### ⚠️ 免责声明")
st.warning("本系统仅供学习研究使用，不构成任何投资建议。股市有风险，投资需谨慎。")
