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
    page_title="股票预测系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📈 智能股票预测系统")
st.markdown("---")

if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'feature_cols' not in st.session_state:
    st.session_state.feature_cols = None
if 'stock_code' not in st.session_state:
    st.session_state.stock_code = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None

with st.sidebar:
    st.header("⚙️ 设置")
    
    stock_code = st.text_input("股票代码", value="AAPL", 
                              help="美股如 AAPL, MSFT, GOOGL；A股如 sh.600000")
    
    prediction_type = st.selectbox(
        "预测类型",
        ["价格预测", "涨跌预测", "两者都预测"]
    )
    
    model_type = st.selectbox(
        "模型选择",
        ["随机森林", "XGBoost", "LSTM"]
    )
    
    train_days = st.slider("训练数据天数", min_value=365, max_value=1825, value=730, step=365)
    
    use_sector_features = st.checkbox("使用板块特征", value=True,
                                      help="加入同板块股票涨跌幅作为特征")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        train_button = st.button("🚀 训练模型", type="primary", use_container_width=True)
    with col2:
        predict_button = st.button("🔮 预测", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 热门股票")
    hot_stocks = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "sh.600000", "sz.000001"]
    for stock in hot_stocks:
        if st.button(stock, use_container_width=True):
            stock_code = stock

fetcher = StockDataFetcher()
processor = StockDataProcessor()
trainer = StockModelTrainer()

def get_model_name(model_type):
    model_map = {
        "随机森林": "random_forest",
        "XGBoost": "xgboost",
        "LSTM": "lstm"
    }
    return model_map[model_type]

if train_button:
    with st.spinner("正在获取数据并训练模型..."):
        st.session_state.stock_code = stock_code
        
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=train_days)).strftime('%Y-%m-%d')
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("正在获取股票数据...")
        df = fetcher.get_stock_data(stock_code, start_date, end_date)
        progress_bar.progress(20)
        
        if df is None or len(df) < 100:
            st.error("获取数据失败或数据不足，请检查股票代码")
            st.stop()
        
        status_text.text(f"已获取 {len(df)} 条数据，正在处理数据...")
        processed_df = processor.process_data(df)
        progress_bar.progress(40)
        
        if use_sector_features:
            status_text.text("正在获取板块数据...")
            sector = fetcher.get_stock_sector(stock_code)
            st.info(f"识别板块：{sector}")
            sector_df = fetcher.get_sector_data(sector, start_date, end_date)
            if sector_df is not None:
                processed_df = processor.merge_sector_features(processed_df, sector_df, sector)
                processed_df = processed_df.dropna()
        progress_bar.progress(60)
        
        processed_df = processor.calculate_net_value(processed_df, initial_investment=10000)
        st.session_state.processed_data = processed_df
        st.session_state.feature_cols = processor.get_feature_columns(processed_df)
        
        task = "price" if prediction_type == "价格预测" else "direction" if prediction_type == "涨跌预测" else "price"
        
        status_text.text(f"正在训练 {model_type} 模型...")
        target_col = 'Target_Price' if task == 'price' else 'Target_Direction'
        
        X_train, X_test, y_train, y_test, train_df, test_df = processor.split_data(
            processed_df, st.session_state.feature_cols, target_col
        )
        
        model_name = get_model_name(model_type)
        
        if task == 'price':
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
        
        progress_bar.progress(80)
        
        status_text.text("评估模型...")
        if task == 'price':
            metrics = trainer.evaluate_regressor(X_test, y_test)
        else:
            metrics = trainer.evaluate_classifier(X_test, y_test)
        
        progress_bar.progress(100)
        status_text.text("训练完成！")
        
        st.session_state.trainer = trainer
        st.session_state.model_trained = True
        st.session_state.task = task
        st.session_state.X_test = X_test
        st.session_state.y_test = y_test
        st.session_state.test_df = test_df
        st.session_state.metrics = metrics
        
        st.success("✅ 模型训练完成！")

if st.session_state.model_trained and st.session_state.stock_code == stock_code:
    processed_df = st.session_state.processed_data
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 数据概览", "📈 预测结果", "📉 技术指标", "🏆 特征重要性"])
    
    with tab1:
        st.subheader(f"{stock_code} 历史数据")
        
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
        
        fig.update_layout(title=f"{stock_code} 股价走势", xaxis_title="日期", yaxis_title="价格", height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=processed_df['date'], y=processed_df['net_value'], name='净值', line=dict(color='purple')))
        fig2.update_layout(title="净值曲线", xaxis_title="日期", yaxis_title="净值", height=300)
        st.plotly_chart(fig2, use_container_width=True)
    
    with tab2:
        st.subheader("模型预测结果")
        
        if 'metrics' in st.session_state:
            metrics = st.session_state.metrics
            col1, col2, col3 = st.columns(3)
            
            if st.session_state.task == 'price':
                with col1:
                    st.metric("均方根误差 (RMSE)", f"{metrics['RMSE']:.4f}")
                with col2:
                    st.metric("平均绝对误差 (MAE)", f"{metrics['MAE']:.4f}")
                with col3:
                    st.metric("决定系数 (R²)", f"{metrics['R2']:.4f}")
            else:
                with col1:
                    st.metric("准确率", f"{metrics['accuracy']:.4f}")
        
        if 'test_df' in st.session_state and 'X_test' in st.session_state:
            test_df = st.session_state.test_df
            predictions = st.session_state.trainer.predict(st.session_state.X_test)
            
            mask = ~pd.isna(pd.Series(predictions))
            test_dates = test_df['date'].values[mask]
            actual = st.session_state.y_test[mask]
            predicted = predictions[mask]
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=test_dates, y=actual, name='实际值', line=dict(color='blue')))
            fig.add_trace(go.Scatter(x=test_dates, y=predicted, name='预测值', line=dict(color='red', dash='dash')))
            fig.update_layout(title="测试集预测对比", xaxis_title="日期", yaxis_title="价格", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        if predict_button or train_button:
            st.markdown("---")
            st.subheader("🔮 明日预测")
            
            latest_features = processed_df[st.session_state.feature_cols].values
            all_predictions = st.session_state.trainer.predict(latest_features)
            next_prediction = all_predictions[-1]
            
            current_price = processed_df['close'].iloc[-1]
            
            col1, col2, col3 = st.columns(3)
            
            if st.session_state.task == 'price':
                predicted_change = (next_prediction - current_price) / current_price * 100
                
                with col1:
                    st.metric("当前收盘价", f"{current_price:.2f}")
                with col2:
                    st.metric("预测收盘价", f"{next_prediction:.2f}", 
                             delta=f"{predicted_change:.2f}%")
                with col3:
                    current_net_value = processed_df['net_value'].iloc[-1]
                    predicted_net_value = current_net_value * (1 + predicted_change / 100)
                    st.metric("预测净值", f"{predicted_net_value:.2f}", 
                             delta=f"{predicted_change:.2f}%")
                
                if predicted_change > 0:
                    st.success(f"📈 预测上涨 {predicted_change:.2f}%")
                else:
                    st.error(f"📉 预测下跌 {abs(predicted_change):.2f}%")
            else:
                with col1:
                    st.metric("当前收盘价", f"{current_price:.2f}")
                with col2:
                    direction = "上涨" if next_prediction == 1 else "下跌"
                    st.metric("预测方向", direction, delta="+" if next_prediction == 1 else "-")
                with col3:
                    st.metric("预测置信度", "模型输出")
                
                if next_prediction == 1:
                    st.success("📈 预测上涨")
                else:
                    st.error("📉 预测下跌")
    
    with tab3:
        st.subheader("技术指标分析")
        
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
        
        if hasattr(st.session_state.trainer.model, 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': st.session_state.feature_cols,
                'importance': st.session_state.trainer.model.feature_importances_
            }).sort_values('importance', ascending=False).head(20)
            
            fig = px.bar(importance, x='importance', y='feature', orientation='h',
                        title='Top 20 特征重要性', height=600)
            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(importance, use_container_width=True)
        else:
            st.info("当前模型不支持特征重要性分析")

st.markdown("---")
st.markdown("### 📝 使用说明")
st.markdown("""
1. **美股代码**：直接输入代码，如 AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA
2. **A股代码**：输入带前缀，如 sh.600000 (浦发银行), sz.000001 (平安银行)
3. **训练模型**：点击训练按钮，系统会自动获取数据、计算技术指标、训练模型
4. **查看预测**：训练完成后切换到预测结果标签页查看详细预测
5. **板块特征**：启用后会加入同板块股票数据，提升预测准确性
""")

st.markdown("### ⚠️ 免责声明")
st.warning("本系统仅供学习研究使用，不构成任何投资建议。股市有风险，投资需谨慎。")
