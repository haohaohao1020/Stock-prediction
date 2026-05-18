@echo off
echo ========================================
echo 股票预测系统启动
echo ========================================
echo.
echo 正在安装依赖...
pip install streamlit plotly yfinance -q
echo.
echo 正在启动 Streamlit Web 界面...
echo 浏览器会自动打开预测系统
echo.
streamlit run app.py
pause
