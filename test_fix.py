import sys
sys.path.insert(0, '.')

from data_fetcher import StockDataFetcher
from data_processor import StockDataProcessor

print("=" * 60)
print("修复功能测试")
print("=" * 60)

fetcher = StockDataFetcher()
processor = StockDataProcessor()

# 测试1：检查股票名称获取
print("\n📋 测试1：股票名称获取")
print("-" * 60)
test_stocks = {
    'AAPL': '苹果公司',
    'MSFT': '微软公司',
    'sh.600000': '浦发银行',
    'sh.600519': '贵州茅台',
    'sz.000001': '平安银行',
}

for code, expected_name in test_stocks.items():
    name = fetcher.get_stock_name(code)
    status = "✓" if name == expected_name else "?"
    print(f"{status} {code}: {name} (期望: {expected_name})")

# 测试2：检查A股数据获取
print("\n📊 测试2：A股数据获取测试 (浦发银行 sh.600000)")
print("-" * 60)
try:
    df = fetcher.get_stock_data('sh.600000')
    if df is not None and len(df) > 0:
        print(f"✓ 成功获取 {len(df)} 条数据")
        print(f"  日期范围: {df['date'].min()} 至 {df['date'].max()}")
        print(f"  最新收盘价: {df['close'].iloc[-1]:.2f}")
    else:
        print("✗ 获取数据失败")
except Exception as e:
    print(f"✗ 发生错误: {str(e)}")

# 测试3：数据处理
print("\n🔧 测试3：数据处理")
print("-" * 60)
try:
    processed_df = processor.process_data(df)
    processed_df = processor.calculate_net_value(processed_df)
    print(f"✓ 数据处理完成，共 {len(processed_df)} 条数据")
    print(f"✓ 特征数量: {len(processor.get_feature_columns(processed_df))}")
    print(f"✓ 最新净值: {processed_df['net_value'].iloc[-1]:.2f}")
except Exception as e:
    print(f"✗ 处理失败: {str(e)}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试完成！")
print("=" * 60)
print("\n💡 启动 Web 界面命令:")
print("   streamlit run app.py")
