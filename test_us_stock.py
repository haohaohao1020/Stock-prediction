import sys
sys.path.insert(0, '.')

from data_fetcher import StockDataFetcher
from data_processor import StockDataProcessor

print("=" * 50)
print("测试美股数据获取功能")
print("=" * 50)

fetcher = StockDataFetcher()

try:
    print("\n1. 测试获取 AAPL 数据...")
    df = fetcher.get_stock_data('AAPL')
    
    if df is not None:
        print(f"   ✓ 获取成功，共 {len(df)} 条数据")
        print(f"   ✓ 日期范围: {df['date'].min()} 至 {df['date'].max()}")
        print("\n   数据预览:")
        print(df[['date', 'open', 'high', 'low', 'close', 'volume', 'pctChg']].tail())
    else:
        print("   ✗ 获取失败")
except Exception as e:
    print(f"   ✗ 错误: {e}")
    import traceback
    traceback.print_exc()

try:
    print("\n2. 测试板块识别...")
    sector = fetcher.get_stock_sector('AAPL')
    print(f"   ✓ AAPL 所属板块: {sector}")
except Exception as e:
    print(f"   ✗ 板块识别失败: {e}")

try:
    print("\n3. 测试板块数据获取...")
    sector_df = fetcher.get_sector_data('Technology')
    if sector_df is not None:
        print(f"   ✓ 板块数据获取成功，共 {len(sector_df)} 条")
        print(sector_df.tail())
    else:
        print("   ✗ 板块数据获取失败")
except Exception as e:
    print(f"   ✗ 错误: {e}")
    import traceback
    traceback.print_exc()

try:
    print("\n4. 测试完整数据处理流程...")
    if df is not None:
        processor = StockDataProcessor()
        processed_df = processor.process_data(df)
        print(f"   ✓ 数据处理完成，共 {len(processed_df)} 条数据")
        print(f"   ✓ 特征列数: {len(processor.get_feature_columns(processed_df))}")
        
        if sector_df is not None:
            merged_df = processor.merge_sector_features(processed_df, sector_df, 'Technology')
            merged_df = processor.calculate_net_value(merged_df)
            print(f"   ✓ 板块特征合并完成")
            print(f"   ✓ 净值计算完成")
            print(f"   最终特征列数: {len(processor.get_feature_columns(merged_df))}")
            
except Exception as e:
    print(f"   ✗ 数据处理失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 50)
print("测试完成")
print("=" * 50)
