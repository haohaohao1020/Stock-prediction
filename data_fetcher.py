import pandas as pd
import os
from datetime import datetime, timedelta

try:
    import tushare as ts
    TUSHARE_AVAILABLE = True
except ImportError:
    TUSHARE_AVAILABLE = False
    ts = None

try:
    import baostock as bs
    BAOSTOCK_AVAILABLE = True
except ImportError:
    BAOSTOCK_AVAILABLE = False
    bs = None

try:
    import akshare as ak
    AKSHARE_AVAILABLE = True
except ImportError:
    AKSHARE_AVAILABLE = False
    ak = None

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    yf = None


class StockDataFetcher:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        
    def fetch_baostock(self, stock_code, start_date=None, end_date=None):
        if not BAOSTOCK_AVAILABLE:
            raise Exception("baostock 未安装，请执行: pip install baostock")
        
        lg = bs.login()
        if lg.error_code != '0':
            raise Exception(f"Baostock login failed: {lg.error_msg}")
        
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365*3)).strftime('%Y-%m-%d')
        
        rs = bs.query_history_k_data_plus(
            stock_code,
            "date,code,open,high,low,close,volume,amount,adjustflag,turn,tradestatus,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM,isST",
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="3"
        )
        
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        
        bs.logout()
        
        df = pd.DataFrame(data_list, columns=rs.fields)
        
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg', 'peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df['date'] = pd.to_datetime(df['date'])
        df = df[df['tradestatus'] == '1']
        df = df.drop(['tradestatus', 'isST'], axis=1)
        
        return df
    
    def fetch_tushare(self, stock_code, start_date=None, end_date=None):
        if not TUSHARE_AVAILABLE:
            raise Exception("tushare 未安装，请执行: pip install tushare")
        
        ts.set_token('your_token_here')
        pro = ts.pro_api()
        
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365*3)).strftime('%Y%m%d')
        
        df = pro.daily(ts_code=stock_code, start_date=start_date, end_date=end_date)
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        df = df.rename(columns={'trade_date': 'date'})
        df = df.sort_values('date').reset_index(drop=True)
        return df
    
    def fetch_akshare(self, stock_code, start_date=None, end_date=None):
        if not AKSHARE_AVAILABLE:
            raise Exception("akshare 未安装，请执行: pip install akshare")
        
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365*3)).strftime('%Y%m%d')
        
        stock_code_ak = stock_code.replace('.', '')[-6:]
        df = ak.stock_zh_a_hist(symbol=stock_code_ak, period="daily", start_date=start_date, end_date=end_date, adjust="qfq")
        
        df = df.rename(columns={
            '日期': 'date',
            '开盘': 'open',
            '最高': 'high',
            '最低': 'low',
            '收盘': 'close',
            '成交量': 'volume',
            '成交额': 'amount',
            '涨跌幅': 'pctChg'
        })
        df['date'] = pd.to_datetime(df['date'])
        df['code'] = stock_code
        return df
    
    def fetch_yfinance(self, stock_code, start_date=None, end_date=None):
        if not YFINANCE_AVAILABLE:
            raise Exception("yfinance 未安装，请执行: pip install yfinance")
        
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365*3)).strftime('%Y-%m-%d')
        
        import time
        max_retries = 3
        df = None
        
        for attempt in range(max_retries):
            try:
                ticker = yf.Ticker(stock_code)
                df = ticker.history(start=start_date, end=end_date, timeout=30)
                
                if df is not None and len(df) > 0:
                    break
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                else:
                    raise Exception(f"获取数据失败: {str(e)}")
        
        if df is None or len(df) == 0:
            raise Exception(f"未获取到股票 {stock_code} 的数据，请检查股票代码是否正确")
        
        df = df.reset_index()
        df = df.rename(columns={
            'Date': 'date',
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume'
        })
        
        df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
        df['code'] = stock_code
        df['pctChg'] = df['close'].pct_change() * 100
        
        return df
    
    def get_stock_name(self, stock_code):
        if '.' in stock_code:
            stock_map = {
                'sh.600000': '浦发银行',
                'sh.600519': '贵州茅台',
                'sz.000001': '平安银行',
                'sz.000002': '万科A',
                'sh.601318': '中国平安',
                'sh.600036': '招商银行',
                'sz.002594': '比亚迪',
                'sh.601899': '紫金矿业',
            }
            return stock_map.get(stock_code, stock_code)
        else:
            us_stock_map = {
                'AAPL': '苹果公司',
                'MSFT': '微软公司',
                'GOOGL': '谷歌',
                'GOOG': '谷歌',
                'AMZN': '亚马逊',
                'META': 'Meta平台',
                'NVDA': '英伟达',
                'TSLA': '特斯拉',
                'JPM': '摩根大通',
                'V': 'Visa',
                'JNJ': '强生',
                'WMT': '沃尔玛',
                'PG': '宝洁',
                'MA': '万事达卡',
                'UNH': '联合健康',
                'HD': '家得宝',
                'DIS': '迪士尼',
                'BAC': '美国银行',
                'NFLX': '奈飞',
                'ADBE': 'Adobe',
            }
            name = us_stock_map.get(stock_code.upper(), None)
            if name:
                return name
        
        try:
            if YFINANCE_AVAILABLE and '.' not in stock_code:
                ticker = yf.Ticker(stock_code)
                info = ticker.info
                if 'longName' in info:
                    return info['longName']
        except:
            pass
        
        return stock_code
    
    def get_sector_etf_map(self):
        sector_map = {
            'Technology': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA'],
            'Healthcare': ['JNJ', 'UNH', 'PFE', 'ABBV', 'MRK', 'TMO', 'ABT'],
            'Finance': ['JPM', 'BAC', 'WFC', 'C', 'GS', 'MS', 'AXP'],
            'Energy': ['XOM', 'CVX', 'COP', 'BP', 'TOT', 'SLB', 'OXY'],
            'Consumer': ['PG', 'KO', 'PEP', 'WMT', 'COST', 'MCD', 'NKE'],
            'Industrial': ['BA', 'CAT', 'GE', 'HON', 'LMT', 'MMM', 'UNP'],
            'Communication': ['VZ', 'T', 'CMCSA', 'DIS', 'NFLX', 'SBUX'],
            'Materials': ['LIN', 'APD', 'ECL', 'DD', 'NEM', 'FCX'],
            'Utilities': ['NEE', 'DUK', 'SO', 'EXC', 'AEP', 'SRE'],
            'RealEstate': ['AMT', 'PLD', 'CCI', 'EQIX', 'PSA', 'O']
        }
        return sector_map
    
    def get_stock_sector(self, stock_code):
        sector_map = self.get_sector_etf_map()
        for sector, stocks in sector_map.items():
            if stock_code.upper() in stocks:
                return sector
        return 'Technology'
    
    def get_sector_data(self, sector, start_date=None, end_date=None):
        sector_map = self.get_sector_etf_map()
        if sector not in sector_map:
            return None
        
        sector_stocks = sector_map[sector][:5]
        all_data = []
        
        for stock in sector_stocks:
            try:
                df = self.fetch_yfinance(stock, start_date, end_date)
                df = df[['date', 'close', 'pctChg']].copy()
                df = df.rename(columns={'close': f'{stock}_close', 'pctChg': f'{stock}_pctChg'})
                all_data.append(df)
            except:
                continue
        
        if not all_data:
            return None
        
        result = all_data[0]
        for df in all_data[1:]:
            result = pd.merge(result, df, on='date', how='inner')
        
        close_cols = [col for col in result.columns if '_close' in col]
        pct_cols = [col for col in result.columns if '_pctChg' in col]
        
        result[f'{sector}_avg_pctChg'] = result[pct_cols].mean(axis=1)
        result[f'{sector}_avg_close'] = result[close_cols].mean(axis=1)
        
        return result
    
    def get_stock_data(self, stock_code, start_date=None, end_date=None, source='auto'):
        try:
            if source == 'auto':
                if '.' in stock_code and (stock_code.startswith('sh.') or stock_code.startswith('sz.')):
                    source = 'baostock'
                else:
                    source = 'yfinance'
            
            if source == 'baostock':
                df = self.fetch_baostock(stock_code, start_date, end_date)
            elif source == 'tushare':
                df = self.fetch_tushare(stock_code, start_date, end_date)
            elif source == 'akshare':
                df = self.fetch_akshare(stock_code, start_date, end_date)
            elif source == 'yfinance':
                df = self.fetch_yfinance(stock_code, start_date, end_date)
            else:
                raise ValueError(f"Unsupported data source: {source}")
            
            filename = f"{self.data_dir}/{stock_code.replace('.', '_')}_{datetime.now().strftime('%Y%m%d')}.csv"
            df.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"数据已保存到: {filename}")
            
            return df
        except Exception as e:
            print(f"获取数据失败: {str(e)}")
            return None
    
    def load_local_data(self, filepath):
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            df['date'] = pd.to_datetime(df['date'])
            return df
        else:
            print(f"文件不存在: {filepath}")
            return None


if __name__ == '__main__':
    fetcher = StockDataFetcher()
    df = fetcher.get_stock_data('sh.600000')
    if df is not None:
        print(df.head())
        print(f"共获取 {len(df)} 条数据")
