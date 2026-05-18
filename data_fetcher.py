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
    
    def get_stock_data(self, stock_code, start_date=None, end_date=None, source='baostock'):
        try:
            if source == 'baostock':
                df = self.fetch_baostock(stock_code, start_date, end_date)
            elif source == 'tushare':
                df = self.fetch_tushare(stock_code, start_date, end_date)
            elif source == 'akshare':
                df = self.fetch_akshare(stock_code, start_date, end_date)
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
