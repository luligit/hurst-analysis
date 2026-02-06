# -*- coding: utf-8 -*-
"""
股票Hurst指数分析Web应用 - Flask版本
支持日线和周线数据
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import akshare as ak
import pandas as pd
import numpy as np
from statsmodels import regression
import warnings
import os

warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)  # 启用 CORS 支持

def get_stock_data(symbol, period='daily'):
    """
    获取股票数据

    Args:
        symbol (str): 股票代码(支持600313或sh600313格式)
        period (str): 'daily'日线或'weekly'周线

    Returns:
        pandas.DataFrame: 股票数据
    """
    try:
        # 标准化股票代码格式 - akshare 需要纯数字格式
        symbol = str(symbol).strip()

        # 如果有前缀，去掉前缀
        if symbol.startswith('sh') or symbol.startswith('SZ'):
            symbol = symbol[2:]
        elif symbol.startswith('sz') or symbol.startswith('SH'):
            symbol = symbol[2:]

        # 确保 symbol 是6位数字
        symbol = symbol.zfill(6)

        if period == 'weekly':
            # 获取周线数据
            data = ak.stock_zh_a_hist(symbol=symbol, period="weekly", adjust="qfq")
        else:
            # 获取日线数据
            data = ak.stock_zh_a_hist(symbol=symbol, period="daily", adjust="qfq")

        if data is None or data.empty:
            return None

        # akshare 返回中文列名，直接使用中文列名
        REQUIRED_COLUMNS = ['日期', '收盘']

        # 检查必需列是否存在
        for col in REQUIRED_COLUMNS:
            if col not in data.columns:
                print(f"缺少必需列: {col}, 可用列: {data.columns.tolist()}")
                return None

        # 返回原始中文列名的数据
        return data

    except Exception as e:
        print(f"获取股票数据时发生错误: {e}")
        import traceback
        traceback.print_exc()
        return None

def safe_log_transform(data_array):
    """安全的对数变换"""
    try:
        if isinstance(data_array, pd.Series):
            numeric_data = pd.to_numeric(data_array, errors='coerce')
        else:
            numeric_data = np.array(data_array, dtype=float)

        if len(numeric_data) == 0:
            raise ValueError("数据为空或全部无效")

        valid_mask = np.isfinite(numeric_data) & (numeric_data > 0)
        if not np.any(valid_mask):
            raise ValueError("没有有效的正数数据用于对数变换")

        log_data = np.full_like(numeric_data, np.nan)
        log_data[valid_mask] = np.log(numeric_data[valid_mask])

        return log_data

    except Exception as e:
        print(f"对数变换时发生错误: {e}")
        return None

def calculate_hurst(indexPrice):
    """
    计算Hurst指数序列

    Args:
        indexPrice: 股票数据(包含中文列名)

    Returns:
        dict: 包含Hurst指数和序列的字典
    """
    # 使用中文列名 '收盘'
    close_prices = pd.to_numeric(indexPrice['收盘'], errors='coerce')
    valid_prices = close_prices.dropna()

    if len(valid_prices) <= 1:
        return None, "数据点太少，无法计算收益率"

    price = np.array(valid_prices)

    # 计算收益率
    back_price = np.append(price[0], price.copy())
    back_price = back_price[:-1]

    log_price = safe_log_transform(price)
    log_back_price = safe_log_transform(back_price)

    if log_price is None or log_back_price is None:
        return None, "无法计算收益率"

    return_price = log_price - log_back_price

    # 计算收益率AR(1)的残差序列
    r2 = back_price[1:]
    r1 = back_price[:-1]

    try:
        R = regression.linear_model.OLS(r2, r1).fit()
        X = R.resid
    except:
        return None, "无法计算AR(1)残差序列"

    # 确保有足够的数据进行后续计算
    if len(price) <= 20:
        return None, "数据量不足，无法进行Hurst指数计算"

    # 初始化数组
    array_size = len(price) // 10
    if array_size < 10:
        return None, f"数据量不足，只有 {len(price)} 个数据点"

    RS = np.zeros(array_size)
    RS1 = np.zeros(array_size)
    RS2 = np.zeros(array_size)
    logRS = np.zeros(array_size)
    logn = np.zeros(array_size)

    X = np.array(X, dtype=float)
    T = X.shape[0]

    # 主要计算循环 - 计算整体Hurst指数
    valid_indices = []

    for n in range(10, min(array_size, 50)):
        try:
            if T < n:
                continue

            a = T // n
            if a < 2:
                continue

            # 数据分段
            x1 = X[0:n*a].reshape(n, a)
            x2 = X[(T - a * n): T].reshape(n, a)

            # 计算均值和标准差
            m1 = np.mean(x1, axis=0)
            m2 = np.mean(x2, axis=0)
            sig1 = np.std(x1, axis=0)
            sig2 = np.std(x2, axis=0)

            # 避免除零错误
            sig1 = np.where(sig1 == 0, 1e-10, sig1)
            sig2 = np.where(sig2 == 0, 1e-10, sig2)

            # 计算累积离差
            p = np.ones((n, 1))
            y1 = x1 - p * m1
            y2 = x2 - p * m2
            sum1 = np.cumsum(y1, axis=0)
            sum2 = np.cumsum(y2, axis=0)

            # 计算极值差
            r1 = np.max(sum1, axis=0) - np.min(sum1, axis=0)
            r2_diff = np.max(sum2, axis=0) - np.min(sum2, axis=0)

            # 计算RS值
            rs1_val = np.mean(r1 / sig1)
            rs2_val = np.mean(r2_diff / sig2)

            if rs1_val > 0 and rs2_val > 0:
                RS1[n] = rs1_val
                RS2[n] = rs2_val
                RS[n] = 0.5 * RS1[n] + 0.5 * RS2[n]

                if RS[n] > 0:
                    logRS[n] = np.log(RS[n])
                    logn[n] = np.log(n)
                    valid_indices.append(n)

        except Exception as e:
            print(f"计算过程出错 n={n}: {str(e)}")
            continue

    # 计算整体Hurst指数
    hurst_exponent = None
    if len(valid_indices) > 5:
        valid_logRS = logRS[valid_indices]
        valid_logn = logn[valid_indices]

        try:
            R = regression.linear_model.OLS(valid_logRS, valid_logn).fit()
            hurst_exponent = R.params[0]
        except:
            pass

    # 计算滑动窗口Hurst指数序列
    T_val = min(100, len(X) - 10)
    hurst_series = []

    for i in range(T_val, len(X)):
        window_X = X[i-T_val:i+1]

        RS = np.zeros(T_val + 1)
        RS1 = np.zeros(T_val + 1)
        RS2 = np.zeros(T_val + 1)
        logRS = np.zeros(T_val + 1)
        logn = np.zeros(T_val + 1)

        window_valid_indices = []

        for n in range(10, min(T_val, len(window_X)-1)):
            if n >= len(window_X) or n <= 0:
                continue

            a = len(window_X) // n
            if a < 2:
                continue

            try:
                x1 = window_X[0:n*a].reshape(n, a)
                x2 = window_X[(len(window_X) - a * n): len(window_X)].reshape(n, a)
                m1 = np.mean(x1, axis=0)
                m2 = np.mean(x2, axis=0)
                p = np.ones((n, 1))
                y1 = x1 - p * m1
                y2 = x2 - p * m2
                sig1 = np.std(x1, axis=0)
                sig2 = np.std(x2, axis=0)

                sig1 = np.where(sig1 == 0, 1e-10, sig1)
                sig2 = np.where(sig2 == 0, 1e-10, sig2)

                sum1 = np.cumsum(y1, axis=0)
                sum2 = np.cumsum(y2, axis=0)
                r1 = np.max(sum1, axis=0) - np.min(sum1, axis=0)
                r2 = np.max(sum2, axis=0) - np.min(sum2, axis=0)

                RS1_val = np.mean(r1 / sig1)
                RS2_val = np.mean(r2 / sig2)

                if RS1_val > 0 and RS2_val > 0:
                    RS1[n] = RS1_val
                    RS2[n] = RS2_val
                    RS[n] = 0.5 * RS1[n] + 0.5 * RS2[n]
                    if RS[n] > 0:
                        logRS[n] = np.log(RS[n])
                        logn[n] = np.log(n)
                        window_valid_indices.append(n)
            except:
                continue

        valid_mask = (logRS[10:T_val] > -np.inf) & (logn[10:T_val] > -np.inf)
        if np.sum(valid_mask) > 2:
            try:
                R = regression.linear_model.OLS(logRS[10:T_val][valid_mask], logn[10:T_val][valid_mask]).fit()
                hurst_series.append(R.params[0])
            except:
                hurst_series.append(0)
        else:
            hurst_series.append(0)

    # 准备返回数据 - 使用中文列名 '日期'
    hurst_start_index = T_val
    corresponding_dates = indexPrice['日期'].tolist()[hurst_start_index:hurst_start_index + len(hurst_series)]

    # 将日期转换为字符串格式 YYYY-MM-DD
    def date_to_string(d):
        if hasattr(d, 'strftime'):
            return d.strftime('%Y-%m-%d')
        return str(d)

    corresponding_dates = [date_to_string(d) for d in corresponding_dates]
    all_dates = [date_to_string(d) for d in indexPrice['日期'].tolist()]

    result = {
        'hurst_exponent': float(hurst_exponent) if hurst_exponent is not None else None,
        'hurst_series': hurst_series,
        'dates': corresponding_dates,
        'stock_prices': all_dates,
        'close_prices': indexPrice['收盘'].tolist()
    }

    return result, None

@app.route('/')
def index():
    return render_template('hurst.html')

@app.route('/calculate', methods=['POST'])
def calculate():
    try:
        data = request.json
        symbol = data.get('symbol', '')
        period = data.get('period', 'daily')

        if not symbol:
            return jsonify({'error': '请输入股票代码'}), 400

        # 获取股票数据
        indexPrice = get_stock_data(symbol, period)

        if indexPrice is None:
            return jsonify({'error': f'无法获取股票 {symbol} 的数据，请检查股票代码是否正确'}), 400

        # 计算Hurst指数
        result, error = calculate_hurst(indexPrice)

        if error:
            return jsonify({'error': error}), 400

        return jsonify({
            'success': True,
            'symbol': symbol,
            'period': period,
            'hurst_exponent': result['hurst_exponent'],
            'hurst_series': result['hurst_series'],
            'dates': result['dates'],
            'stock_prices': result['stock_prices'],
            'close_prices': result['close_prices']
        })

    except Exception as e:
        return jsonify({'error': f'计算过程中发生错误: {str(e)}'}), 500

if __name__ == '__main__':
    debug_mode = os.environ.get('FLASK_DEBUG', 'False') == 'True'
    port = int(os.environ.get('PORT', 5001))
    app.run(debug=debug_mode, host='0.0.0.0', port=port)
