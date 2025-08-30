# Crypto AI Trader

Demo project: realtime data from Binance klines -> compute indicators -> ML model -> produce BUY/HOLD/SELL signals.

Important:
- For demo / research only. **Never** use on live accounts without heavy testing.
- This repo uses Binance public market endpoints (GET /api/v3/klines). See Binance docs for limits & websockets. (https://developers.binance.com/docs/). 


Run:
1. Install deps: pip3 install -r requirements.txt
2. fetch train data: python3 fetch_binance_ohlcv.py
3. Train: python3 -m src.crypto_ai.train   --data data/btc_usdt_5m_last1year.csv   --model-out models/crypto_rf_balanced.joblib   --horizon 5   --thresh 0.002
4. Realtime predict (loop): python3 -m src.crypto_ai.predict --symbol BTCUSDT
5. Serve API: uvicorn crypto_ai.api:app --reload
6. backtest: python3 run_all.py

![Training](images/training.png)
![Prediction](images/predict.png)
