import streamlit as st
import pandas as pd
import os
from predict import HybridForecaster
from tensorflow.keras.models import load_model
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import RobustScaler
import matplotlib.pyplot as plt
from config import Config, set_seed
from datetime import datetime
import math

set_seed()

st.title("📈 Dự báo thời gian với mô hình SARIMA + LSTM")

uploaded_file = st.file_uploader("📂 Tải lên file CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Đã tải dữ liệu thành công!")
    st.subheader("📊 Xem trước dữ liệu")
    st.dataframe(df.head())

    datetime_cols = df.select_dtypes(include=['object', 'datetime64[ns]']).columns
    float_cols = df.select_dtypes(include=['float64', 'int64']).columns

    if len(datetime_cols) == 0 or len(float_cols) == 0:
        st.error("❌ File cần ít nhất 1 cột thời gian (chuỗi/ngày) và 1 cột số thực.")
        st.stop()

    date_col = st.selectbox("🕒 Cột thời gian:", datetime_cols)
    value_col = st.selectbox("📈 Cột giá trị cần dự báo:", float_cols)

    use_stationary = st.checkbox("📐 Dùng sai phân (stationary)?", value=True)
    n_months = st.slider("🔮 Số tháng cần dự báo:", 1, 24, 3)

    # Xử lý dữ liệu
    df[date_col] = pd.to_datetime(df[date_col], infer_datetime_format=True, errors='coerce')
    df[value_col] = pd.to_numeric(df[value_col], errors='coerce')
    df = df[[date_col, value_col]].dropna()
    df = df.sort_values(by=date_col)
    df.set_index(date_col, inplace=True)

    st.write("✅ Số dòng sau khi xử lý:", df.shape[0])
    st.dataframe(df.tail())

    if df.empty:
        st.error("❌ Dữ liệu không hợp lệ sau khi xử lý. Hãy kiểm tra định dạng ngày và cột giá trị.")
        st.stop()

    user_start_date = st.date_input("📅 Mốc bắt đầu dự báo:", value=datetime.today())

    if st.button("🚀 Bắt đầu dự báo"):
        if pd.Timestamp(user_start_date) <= df.index.max():
            st.warning("⛔ Mốc dự báo phải nằm SAU dữ liệu lịch sử!")
            st.stop()

        # Tạo dữ liệu stationary
        if use_stationary:
            diff_order = 1
            stationary = df[value_col].diff().dropna()
            if stationary.empty:
                st.error("❌ Sau khi sai phân, không còn dữ liệu.")
                st.stop()
            data = pd.DataFrame({
                'original': df[value_col].loc[stationary.index],
                'stationary': stationary
            })
        else:
            diff_order = 0
            data = pd.DataFrame({
                'original': df[value_col],
                'stationary': df[value_col]
            })

        if data.empty:
            st.error("❌ Không có dữ liệu sau xử lý.")
            st.stop()

        st.write("📏 Dữ liệu sau xử lý:", data.shape)
        st.dataframe(data.tail())

        forecaster = HybridForecaster(
            sarima_order=Config.SARIMA_ORDER,
            sarima_seasonal_order=Config.SARIMA_SEASONAL_ORDER
        )
        forecaster.lstm_model = load_model(f'{Config.CHECKPOINT_DIR}/lstm_best.h5')
        forecaster.diff_order = diff_order

        forecaster.sarima_model = SARIMAX(
            data['stationary'],
            order=Config.SARIMA_ORDER,
            seasonal_order=Config.SARIMA_SEASONAL_ORDER,
            enforce_stationarity=False
        )
        forecaster.sarima_results = forecaster.sarima_model.fit(disp=False)

        sarima_forecast = forecaster.sarima_results.predict(
            start=data.index[0],
            end=data.index[-1]
        )

        residuals = data['stationary'] - sarima_forecast
        forecaster.scaler_residual = RobustScaler().fit(residuals.values.reshape(-1, 1))

        forecast_df = pd.DataFrame(columns=['forecast'])
        history = data.copy()
        start_date = pd.to_datetime(user_start_date)

        for i in range(n_months):
            forecaster.sarima_model = SARIMAX(
                history['stationary'],
                order=Config.SARIMA_ORDER,
                seasonal_order=Config.SARIMA_SEASONAL_ORDER,
                enforce_stationarity=False
            )
            forecaster.sarima_results = forecaster.sarima_model.fit(disp=False)

            stationary_pred = forecaster.forecast(history)
            last_obs = history['original'].iloc[-diff_order:].values if diff_order > 0 else []
            final_pred = forecaster.inverse_difference(last_obs, stationary_pred)

            forecast_df.loc[start_date] = final_pred
            new_row = pd.DataFrame({
                'original': [final_pred],
                'stationary': [stationary_pred]
            }, index=[start_date])
            history = pd.concat([history, new_row])
            start_date += pd.DateOffset(months=1)

        st.subheader("📊 Kết quả dự báo")
        st.line_chart(forecast_df)
        st.dataframe(forecast_df)

        csv = forecast_df.to_csv().encode('utf-8')
        st.download_button("📥 Tải CSV", csv, "future_forecast.csv", "text/csv")
