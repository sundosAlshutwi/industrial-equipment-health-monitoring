import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, 'rf_model.pkl'), 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv(os.path.join(BASE_DIR, 'ai4i2020.csv'))
df.columns = df.columns.str.strip()

air_col = [c for c in df.columns if 'Air' in c][0]
process_col = [c for c in df.columns if 'Process' in c][0]
speed_col = [c for c in df.columns if 'speed' in c or 'Speed' in c][0]
torque_col = [c for c in df.columns if 'Torque' in c][0]
wear_col = [c for c in df.columns if 'wear' in c or 'Wear' in c][0]
failure_col = [c for c in df.columns if 'failure' in c or 'Failure' in c][0]

st.set_page_config(page_title="Equipment Health Monitor", layout="wide")
st.title("Industrial Equipment Health Monitoring")
st.markdown("---")

st.sidebar.header("Predict Failure Risk")
air_temp = st.sidebar.slider("Air Temperature [K]", 295.0, 305.0, 300.0)
process_temp = st.sidebar.slider("Process Temperature [K]", 305.0, 314.0, 310.0)
rot_speed = st.sidebar.slider("Rotational Speed [rpm]", 1168, 2886, 1500)
torque = st.sidebar.slider("Torque [Nm]", 3.8, 76.6, 40.0)
tool_wear = st.sidebar.slider("Tool Wear [min]", 0, 253, 100)
machine_type = st.sidebar.selectbox("Machine Type", [0, 1, 2],
                                     format_func=lambda x: ["H", "L", "M"][x])  # LabelEncoder order: H=0, L=1, M=2

input_data = np.array([[machine_type, air_temp, process_temp,
                         rot_speed, torque, tool_wear]])
prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1]

st.sidebar.markdown("---")
st.sidebar.subheader("Prediction Result")
if prediction == 1:
    st.sidebar.error(f"HIGH RISK - {probability*100:.1f}% failure probability")
else:
    st.sidebar.success(f"NORMAL - {probability*100:.1f}% failure probability")

fig_gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=round(probability * 100, 1),
    title={'text': "Failure Risk %"},
    gauge={
        'axis': {'range': [0, 100]},
        'bar': {'color': "darkred"},
        'steps': [
            {'range': [0, 30], 'color': "green"},
            {'range': [30, 70], 'color': "orange"},
            {'range': [70, 100], 'color': "red"}
        ]
    }
))
st.sidebar.plotly_chart(fig_gauge, use_container_width=True)

st.subheader("Sensor Trends")
col1, col2 = st.columns(2)
with col1:
    fig1 = px.line(df, x='UDI', y=air_col, title='Air Temperature over Time',
                   color_discrete_sequence=['tomato'])
    st.plotly_chart(fig1, use_container_width=True)
with col2:
    fig2 = px.line(df, x='UDI', y=torque_col, title='Torque over Time',
                   color_discrete_sequence=['darkorange'])
    st.plotly_chart(fig2, use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    fig3 = px.line(df, x='UDI', y=speed_col, title='Rotational Speed over Time',
                   color_discrete_sequence=['steelblue'])
    st.plotly_chart(fig3, use_container_width=True)
with col4:
    fig4 = px.line(df, x='UDI', y=wear_col, title='Tool Wear over Time',
                   color_discrete_sequence=['seagreen'])
    st.plotly_chart(fig4, use_container_width=True)

st.markdown("---")
st.subheader("Model Performance")
col5, col6, col7 = st.columns(3)
col5.metric("Accuracy", "98%")
col6.metric("ROC-AUC", "0.9644")
col7.metric("F1-Score", "0.75")

st.subheader("Feature Importance")
feat_imp = pd.DataFrame({
    'Feature': ['Type', 'Air Temp', 'Process Temp', 'Rot Speed', 'Torque', 'Tool Wear'],  # same order as training features
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False).reset_index(drop=True)

fig5 = px.bar(feat_imp, x='Feature', y='Importance',
              title='Feature Importance',
              color_discrete_sequence=['steelblue'])
fig5.update_traces(texttemplate='%{y:.3f}', textposition='outside')
st.plotly_chart(fig5, use_container_width=True)

st.subheader("Failure Distribution")
counts = df[failure_col].value_counts()
failure_counts = pd.DataFrame({
    'Status': ['Normal', 'Failure'],
    'Count': [int(counts[0]), int(counts[1])]
})
fig6 = px.pie(failure_counts, values='Count', names='Status',
              title='Machine Failure Distribution',
              color_discrete_sequence=['steelblue', 'crimson'])
st.plotly_chart(fig6, use_container_width=True)
