# streamlit: Python library that turns a regular Python script into an interactive web app
# run it with streamlit run app.py

# requests -> Python library that lets your code talk to the internet — specifically, send HTTP requests to other servers or APIs
# requests is the messenger between your Streamlit frontend and your FastAPI backend

import streamlit as st
import requests

# Sets the browser tab title and icon
st.set_page_config(page_title="Stellar Classifier", page_icon="🔭")

st.title("🔭 Stellar Object Classifier")
st.markdown("Classify astronomical objects as **Star**, **Galaxy**, or **Quasar**.")

st.subheader("Enter Photometric Features")

# Streamlit reruns the entire script every time you interact with something
# Every time you adjust a number input, the script reruns -> annoying
# Use a form -> groups all the inputs together and only triggers a rerun when you hit the submit button

with st.form("predict_form"):

    # st.number_input -> input box
    # value = -> default value that shows up when the page loads

    alpha = st.number_input("Alpha (Right Ascension)", value=180.0)
    delta = st.number_input("Delta (Declination)", value=0.0)
    u = st.number_input("u (ultraviolet)", value=19.5)
    g = st.number_input("g (green)", value=18.2)
    r = st.number_input("r (red)", value=17.8)
    i = st.number_input("i (near-infrared)", value=17.5)
    z = st.number_input("z (infrared)", value=17.3)
    redshift = st.number_input("Redshift", value=0.05)

    # st.selectionbox -> gives dropdown
    # st.button -> gives clickable button that returns True when clicked

    model_choice = st.selectbox("Select Model", ["rf", "xgb", "lgbm"])
    submitted = st.form_submit_button("🚀 Classify")

# When the user clicks Classify, we want to send the data to your FastAPI and show the result
# payload is just a regular Python dictionary. It's the data you're packaging up to send to your FastAPI
# st.write() -> prints the payload so you can visually confirm the data looks right before sending it to the API

# requests.get(url) — fetches data from a URL, like your browser does when you visit a webpage.
# requests.post(url, json=payload) — sends data TO a URL. This is what we need, because your /predict endpoint expects you to POST a payload to it.

if submitted:
    payload = {
        "model": model_choice,
        "features": [alpha, delta, u, g, r, i, z, redshift]
    }
    
    # send my payload to my FastAPI server's /predict endpoint and give me back whatever it returns
    response = requests.post("http://127.0.0.1:8000/predict", json=payload)

    # API returns json file like {"predicted_class": "STAR", "confidence": 0.97}), so .json() converts that response into dictionary
    result = response.json()
    
    # st.write(result), gona do something different than this

    pred = result["predicted_class"]
    confidence = result["confidence"]

    emoji_map = {"STAR": "⭐", "GALAXY": "🌌", "QSO": "💫"}
    emoji = emoji_map.get(pred, "🔭")

    st.success(f"{emoji} Predicted: **{pred}** — Confidence: **{confidence:.0%}**")



