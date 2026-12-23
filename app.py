"""House Price Estimator: a Streamlit app around a trained Linear Regression model."""
import base64
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
BLUE, INK, AMBER = "#1F4E8C", "#0E2A4D", "#FFB547"

st.set_page_config(page_title="House Price Estimator", page_icon="🏠", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&display=swap');
h1, h2, h3, .price {{font-family:'Bricolage Grotesque', sans-serif !important;}}
h1 {{font-size:clamp(2.2rem, 5vw, 3.6rem) !important; letter-spacing:-.02em;}}
.block-container {{max-width:1120px; padding-top:3.5rem;}}
.card {{background:{INK}; color:#fff; border-radius:6px; padding:1.5rem 1.7rem;
        border-bottom:8px solid {AMBER}; margin-top:.8rem;}}
.card p {{margin:0; color:#C9D8EE;}}
.card .price {{font-size:clamp(2.6rem, 6vw, 4rem); font-weight:800; color:#fff; line-height:1.15;}}
.plan img {{width:100%; border-radius:6px; display:block;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "house_prices.csv")


def floor_plan(area: int, beds: int) -> str:
    """Draw an illustrative blueprint that grows with the area and bedroom count."""
    scale = (area / 1800) ** 0.5
    w, h = 500 * scale, 320 * scale
    x, y = (600 - w) / 2, (420 - h) / 2
    room_w, room_h = w / beds, h * 0.48
    grid = "".join(f'<path d="M{i} 0V420" />' for i in range(0, 601, 30))
    grid += "".join(f'<path d="M0 {i}H600" />' for i in range(0, 421, 30))
    rooms = ""
    for i in range(beds):
        rx = x + i * room_w
        rooms += (
            f'<rect x="{rx}" y="{y}" width="{room_w}" height="{room_h}" fill="none" stroke="#fff" stroke-width="3"/>'
            f'<rect x="{rx + room_w * .25}" y="{y + 14}" width="{room_w * .5}" height="{room_h * .38}" rx="4" fill="none" stroke="#9FC0EE" stroke-width="1.5"/>'
            f'<text x="{rx + room_w / 2}" y="{y + room_h * .76}">Bed {i + 1}</text>'
        )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 420" font-family="sans-serif" font-size="14" fill="#fff" text-anchor="middle">
<rect width="600" height="420" fill="{BLUE}"/>
<g stroke="#fff" stroke-opacity=".1">{grid}</g>
<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#fff" stroke-width="7"/>
{rooms}
<text x="300" y="{y + h * .76}" font-size="18">Living &amp; kitchen</text>
<path d="M{300 - 28} {y + h}h56" stroke="{AMBER}" stroke-width="9"/>
<text x="300" y="{y + h + 30}" fill="{AMBER}" font-size="17">{area:,} sq ft</text>
</svg>"""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


try:
    model, data = load_model(), load_data()
except FileNotFoundError as err:
    st.error(f"Missing file: {Path(err.filename).name}. Put it in the same folder as app.py.")
    st.stop()

st.title("What is your house worth?")
st.write("Set the size and bedrooms to get an instant price estimate.")

left, right = st.columns([5, 6], gap="large")

with left:
    area = st.slider("Area (sq ft)", int(data.Area_sqft.min()), int(data.Area_sqft.max()), 1200, step=10)
    beds = st.segmented_control("Bedrooms", [1, 2, 3, 4], default=2, required=True, width="stretch")

    features = pd.DataFrame([[area, beds]], columns=["Area_sqft", "Bedrooms"])
    price = float(model.predict(features)[0])

    st.markdown(f"""
    <div class="card">
      <p>Estimated price</p>
      <div class="price">₹{price:,.2f} L</div>
      <p>About ₹{price * 100000 / area:,.0f} per sq ft</p>
    </div>""", unsafe_allow_html=True)

    similar = data[data.Bedrooms == beds].Area_sqft
    if not similar.min() <= area <= similar.max():
        st.warning(
            f"The training data has {beds}-bedroom homes only from {similar.min():,} to "
            f"{similar.max():,} sq ft, so treat this estimate with caution."
        )

with right:
    st.markdown(f'<div class="plan"><img src="{floor_plan(area, beds)}" alt="Floor plan: {beds} bedrooms, {area} sq ft"></div>',
                unsafe_allow_html=True)
    st.caption("Illustrative layout, not a real floor plan.")

st.divider()
chart_col, info_col = st.columns([7, 4], gap="large")

with chart_col:
    st.subheader("Where your home sits")
    line = data[["Area_sqft"]].drop_duplicates().assign(Bedrooms=beds)
    line["Price_Lakhs"] = model.predict(line[["Area_sqft", "Bedrooms"]])
    x_axis = alt.X("Area_sqft:Q", title="Area (sq ft)", scale=alt.Scale(zero=False))
    y_axis = alt.Y("Price_Lakhs:Q", title="Price (₹ lakh)", scale=alt.Scale(zero=False))
    homes = alt.Chart(data).mark_circle(size=60, opacity=.45).encode(
        x=x_axis, y=y_axis, color=alt.Color("Bedrooms:O", scale=alt.Scale(domain=[1, 2, 3, 4], range=["#9CC3E6", "#6FA3D4", "#3F7CB9", "#1F4E8C"])),
        tooltip=["Area_sqft", "Bedrooms", "Price_Lakhs"])
    trend = alt.Chart(line).mark_line(color=AMBER, strokeWidth=3).encode(x=x_axis, y=y_axis)
    you = alt.Chart(features.assign(Price_Lakhs=price)).mark_point(
        shape="diamond", size=320, filled=True, color="#E8590C").encode(x=x_axis, y=y_axis)
    st.altair_chart(homes + trend + you, width="stretch")
    st.caption(f"Dots are homes in the dataset, the line is the model for {beds} bedrooms, the diamond is yours.")

with info_col:
    st.subheader("How the price adds up")
    area_part, bed_part = model.coef_[0] * area, model.coef_[1] * beds
    st.table(pd.DataFrame(
        {"₹ lakh": [f"{model.intercept_:.2f}", f"{area_part:.2f}", f"{bed_part:.2f}", f"{price:.2f}"]},
        index=["Base value", f"{area:,} sq ft", f"{beds} bedrooms", "Total"]))
    st.subheader("Model accuracy")
    a, b = st.columns(2)
    a.metric("R² score", "97.53%")
    b.metric("RMSE", "₹2.81 L")
    st.caption("Linear Regression, tested on 30% of the homes. Estimates are for learning, not for valuation.")
