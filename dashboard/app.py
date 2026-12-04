import os

# Streamlit executes this file as a script; include the project package root.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reports import ReportArtifact

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# ============================================================
# CONFIGURATION
# ============================================================

API_URL = os.getenv("RESEARCHIQ_API_URL", "http://127.0.0.1:8000").rstrip("/")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = Path(os.getenv("RESEARCHIQ_REPORT_DIR", str(PROJECT_ROOT / "reports" / "generated")))

COUNTRIES = {
    "India": "IND",
    "United States": "USA",
    "Germany": "DEU",
    "Japan": "JPN",
    "Brazil": "BRA",
}

COLORS = {
    "IND": "#3B82F6",
    "USA": "#14B8A6",
    "DEU": "#8B5CF6",
    "JPN": "#F59E0B",
    "BRA": "#F43F5E",
}


st.set_page_config(
    page_title="ResearchIQ | Economic Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLING — VISIBILITY & CONTRAST FIXES
# ============================================================

st.markdown(
    """
<style>
[data-testid="stMainBlockContainer"] {max-width:1450px; padding-top:2rem; padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#101D32;}
[data-testid="stSidebar"] h2 {color:#FFFFFF; font-weight:800;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#B9C8DD;}
[data-testid="stSidebar"] [role="radiogroup"] label p {color:#EDF3FC;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:10px; border-radius:8px;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#213553;}
[data-testid="stSidebar"] hr {border-color:#40536D;}
[data-testid="stMetric"] {background:white; border:1px solid #E2E8F0;
    padding:18px; border-radius:14px;}
[data-testid="stMetricLabel"] p {color:#475569; font-weight:600;}
[data-testid="stMetricValue"] {color:#172944;}
[data-testid="stMain"] .hero {background:linear-gradient(115deg,#152641,#245C82);
    border-radius:18px; padding:28px 32px; margin:12px 0 24px;}
[data-testid="stMain"] .hero h2 {color:#FFFFFF; margin:0 0 8px;}
[data-testid="stMain"] .hero p {color:#E2ECF9; margin:0; line-height:1.7;}
[data-testid="stMain"] [data-testid="stExpander"] {background:white; border-radius:12px;}
.footer-note {color:#475569; font-size:.8rem; padding-top:25px;}
@media (max-width:640px) {
    [data-testid="stMain"] .hero {padding:20px;}
    [data-testid="stMetric"] {padding:12px;}
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# API FUNCTIONS — UNCHANGED
# ============================================================


def request_api(method, endpoint, **kwargs):
    try:
        response = requests.request(method, f"{API_URL}{endpoint}", timeout=30, **kwargs)

        response.raise_for_status()
        return response.json()

    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(
            "The data service is unavailable or returned an invalid response. "
            "Check System Health or try again shortly."
        ) from exc


@st.cache_data(ttl=300, show_spinner=False)
def get_country_data(code):
    response = request_api("GET", f"/inflation/{code}")

    try:
        records = response["records"]
        if not isinstance(records, list):
            raise ValueError("Expected records list")
        df = pd.DataFrame(records)
        if not df.empty and not {"year", "inflation"}.issubset(df.columns):
            raise ValueError("Missing data columns")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("The data service returned invalid inflation data.") from exc

    if df.empty:
        return df

    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    df["inflation"] = pd.to_numeric(df["inflation"], errors="coerce")

    return (
        df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["year", "inflation"])
        .sort_values("year")
        .reset_index(drop=True)
    )


def get_health():
    return request_api("GET", "/health")


def predict_inflation(payload):
    return request_api("POST", "/predict", json=payload)


# ============================================================
# CHART FUNCTIONS — TEXT VISIBILITY FIX
# ============================================================


def make_chart(df, title=None):
    fig = go.Figure()

    for country in df["country"].unique():
        data = df[df["country"] == country]
        code = COUNTRIES[country]

        fig.add_trace(
            go.Scatter(
                x=data["year"],
                y=data["inflation"],
                name=country,
                mode="lines+markers",
                line=dict(color=COLORS[code], width=3, shape="linear"),
                marker=dict(size=5),
                hovertemplate=("Year: %{x}<br>Inflation: %{y:.2f}%<extra>%{fullData.name}</extra>"),
            )
        )

    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans", size=13, color="#334155"),
        height=420,
        margin=dict(l=30, r=25, t=55, b=35),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(color="#172944", size=13),
            bgcolor="rgba(255,255,255,0.95)",
        ),
        xaxis=dict(
            title=dict(text="Year", font=dict(color="#334155", size=13)),
            tickfont=dict(color="#475569", size=12),
            showgrid=False,
            linecolor="#CBD5E1",
            showline=True,
        ),
        yaxis=dict(
            title=dict(text="Annual Inflation (%)", font=dict(color="#334155", size=13)),
            tickfont=dict(color="#475569", size=12),
            gridcolor="#E2E8F0",
            zeroline=False,
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF", font=dict(color="#172944", size=13), bordercolor="#CBD5E1"
        ),
    )

    return fig


# ============================================================
# SIDEBAR NAVIGATION — UNCHANGED
# ============================================================

with st.sidebar:
    st.markdown("## ◈ ResearchIQ")
    st.caption("ECONOMIC INTELLIGENCE")

    st.divider()

    page = st.radio(
        "Navigation",
        ["Overview", "Country Comparison", "AI Forecasting", "Research Reports", "System Health"],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("RESEARCHIQ LAB")
    st.caption("Data • Machine Learning • AI")
    st.caption("Version 0.3")


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "Overview":
    st.title("Understand the economy, simply.")

    st.markdown(
        """
    <div class="hero">
        <h2>Economic intelligence at your fingertips.</h2>
        <p>
            Explore global inflation trends, compare economies,
            and discover insights using data science
            and machine learning.
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    country = st.selectbox("Explore a country", list(COUNTRIES.keys()), key="overview_country")

    try:
        df = get_country_data(COUNTRIES[country])

        if df.empty:
            st.warning("No data available.")
            st.stop()

        latest = df.iloc[-1]
        previous = df.iloc[-2] if len(df) > 1 else None

        delta = (
            float(latest["inflation"]) - float(previous["inflation"])
            if previous is not None
            else None
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            f"Latest rate ({int(latest['year'])})",
            f"{latest['inflation']:.2f}%",
            delta=(f"{delta:+.2f} pp" if delta is not None else None),
            delta_color="inverse",
        )

        c2.metric("Historical Average", f"{df['inflation'].mean():.2f}%")

        c3.metric("Highest Recorded", f"{df['inflation'].max():.2f}%")

        c4.metric("Years Available", str(len(df)))

        st.write("")
        st.subheader("Inflation through the years")

        chart_df = df.copy()
        chart_df["country"] = country

        st.plotly_chart(make_chart(chart_df), use_container_width=True)

        with st.expander("View historical data"):
            st.dataframe(
                df.sort_values("year", ascending=False), use_container_width=True, hide_index=True
            )

    except RuntimeError as exc:
        st.error(str(exc))


# ============================================================
# PAGE 2 — COUNTRY COMPARISON
# ============================================================

elif page == "Country Comparison":
    st.title("Compare economies")

    st.caption("Explore how inflation differs across countries.")

    selected = st.multiselect(
        "Select countries", list(COUNTRIES.keys()), default=["India", "United States", "Germany"]
    )

    if not selected:
        st.info("Select at least one country.")
        st.stop()

    frames = []

    for country in selected:
        try:
            country_df = get_country_data(COUNTRIES[country])

            if not country_df.empty:
                country_df = country_df.copy()
                country_df["country"] = country
                frames.append(country_df)

        except RuntimeError as exc:
            st.warning(f"{country}: {exc}")

    if not frames:
        st.info("No comparison data available for the selected countries.")

    if frames:
        combined = pd.concat(frames, ignore_index=True)

        st.plotly_chart(make_chart(combined), use_container_width=True)

        st.subheader("Statistical comparison")

        summary = (
            combined.groupby("country")["inflation"]
            .agg(["mean", "median", "std", "min", "max"])
            .round(2)
        )

        summary.columns = ["Average", "Median", "Volatility", "Lowest", "Highest"]

        st.dataframe(summary, use_container_width=True)

        st.caption(
            "Statistics are based on available years. "
            "Different coverage periods can affect comparisons."
        )


# ============================================================
# PAGE 3 — AI FORECASTING
# ============================================================

elif page == "AI Forecasting":
    st.title("Inflation Forecast Studio")

    st.caption("Understand historical inflation and explore machine learning forecasts.")

    st.info(
        "This saved model has no recorded validation metrics. "
        "Compare its output with the last-observed-rate baseline below."
    )

    country = st.selectbox(
        "Which country would you like to forecast?", list(COUNTRIES.keys()), key="forecast_country"
    )

    try:
        df = get_country_data(COUNTRIES[country])

        if df.empty:
            st.warning("No inflation data available.")
            st.stop()

        df = df.sort_values("year").copy()
        recent = df.tail(3)

        years = recent["year"].astype(int).tolist()

        if len(recent) < 3 or years[1] != years[0] + 1 or years[2] != years[1] + 1:
            st.error("Three consecutive annual inflation observations are required.")
            st.stop()

        latest = recent.iloc[-1]
        previous = recent.iloc[-2]
        oldest = recent.iloc[-3]

        latest_year = int(latest["year"])
        forecast_year = latest_year + 1

        # Introduction
        st.markdown(
            f"""
        <div class="hero">
            <h2>{country} Inflation Outlook — {forecast_year}</h2>
            <p>
                ResearchIQ uses historical inflation patterns
                and Ridge Regression to estimate inflation
                for the next year.
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        # Historical trend
        st.subheader("1. Historical inflation trend")

        st.write(
            "Before forecasting, let's understand how inflation has changed over recent years."
        )

        chart_df = df.tail(12).copy()
        chart_df["country"] = country

        st.plotly_chart(make_chart(chart_df), use_container_width=True)

        # Model inputs
        st.subheader("2. Information used by the model")

        st.write(
            "The model analyzes the three latest annual "
            "inflation rates, their average, and the country."
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(f"Inflation in {int(oldest['year'])}", f"{oldest['inflation']:.2f}%")

        c2.metric(f"Inflation in {int(previous['year'])}", f"{previous['inflation']:.2f}%")

        c3.metric(f"Inflation in {latest_year}", f"{latest['inflation']:.2f}%")

        avg = recent["inflation"].mean()

        st.caption(f"Three-year average inflation: {avg:.2f}%")

        with st.expander("How does the AI model work?"):
            st.markdown("""
            **Model: Ridge Regression**

            ResearchIQ uses a supervised machine learning
            model trained on historical inflation data.

            Its inputs include:

            - Inflation one year ago
            - Inflation two years ago
            - Inflation three years ago
            - Three-year average inflation
            - Country identity

            Ridge Regression learns relationships between
            these inputs and historical target values.

            It does not directly account for future policy
            changes, commodity shocks, or geopolitical events.
            """)

        # Forecast
        st.subheader(f"3. Generate the {forecast_year} prediction")

        if st.button(
            f"Predict {forecast_year} inflation", type="primary", use_container_width=True
        ):
            payload = {
                "country_code": COUNTRIES[country],
                "lag_1": float(latest["inflation"]),
                "lag_2": float(previous["inflation"]),
                "lag_3": float(oldest["inflation"]),
            }

            with st.spinner("Running forecasting model..."):
                result = predict_inflation(payload)

            try:
                prediction = float(result["predicted_inflation"])
                if not np.isfinite(prediction):
                    raise ValueError("Non-finite forecast")
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError("The forecasting service returned an invalid result.") from exc

            baseline = float(latest["inflation"])
            difference = prediction - baseline

            st.success("Forecast generated successfully")

            a, b, c = st.columns(3)

            a.metric(f"Predicted Inflation ({forecast_year})", f"{prediction:.2f}%")

            b.metric("Simple Baseline", f"{baseline:.2f}%")

            c.metric("Difference", f"{difference:+.2f} pp")

            # Forecast visualization
            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=chart_df["year"],
                    y=chart_df["inflation"],
                    mode="lines+markers",
                    name="Historical inflation",
                    line=dict(color="#2563EB", width=3),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[latest_year, forecast_year],
                    y=[baseline, prediction],
                    mode="lines+markers",
                    name="ML prediction",
                    line=dict(color="#14B8A6", width=3, dash="dash"),
                    marker=dict(size=11),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[forecast_year],
                    y=[baseline],
                    mode="markers",
                    name="Persistence baseline",
                    marker=dict(color="#F59E0B", size=12, symbol="diamond"),
                )
            )

            fig.update_layout(
                title="Historical Inflation vs Forecast",
                template="plotly_white",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(family="DM Sans", color="#334155", size=13),
                height=450,
                hovermode="x unified",
                legend=dict(font=dict(color="#172944", size=13), bgcolor="#FFFFFF"),
                xaxis=dict(
                    title=dict(text="Year", font=dict(color="#334155")),
                    tickfont=dict(color="#475569"),
                    gridcolor="#E2E8F0",
                ),
                yaxis=dict(
                    title=dict(text="Inflation (%)", font=dict(color="#334155")),
                    tickfont=dict(color="#475569"),
                    gridcolor="#E2E8F0",
                ),
            )

            st.plotly_chart(fig, use_container_width=True)

            # Interpretation
            st.subheader("4. Understanding the prediction")

            if difference > 0:
                explanation = (
                    f"The model predicts inflation to be "
                    f"{abs(difference):.2f} percentage points "
                    f"higher than the latest observed rate."
                )

            elif difference < 0:
                explanation = (
                    f"The model predicts inflation to be "
                    f"{abs(difference):.2f} percentage points "
                    f"lower than the latest observed rate."
                )

            else:
                explanation = "The model predicts inflation to remain at the latest observed rate."

            st.write(explanation)

            st.info(
                "This is an experimental machine learning "
                "prediction. It is not an official forecast "
                "and does not include a validated prediction "
                "interval."
            )

    except RuntimeError as exc:
        st.error(str(exc))


# ============================================================
# PAGE 4 — RESEARCH REPORTS
# ============================================================

elif page == "Research Reports":
    st.title("Research Library")

    st.caption("Read imported research reports. Automatic report generation is not implemented.")

    reports = (
        sorted(REPORT_DIR.glob("research_*.json"), reverse=True) if REPORT_DIR.exists() else []
    )

    if not reports:
        st.info(
            "No research reports available. "
            "Report generation is not implemented. "
            "Add a compatible report JSON to reports/generated."
        )

    else:
        selected = st.selectbox("Select report", reports, format_func=lambda p: p.stem)

        try:
            artifact = ReportArtifact.model_validate_json(
                selected.read_text(encoding="utf-8")
            ).model_dump()

            report = artifact["report"]

            st.subheader(report["title"])
            st.write(report["executive_summary"])

            st.divider()
            st.subheader("Key findings")

            for i, finding in enumerate(report["findings"], start=1):
                with st.container(border=True):
                    st.markdown(f"**Finding {i}**")
                    st.write(finding["statement"])

                    st.caption("Evidence: " + ", ".join(finding["evidence_ids"]))

            st.subheader("Research limitations")

            for limitation in report["limitations"]:
                st.write("• " + limitation)

            with st.expander("Imported evaluation metadata (not independently verified)"):
                st.json(artifact.get("evaluation", {}))

            st.warning(
                "AI-generated research requires factual "
                "review. Citation IDs alone do not verify "
                "the correctness of every claim."
            )

            st.download_button(
                "Download research report",
                data=selected.read_text(encoding="utf-8"),
                file_name=selected.name,
                mime="application/json",
            )

        except (OSError, ValueError, KeyError, TypeError, ValidationError) as exc:
            st.error(f"Could not load report: {exc}")


# ============================================================
# PAGE 5 — SYSTEM HEALTH
# ============================================================

elif page == "System Health":
    st.title("System Health")

    st.caption("Monitor the ResearchIQ backend and ML model.")

    try:
        health = get_health()

        if health.get("status") == "healthy":
            st.success("Backend, database, and forecasting model are available")
        else:
            st.warning("Backend is reachable; one or more components are unavailable")

        c1, c2 = st.columns(2)

        c1.metric("API Status", health.get("status", "unknown"))

        c2.metric("ML Model", ("Loaded" if health.get("model_loaded") else "Unavailable"))

        with st.expander("Technical details"):
            st.json(health)

    except RuntimeError as exc:
        st.error(str(exc))


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
<div class="footer-note">
ResearchIQ · Economic Intelligence Platform ·
For research and educational use
</div>
""",
    unsafe_allow_html=True,
)
