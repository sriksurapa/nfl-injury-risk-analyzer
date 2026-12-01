
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE SETUP
# --------------------------------------------------

st.set_page_config(
    page_title="NFL Injury Risk Analyzer",
    page_icon="🏈",
    layout="wide"
)

# --------------------------------------------------
# LOAD DATA + MODEL
# --------------------------------------------------

df = pd.read_csv("nfl_2026_predictions.csv")
model = joblib.load("nfl_injury_model.pkl")

FEATURES = [
    "position",
    "prior_seasons",
    "prior_injury_records",
    "prior_out_count",
    "prior_dnp_count",
    "prior_limited_count",
    "last_season_injury_records",
    "last_season_out_count",
    "last_season_dnp_count",
    "last_season_limited_count",
    "last_season_injury_outcome"
]

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🏈 NFL Injury Risk Analyzer")

st.write(
    "Estimate relative future injury-related OUT risk "
    "using historical NFL injury and availability data."
)

st.warning(
    "The Injury Risk Weight (IRW) is a model-generated relative "
    "risk score. It is not a medical diagnosis or a medically "
    "validated probability of injury."
)

# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "🔎 Player Search",
    "🧪 Custom Player",
    "🏆 Risk Rankings"
])

# ==================================================
# TAB 1 — EXISTING PLAYER
# ==================================================

with tab1:

    st.header("Search NFL Player")

    player_names = sorted(df["full_name"].dropna().unique())

    selected_player = st.selectbox(
        "Select a player:",
        player_names
    )

    player = df[
        df["full_name"] == selected_player
    ].iloc[0]

    irw = float(player["IRW_Percent"])

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Player",
            selected_player
        )

    with col2:
        st.metric(
            "Position",
            player["position"]
        )

    with col3:
        st.metric(
            "2026 Injury Risk Weight",
            f"{irw:.1f}%"
        )

    # Risk category

    if irw >= 70:
        risk_level = "🔴 High Relative Risk"
    elif irw >= 50:
        risk_level = "🟠 Elevated Relative Risk"
    elif irw >= 30:
        risk_level = "🟡 Moderate Relative Risk"
    else:
        risk_level = "🟢 Lower Relative Risk"

    st.subheader(risk_level)

    st.progress(min(irw / 100, 1.0))

    st.subheader("Historical Injury Profile")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Prior Seasons",
        int(player["prior_seasons"])
    )

    c2.metric(
        "Prior OUT Records",
        int(player["prior_out_count"])
    )

    c3.metric(
        "Prior DNP Records",
        int(player["prior_dnp_count"])
    )

    c4.metric(
        "Prior Limited Practices",
        int(player["prior_limited_count"])
    )

    c5, c6, c7, c8 = st.columns(4)

    c5.metric(
        "Last Season Injury Records",
        int(player["last_season_injury_records"])
    )

    c6.metric(
        "Last Season OUT Records",
        int(player["last_season_out_count"])
    )

    c7.metric(
        "Last Season DNP Records",
        int(player["last_season_dnp_count"])
    )

    previous_outcome = (
        "Yes"
        if player["last_season_injury_outcome"] == 1
        else "No"
    )

    c8.metric(
        "OUT Outcome Last Season",
        previous_outcome
    )


# ==================================================
# TAB 2 — CUSTOM PLAYER
# ==================================================

with tab2:

    st.header("Create a Hypothetical Player")

    st.write(
        "Enter a player's position and historical injury profile. "
        "The same trained model will calculate an Injury Risk Weight."
    )

    positions = sorted(
        df["position"].dropna().unique()
    )

    position = st.selectbox(
        "Position",
        positions,
        key="custom_position"
    )

    col1, col2 = st.columns(2)

    with col1:

        prior_seasons = st.number_input(
            "Prior NFL Seasons",
            min_value=1,
            max_value=25,
            value=3
        )

        prior_injury_records = st.number_input(
            "Prior Injury/Practice Records",
            min_value=0,
            value=10
        )

        prior_out_count = st.number_input(
            "Prior OUT Records",
            min_value=0,
            value=2
        )

        prior_dnp_count = st.number_input(
            "Prior Did-Not-Practice Records",
            min_value=0,
            value=5
        )

        prior_limited_count = st.number_input(
            "Prior Limited-Practice Records",
            min_value=0,
            value=5
        )

    with col2:

        last_season_injury_records = st.number_input(
            "Last Season Injury Records",
            min_value=0,
            value=5
        )

        last_season_out_count = st.number_input(
            "Last Season OUT Records",
            min_value=0,
            value=1
        )

        last_season_dnp_count = st.number_input(
            "Last Season DNP Records",
            min_value=0,
            value=2
        )

        last_season_limited_count = st.number_input(
            "Last Season Limited-Practice Records",
            min_value=0,
            value=2
        )

        last_season_injury_outcome = st.selectbox(
            "OUT Outcome Last Season?",
            ["No", "Yes"]
        )

    if st.button(
        "Calculate Injury Risk",
        type="primary"
    ):

        custom_player = pd.DataFrame([{
            "position": position,
            "prior_seasons": prior_seasons,
            "prior_injury_records": prior_injury_records,
            "prior_out_count": prior_out_count,
            "prior_dnp_count": prior_dnp_count,
            "prior_limited_count": prior_limited_count,
            "last_season_injury_records": last_season_injury_records,
            "last_season_out_count": last_season_out_count,
            "last_season_dnp_count": last_season_dnp_count,
            "last_season_limited_count": last_season_limited_count,
            "last_season_injury_outcome":
                1 if last_season_injury_outcome == "Yes" else 0
        }])

        custom_irw = (
            model.predict_proba(
                custom_player[FEATURES]
            )[0, 1] * 100
        )

        st.divider()

        st.subheader("Estimated Injury Risk Weight")

        st.metric(
            "IRW",
            f"{custom_irw:.1f}%"
        )

        st.progress(
            min(custom_irw / 100, 1.0)
        )

        st.caption(
            "This score represents relative model-estimated risk "
            "based on the entered historical information."
        )


# ==================================================
# TAB 3 — RANKINGS
# ==================================================

with tab3:

    st.header("2026 Player Risk Rankings")

    position_filter = st.selectbox(
        "Filter by Position",
        ["All"] + sorted(
            df["position"].dropna().unique()
        )
    )

    rankings = df.copy()

    if position_filter != "All":
        rankings = rankings[
            rankings["position"] == position_filter
        ]

    rankings = rankings.sort_values(
        "IRW_Percent",
        ascending=False
    )

    st.dataframe(
        rankings[
            [
                "full_name",
                "position",
                "IRW_Percent",
                "prior_out_count",
                "prior_dnp_count"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )
