# ============================================================
# Breuninger Retargeting Dashboard (Streamlit)
# Run with:  streamlit run app.py
# ============================================================

# ---------- 1. Imports ----------
import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix

st.set_page_config(page_title="Breuninger Retargeting", layout="wide")

# ---------- Look and feel (same colours in all charts) ----------
NAVY = "#1F3A5F"
GOLD = "#C9A66B"
GREY = "#8A9BA8"
px.defaults.template = "simple_white"
px.defaults.color_discrete_sequence = [NAVY, GOLD, GREY, "#5B7B9A", "#E3CFA4"]
px.defaults.height = 420
st.markdown("""
<style>
h1 {font-weight: 300; letter-spacing: 1px;}
h2, h3 {font-weight: 400;}
[data-testid="stMetric"] {background-color: #F4F1EC; padding: 14px; border-radius: 6px;}
[data-testid="stMetricValue"] {color: #1F3A5F;}
</style>
""", unsafe_allow_html=True)

# ---------- 2. Load data ----------
FILE = "breuninger_retargeting.csv"


@st.cache_data
def load_data(path_or_file):
    data = pd.read_csv(path_or_file)
    # Yes/No columns -> 1/0 (we keep a copy of the text columns for filters)
    for col in ["retargeted", "clicked", "organic_revisit", "converted"]:
        data[col] = (data[col] == "Yes").astype(int)
    return data


if os.path.exists(FILE):
    df = load_data(FILE)
else:
    uploaded = st.sidebar.file_uploader("Upload breuninger_retargeting.csv", type="csv")
    if uploaded is None:
        st.info("Please upload the CSV file in the sidebar.")
        st.stop()
    df = load_data(uploaded)

# ---------- 3. Sidebar: filters and economics ----------
st.sidebar.header("Filters")
data = df.copy()
for col in ["device", "category", "customer_type", "traffic_source"]:
    options = sorted(data[col].unique())
    chosen = st.sidebar.multiselect(col, options, default=options)
    data = data[data[col].isin(chosen)]

# If the filters remove everyone, stop with a clear message
if len(data) == 0:
    st.warning("No shoppers match the filters. Please select at least one option in each filter.")
    st.stop()

st.sidebar.header("Campaign economics")
cost = st.sidebar.number_input("Cost per retargeted shopper (EUR)", value=1.50, step=0.10)
margin = st.sidebar.number_input("Margin per order (EUR)", value=45.0, step=1.0)

st.title("Breuninger: Should we retarget this shopper?")
st.caption("Simulated teaching data. Use the filters on the left to explore.")

# ---------- 4. Features used by the models ----------
NOT_FEATURES = ["customer_id", "retargeted", "clicked", "organic_revisit", "converted"]
all_features = [c for c in df.columns if c not in NOT_FEATURES]


def make_X(frame, features):
    # turn text columns into 0/1 columns
    return pd.get_dummies(frame[features], drop_first=True).astype(float)


tab1, tab2, tab3, tab4 = st.tabs(
    ["1. Data explorer", "2. Prediction models", "3. Cannibalisation", "4. Profit simulator"]
)

# ============================================================
# TAB 1: Data explorer
# ============================================================
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Shoppers", f"{len(data):,}")
    c2.metric("Share retargeted", f"{data['retargeted'].mean():.1%}")
    c3.metric("Click rate (retargeted)", f"{data[data['retargeted'] == 1]['clicked'].mean():.1%}")
    c4.metric("Conversion rate", f"{data['converted'].mean():.1%}")

    st.subheader("Conversion rate by group")
    group_var = st.selectbox("Choose a variable", [c for c in all_features if df[c].nunique() <= 10], index=0)
    out = st.selectbox("Outcome", ["converted", "clicked", "organic_revisit"])
    table = data.groupby([group_var, "retargeted"])[out].mean().reset_index()
    table["retargeted"] = table["retargeted"].map({1: "Retargeted", 0: "Control"})
    fig = px.bar(table, x=group_var, y=out, color="retargeted", barmode="group",
                 color_discrete_map={"Retargeted": NAVY, "Control": GOLD},
                 labels={out: f"Rate of {out}"})
    st.plotly_chart(fig, width='stretch')

    st.subheader("Distribution of a numeric variable")
    num_vars = [c for c in all_features if pd.api.types.is_numeric_dtype(df[c])]
    num = st.selectbox("Numeric variable", num_vars)
    st.plotly_chart(px.histogram(data, x=num, color=data["converted"].map({1: "Bought", 0: "No purchase"}),
                                   color_discrete_map={"Bought": GOLD, "No purchase": NAVY}, barmode="overlay", opacity=0.8),
                    width='stretch')

# ============================================================
# TAB 2: Prediction models
# ============================================================
with tab2:
    st.subheader("Predict who clicks and who buys")
    target = st.radio("What to predict?", ["Click (retargeted shoppers only)", "Conversion (all shoppers)"],
                      horizontal=True)
    model_name = st.radio("Model", ["Logistic regression", "Random forest"], horizontal=True)
    features = st.multiselect("Features", all_features, default=all_features)

    if target.startswith("Click"):
        # Only retargeted shoppers can click: the control group is always "No"
        model_data = df[df["retargeted"] == 1]
        y = model_data["clicked"]
    else:
        model_data = df
        y = model_data["converted"]
    if len(features) == 0:
        st.warning("Choose at least one feature.")
        st.stop()
    X = make_X(model_data, features)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    @st.cache_resource
    def fit_model(name, Xtr, ytr):
        if name == "Logistic regression":
            m = LogisticRegression(max_iter=2000)
            mean, std = Xtr.mean(), Xtr.std().replace(0, 1)
            m.fit((Xtr - mean) / std, ytr)
            return m, mean, std
        m = RandomForestClassifier(n_estimators=150, min_samples_leaf=20, random_state=42, n_jobs=-1)
        m.fit(Xtr, ytr)
        return m, None, None

    model, mean, std = fit_model(model_name, X_train, y_train)
    Xt = (X_test - mean) / std if mean is not None else X_test
    proba = model.predict_proba(Xt)[:, 1]

    thr = st.slider("Decision threshold", 0.01, 0.99, 0.50, 0.01)
    pred = (proba >= thr).astype(int)
    naive = 1 - y_test.mean()  # always predict "No"

    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{accuracy_score(y_test, pred):.1%}")
    m2.metric("Naive accuracy (always No)", f"{naive:.1%}")
    m3.metric("AUC", f"{roc_auc_score(y_test, proba):.3f}")
    st.caption("If accuracy is not above the naive model, accuracy is not a useful metric here. Look at AUC.")

    cm = confusion_matrix(y_test, pred)
    cm_df = pd.DataFrame(cm, index=["Actual No", "Actual Yes"], columns=["Predicted No", "Predicted Yes"])
    st.write("Confusion matrix (test set)")
    st.dataframe(cm_df)

    if model_name == "Logistic regression":
        coefs = pd.Series(model.coef_[0], index=X.columns).sort_values()
        st.write("Coefficients (standardised variables)")
        st.plotly_chart(px.bar(coefs.tail(15).to_frame("coef").reset_index(), x="coef", y="index",
                               orientation="h"), width='stretch')
    else:
        imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
        st.write("Feature importance")
        st.plotly_chart(px.bar(imp.tail(15).to_frame("importance").reset_index(), x="importance", y="index",
                               orientation="h"), width='stretch')

# ============================================================
# TAB 3: Cannibalisation
# ============================================================
with tab3:
    st.subheader("Do the ads create orders, or would shoppers buy anyway?")
    st.write("The control group was chosen at random, so the difference between the two groups is the effect of the ads.")

    treated = data[data["retargeted"] == 1]
    control = data[data["retargeted"] == 0]
    rate_t, rate_c = treated["converted"].mean(), control["converted"].mean()
    incr_orders = (rate_t - rate_c) * len(treated)
    share_caused = (rate_t - rate_c) / rate_t if rate_t > 0 else 0

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Conversion: retargeted", f"{rate_t:.2%}")
    a2.metric("Conversion: control", f"{rate_c:.2%}")
    a3.metric("Extra orders caused by ads", f"{incr_orders:,.0f}")
    a4.metric("Share of orders caused by ads", f"{share_caused:.1%}")

    r1, r2 = st.columns(2)
    r1.metric("Organic revisit: retargeted", f"{treated['organic_revisit'].mean():.1%}")
    r2.metric("Organic revisit: control", f"{control['organic_revisit'].mean():.1%}")

    st.subheader("Uplift by segment")
    seg = st.selectbox("Segment variable", [c for c in all_features if df[c].nunique() <= 10], key="seg")
    rows = []
    for value, part in data.groupby(seg):
        t, c = part[part["retargeted"] == 1], part[part["retargeted"] == 0]
        if len(t) > 30 and len(c) > 30:
            rows.append({seg: value, "uplift": t["converted"].mean() - c["converted"].mean(), "shoppers": len(part)})
    seg_df = pd.DataFrame(rows)
    if len(seg_df) == 0:
        st.info("Not enough shoppers in each group for this segment. Widen the filters.")
        st.stop()
    st.plotly_chart(px.bar(seg_df, x=seg, y="uplift", hover_data=["shoppers"],
                           labels={"uplift": "Conversion uplift (treated minus control)"}), width='stretch')
    st.caption("Positive bar = ads create extra orders. Near zero = ads only cost money.")

# ============================================================
# TAB 4: Profit simulator
# ============================================================
with tab4:
    st.subheader("Targeting rule simulator")
    st.write("Choose a rule and a share of shoppers to retarget. Profit is estimated on a test set "
             "using the random control group (so it is not biased).")

    # Split once: train the scoring models on 60%, evaluate on 40%
    feats = all_features
    train, test = train_test_split(df, test_size=0.4, random_state=1, stratify=df["retargeted"])
    Xtr, Xte = make_X(train, feats), make_X(test, feats)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)

    @st.cache_resource
    def fit_scores(_Xtr, _train):
        def rf():
            return RandomForestClassifier(n_estimators=150, min_samples_leaf=50, random_state=42, n_jobs=-1)
        t_mask = (_train["retargeted"] == 1).values
        click_m = rf().fit(_Xtr[t_mask], _train.loc[t_mask, "clicked"])
        conv_t = rf().fit(_Xtr[t_mask], _train.loc[t_mask, "converted"])
        conv_c = rf().fit(_Xtr[~t_mask], _train.loc[~t_mask, "converted"])
        return click_m, conv_t, conv_c

    click_m, conv_t, conv_c = fit_scores(Xtr, train)
    test = test.copy()
    test["p_click"] = click_m.predict_proba(Xte)[:, 1]
    test["uplift_score"] = conv_t.predict_proba(Xte)[:, 1] - conv_c.predict_proba(Xte)[:, 1]

    rule = st.radio("Targeting rule", ["Highest uplift score", "Highest click probability", "Random"], horizontal=True)
    share = st.slider("Share of shoppers to retarget", 0.05, 1.0, 0.30, 0.05)
    population = st.number_input("Weekly shoppers in the pool", value=50000, step=5000)

    def profit_per_shopper(subset):
        # randomised estimate: treated vs control inside the chosen group
        t, c = subset[subset["retargeted"] == 1], subset[subset["retargeted"] == 0]
        if len(t) < 20 or len(c) < 20:
            return np.nan
        uplift = t["converted"].mean() - c["converted"].mean()
        return uplift * margin - cost

    def choose(frame, rule_name, s):
        k = int(len(frame) * s)
        if rule_name == "Highest uplift score":
            return frame.sort_values("uplift_score", ascending=False).head(k)
        if rule_name == "Highest click probability":
            return frame.sort_values("p_click", ascending=False).head(k)
        return frame.sample(k, random_state=0)

    chosen_group = choose(test, rule, share)
    p_rule = profit_per_shopper(chosen_group)
    p_all = profit_per_shopper(test)

    s1, s2, s3 = st.columns(3)
    s1.metric("Profit: your rule (EUR)", f"{p_rule * population * share:,.0f}" if not np.isnan(p_rule) else "n/a")
    s2.metric("Profit: retarget everyone (EUR)", f"{p_all * population:,.0f}")
    s3.metric("Profit: retarget nobody (EUR)", "0")

    st.subheader("Profit curve: how many shoppers to target?")
    shares = np.arange(0.1, 1.01, 0.1)
    curve = []
    for rule_name in ["Highest uplift score", "Highest click probability", "Random"]:
        for s in shares:
            p = profit_per_shopper(choose(test, rule_name, s))
            curve.append({"rule": rule_name, "share": s, "profit": p * population * s if not np.isnan(p) else np.nan})
    st.plotly_chart(px.line(pd.DataFrame(curve), x="share", y="profit", color="rule", markers=True,
                            labels={"profit": "Profit (EUR)", "share": "Share of shoppers retargeted"}),
                    width='stretch')
    st.caption("The best rule is the curve that goes highest. Where the curve peaks is the share to retarget.")
