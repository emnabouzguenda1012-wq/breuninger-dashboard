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

# ---------- 2b. Load the team's model outputs (uplift, p_click, p_convert) ----------
SCORES_FILE = "model_outputs.csv"
scores = None
if os.path.exists(SCORES_FILE):
    scores = pd.read_csv(SCORES_FILE)
else:
    scores_up = st.sidebar.file_uploader("Upload model outputs (customer_id + p_click / p_convert / uplift)", type="csv", key="scores")
    if scores_up is not None:
        scores = pd.read_csv(scores_up)
if scores is not None:
    scores.columns = [c.strip().lower() for c in scores.columns]
    keep = [c for c in ["customer_id", "split", "p_click", "p_convert", "uplift"] if c in scores.columns]
    df = df.merge(scores[keep], on="customer_id", how="inner")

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
NOT_FEATURES = ["customer_id", "retargeted", "clicked", "organic_revisit", "converted", "p_click", "p_convert", "uplift", "split"]
all_features = [c for c in df.columns if c not in NOT_FEATURES]


def make_X(frame, features):
    # turn text columns into 0/1 columns
    return pd.get_dummies(frame[features], drop_first=True).astype(float)


tab1, tab_res, tab3, tab4 = st.tabs(["1. Data explorer", "2. Model results", "3. Cannibalisation", "4. Profit simulator"])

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
# TAB 2: Model results (from the team's R scripts)
# ============================================================
with tab_res:
    st.subheader("Click model: who clicks on a retargeting ad?")
    st.write("Trained only on retargeted shoppers (the control group never saw an ad). "
             "Results on the test set (4,182 retargeted shoppers), from the team's R script.")
    auc = pd.DataFrame({"Model": ["Logistic regression", "Random forest", "Decision tree"],
                        "AUC (test)": [0.764, 0.754, 0.679]})
    r1, r2 = st.columns(2)
    r1.dataframe(auc, hide_index=True)
    r2.write("Winner: **logistic regression** (highest AUC and easy to explain). At a 0.15 threshold it targets "
             "21.5% of shoppers, catches 55% of all clickers, and 28% of those targeted click (2.6x the 10.8% base rate).")
    st.caption("Accuracy is misleading here: about 89% of shoppers do not click, so always predicting 'No' is already about 89% accurate.")

    st.subheader("Main drivers of clicking (odds ratios)")
    drivers = pd.DataFrame({
        "Driver": ["Abandoned cart", "Breuninger card holder", "Email traffic (vs Affiliate)", "Social traffic (vs Affiliate)",
                   "Viewed sale items", "Mobile (vs Desktop)", "Returning customer", "Luxury brand tier"],
        "Odds ratio": [2.73, 2.07, 1.66, 1.50, 1.38, 1.36, 0.44, 0.60]})
    st.plotly_chart(px.bar(drivers.sort_values("Odds ratio"), x="Odds ratio", y="Driver", orientation="h"), width='stretch')
    st.caption("Above 1 = more likely to click. Below 1 = less likely. Clicking is not buying: these shoppers may come back anyway.")

    for img, title in [("p2_roc.png", "ROC curves"), ("p2_rf_importance.png", "Random forest importance"),
                       ("p2_tree.png", "Decision tree")]:
        if os.path.exists(img):
            with st.expander(title):
                st.image(img)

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

    if "uplift" in data.columns and "p_convert" in data.columns:
        st.subheader("Who would have bought anyway? (model scores)")
        st.write("High purchase probability but near-zero uplift = the shopper would have bought anyway, "
                 "so the 1.50 EUR is wasted.")
        sample = data.sample(min(3000, len(data)), random_state=0)
        st.plotly_chart(px.scatter(sample, x="p_convert", y="uplift", opacity=0.4,
                                   labels={"p_convert": "Chance of buying (if retargeted)",
                                           "uplift": "Extra chance of buying caused by the ad"}), width='stretch')
        hi = data["p_convert"] >= data["p_convert"].median()
        low_up = data["uplift"] <= 0.01
        st.metric("Likely buyers with almost no uplift", f"{(hi & low_up).mean():.1%} of shoppers")

# ============================================================
# TAB 4: Profit simulator (uses the team's scores)
# ============================================================
with tab4:
    st.subheader("Targeting rule simulator")
    if scores is None:
        st.info("Upload the model outputs file (customer_id + p_click / p_convert / uplift) in the sidebar.")
        st.stop()

    labels = {"uplift": "Highest uplift", "p_click": "Highest click probability",
              "p_convert": "Highest purchase probability"}
    rules = {labels[c]: c for c in labels if c in data.columns}
    rules["Random"] = None
    have_uplift = "uplift" in data.columns
    have_pconv = "p_convert" in data.columns

    # scores were fitted on the train rows, so we judge them on test rows only
    base = data
    if "split" in data.columns:
        if st.checkbox("Evaluate on test shoppers only (recommended)", value=True):
            base = data[data["split"] == "test"]
    st.caption(f"{len(base):,} shoppers used for the simulation. Results are scaled to the weekly pool below.")

    c1, c2 = st.columns(2)
    rule = c1.radio("Targeting rule", list(rules.keys()))
    population = c2.number_input("Weekly shoppers in the pool", value=50000, step=5000)

    col = rules[rule]
    if col is None:
        mode = "Top share of shoppers"
    else:
        mode = st.radio("Choose shoppers by", ["Top share of shoppers", f"{col} above a value"], horizontal=True)
    if mode == "Top share of shoppers":
        share = st.slider("Share of shoppers to retarget", 0.05, 1.0, 0.30, 0.05)
    else:
        lo, hi = float(base[col].min()), float(base[col].max())
        thr = st.slider(f"Retarget shoppers with {col} above", lo, hi, float(base[col].median()))

    def pick(frame, rule_name, share_value):
        k = int(len(frame) * share_value)
        c = rules[rule_name]
        if c is None:
            return frame.sample(k, random_state=0)
        return frame.sort_values(c, ascending=False).head(k)

    scale = population / len(base)

    def stats(group):
        n = len(group)
        if have_uplift:
            extra = group["uplift"].sum()
        else:
            # no uplift score: estimate it with the random control group
            t, c = group[group["retargeted"] == 1], group[group["retargeted"] == 0]
            extra = (t["converted"].mean() - c["converted"].mean()) * n if len(t) >= 20 and len(c) >= 20 else np.nan
        anyway = group["p_convert"].sum() - extra if have_pconv else np.nan
        expected = group["p_convert"].sum() if have_pconv else np.nan
        return {"shoppers": n * scale, "extra orders": extra * scale, "cost (EUR)": n * cost * scale,
                "profit (EUR)": extra * margin * scale - n * cost * scale, "orders anyway": anyway * scale,
                "expected orders": expected * scale, "expected value (EUR)": expected * margin * scale}

    if mode == "Top share of shoppers":
        chosen = pick(base, rule, share)
    else:
        chosen = base[base[col] >= thr]
    mine = stats(chosen)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Shoppers targeted", f"{mine['shoppers']:,.0f}")
    m2.metric("Extra orders", f"{mine['extra orders']:,.0f}" if not np.isnan(mine["extra orders"]) else "n/a")
    m3.metric("Cost (EUR)", f"{mine['cost (EUR)']:,.0f}")
    m4.metric("Profit (EUR)", f"{mine['profit (EUR)']:,.0f}" if not np.isnan(mine["profit (EUR)"]) else "n/a")
    if have_pconv:
        e1, e2 = st.columns(2)
        e1.metric("Expected orders from targeted shoppers (sum of p_convert)", f"{mine['expected orders']:,.0f}")
        e2.metric("Expected order value (EUR) = orders x margin", f"{mine['expected value (EUR)']:,.0f}")
    if have_pconv and have_uplift:
        st.metric("Of these, orders that would have happened anyway (cannibalised)", f"{mine['orders anyway']:,.0f}")

    # comparison with other strategies
    rows = {"Your rule": mine, "Target everyone": stats(base),
            "Target nobody": {"shoppers": 0, "extra orders": 0, "cost (EUR)": 0, "profit (EUR)": 0, "orders anyway": 0,
                       "expected orders": 0, "expected value (EUR)": 0}}
    if "p_click" in base.columns:
        rows["Target top clickers (same size)"] = stats(base.sort_values("p_click", ascending=False).head(len(chosen)))
    comp = pd.DataFrame(rows).T.round(0)
    st.subheader("Comparison")
    st.dataframe(comp[["shoppers", "extra orders", "cost (EUR)", "profit (EUR)"]])
    st.plotly_chart(px.bar(comp.reset_index(), x="index", y="profit (EUR)", labels={"index": ""}), width='stretch')

    # profit curve
    st.subheader("Profit curve: how many shoppers to target?")
    curve = []
    for rule_name in rules:
        for sh in np.arange(0.1, 1.01, 0.1):
            curve.append({"rule": rule_name, "share": sh, "profit": stats(pick(base, rule_name, sh))["profit (EUR)"]})
    curve = pd.DataFrame(curve)
    st.plotly_chart(px.line(curve, x="share", y="profit", color="rule", markers=True,
                            labels={"profit": "Profit (EUR)", "share": "Share of shoppers retargeted"}), width='stretch')

    best = curve.loc[curve["profit"].idxmax()]
    all_profit = stats(base)["profit (EUR)"]
    if best["profit"] <= 0:
        st.warning("With these settings no rule makes a profit: the best choice is to not retarget.")
    elif best["rule"] == "Random":
        st.success(f"Best option: retarget **{best['share']:.0%}** of shoppers at random, profit about "
                   f"**{best['profit']:,.0f} EUR** per week. Ranking with the model does not beat random here.")
    else:
        st.success(f"Best option: **{best['rule']}**, retarget the top **{best['share']:.0%}** of shoppers, profit about "
                   f"**{best['profit']:,.0f} EUR** per week (vs {all_profit:,.0f} EUR if we retarget everyone).")
