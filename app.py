# ============================================================
# Breuninger Retargeting Dashboard (Streamlit)
# Shows the team's results and lets the user simulate a targeting rule.
# Run with:  streamlit run app.py
# ============================================================

# ---------- 1. Imports ----------
import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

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
    # Yes/No columns -> 1/0
    for col in ["retargeted", "clicked", "organic_revisit", "converted"]:
        data[col] = (data[col] == "Yes").astype(int)
    return data


def read_extra(name):
    # result files exported from the team's R scripts (folder dashboard_data or main folder)
    for path in [os.path.join("dashboard_data", name), name]:
        if os.path.exists(path):
            return pd.read_csv(path)
    return None


if os.path.exists(FILE):
    df = load_data(FILE)
else:
    uploaded = st.sidebar.file_uploader("Upload breuninger_retargeting.csv", type="csv")
    if uploaded is None:
        st.info("Please upload the CSV file in the sidebar.")
        st.stop()
    df = load_data(uploaded)

# ---------- 2b. Load the team's model scores (p_click, p_convert, uplift) ----------
SCORES_FILE = "model_outputs.csv"
scores = None
if os.path.exists(SCORES_FILE):
    scores = pd.read_csv(SCORES_FILE)
else:
    scores_up = st.sidebar.file_uploader("Upload model outputs (customer_id + scores)", type="csv", key="scores")
    if scores_up is not None:
        scores = pd.read_csv(scores_up)
if scores is not None:
    scores.columns = [c.strip().lower() for c in scores.columns]
    keep = [c for c in ["customer_id", "split", "p_click", "p_convert", "uplift", "target"] if c in scores.columns]
    df = df.merge(scores[keep], on="customer_id", how="left")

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
st.sidebar.caption(f"Break-even uplift = cost / margin = {cost / margin:.2%}")

st.title("Breuninger: Should we retarget this shopper?")
st.caption("Simulated teaching data. Results come from the team's models. Use the filters on the left to explore.")

# ---------- 4. Columns that are not shopper features ----------
NOT_FEATURES = ["customer_id", "retargeted", "clicked", "organic_revisit", "converted",
                "p_click", "p_convert", "uplift", "split", "target"]
all_features = [c for c in df.columns if c not in NOT_FEATURES]

tab1, tab_res, tab3, tab4, tab5 = st.tabs(
    ["1. Data explorer", "2. Model results", "3. Cannibalisation", "4. Profit simulator", "5. Recommendation"])

# ============================================================
# TAB 1: Data explorer
# ============================================================
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Shoppers", f"{len(data):,}")
    c2.metric("Share retargeted", f"{data['retargeted'].mean():.1%}")
    c3.metric("Click rate (retargeted)", f"{data[data['retargeted'] == 1]['clicked'].mean():.1%}")
    c4.metric("Conversion rate", f"{data['converted'].mean():.1%}")

    st.subheader("Rate by group")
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
    # ----- Click model -----
    st.subheader("Click model: who clicks on a retargeting ad?")
    st.write("Trained only on retargeted shoppers (the control group never saw an ad). "
             "Results on the test set (4,182 retargeted shoppers).")
    auc = pd.DataFrame({"Model": ["Logistic regression", "Random forest", "Decision tree"],
                        "AUC (test)": [0.764, 0.754, 0.679]})
    r1, r2 = st.columns(2)
    r1.dataframe(auc, hide_index=True)
    r2.write("Winner: **logistic regression** (highest AUC and easy to explain). At a 0.15 threshold it targets "
             "21.5% of shoppers, catches 55% of all clickers, and 28% of those targeted click (2.6x the 10.8% base rate).")
    st.caption("Accuracy is misleading here: about 89% of shoppers do not click, so always predicting 'No' is already about 89% accurate.")

    drivers = pd.DataFrame({
        "Driver": ["Abandoned cart", "Breuninger card holder", "Email traffic (vs Affiliate)", "Social traffic (vs Affiliate)",
                   "Viewed sale items", "Mobile (vs Desktop)", "Returning customer", "Luxury brand tier"],
        "Odds ratio": [2.73, 2.07, 1.66, 1.50, 1.38, 1.36, 0.44, 0.60]})
    st.plotly_chart(px.bar(drivers.sort_values("Odds ratio"), x="Odds ratio", y="Driver", orientation="h",
                           title="Main drivers of clicking (odds ratios)"), width='stretch')
    st.caption("Above 1 = more likely to click. Below 1 = less likely. Clicking is not buying: these shoppers may come back anyway.")
    for img, title in [("p2_roc.png", "Click model: ROC curves"), ("p2_rf_importance.png", "Click model: random forest importance"),
                       ("p2_tree.png", "Click model: decision tree")]:
        if os.path.exists(img):
            with st.expander(title):
                st.image(img)

    # ----- Conversion model -----
    comp = read_extra("conv_model_comparison.csv")
    if comp is not None:
        st.divider()
        st.subheader("Conversion model: who buys within 14 days?")
        left, right = st.columns(2)
        left.plotly_chart(px.bar(comp, x="model", y="test_auc", title="Test AUC of the 3 models",
                                 labels={"test_auc": "AUC", "model": ""}, range_y=[0.5, 0.8]), width='stretch')
        roc = read_extra("conv_roc_points.csv")
        if roc is not None:
            fig = px.line(roc, x="fpr", y="tpr", title="ROC curve (logistic regression)",
                          labels={"fpr": "False positive rate", "tpr": "True positive rate"})
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color=GREY))
            right.plotly_chart(fig, width='stretch')

        cut = read_extra("conv_cutoffs.csv")
        if cut is not None:
            st.write("**Choose a cutoff:** shoppers with a purchase probability above it are flagged as likely buyers.")
            cutoff = st.select_slider("Cutoff", options=list(cut["cutoff"]), value=0.15)
            row = cut[cut["cutoff"] == cutoff].iloc[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Accuracy", f"{row['accuracy']:.1%}")
            k2.metric("Recall (buyers caught)", f"{row['recall']:.1%}")
            k3.metric("Precision", f"{row['precision']:.1%}")
            k4.metric("Share flagged", f"{row['share_flagged']:.1%}")
            cm = pd.DataFrame([[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]],
                              index=["Actual: no purchase", "Actual: purchase"],
                              columns=["Predicted: no purchase", "Predicted: purchase"])
            st.dataframe(cm)
            st.caption("The team uses the 0.15 cutoff. At 0.50 accuracy looks high but almost no buyer is found.")

        coefs = read_extra("conv_coefficients.csv")
        if coefs is not None:
            c = coefs[coefs["term"] != "(Intercept)"].copy()
            c = c[c["p_value"] < 0.05]
            c["strength"] = np.abs(np.log(c["odds_ratio"]))
            c = c.sort_values("strength", ascending=False).head(12).sort_values("odds_ratio")
            st.plotly_chart(px.bar(c, x="odds_ratio", y="term", orientation="h",
                                   title="Main drivers of buying (odds ratios, significant ones)",
                                   labels={"odds_ratio": "Odds ratio", "term": ""}), width='stretch')

# ============================================================
# TAB 3: Cannibalisation
# ============================================================
with tab3:
    st.subheader("Do the ads create orders, or would shoppers buy anyway?")

    summ = read_extra("cannibalisation_summary.csv")
    if summ is not None:
        s = dict(zip(summ["metric"], summ["value"]))
        st.write("**Team result, all 20,000 shoppers**")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Orders observed (retargeted)", f"{s['orders_observed']:,.0f}")
        b2.metric("Would have happened anyway", f"{s['orders_anyway']:,.0f}",
                  f"{s['orders_anyway'] / s['orders_observed']:.0%} of orders", delta_color="off")
        b3.metric("Really caused by the ads", f"{s['orders_caused']:,.0f}")
        b4.metric("Credited to clicks", f"{s['orders_credited_by_clicks']:,.0f}",
                  f"{s['overstatement']:.1f}x too high", delta_color="off")
        v1, v2, v3 = st.columns(3)
        v1.metric("Visit rate: control", f"{s['visit_rate_control']:.1%}")
        v2.metric("Visit rate: retargeted", f"{s['visit_rate_retargeted']:.1%}")
        v3.metric("Clicks that would have visited anyway", f"{s['share_clicks_anyway']:.0%}")
        st.caption("The control group was chosen at random, so the gap between the two groups is the effect of the ads. "
                   "Click reporting counts every order after a click, so it overstates the effect.")
        st.divider()

    st.write("**Explore with the filters on the left**")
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
    else:
        st.plotly_chart(px.bar(seg_df, x=seg, y="uplift", hover_data=["shoppers"],
                               labels={"uplift": "Conversion uplift (treated minus control)"}), width='stretch')
        st.caption("Positive bar = ads create extra orders. Near zero = ads only cost money.")

    if "uplift" in data.columns and "p_convert" in data.columns:
        scored = data.dropna(subset=["uplift", "p_convert"])
        if len(scored) > 0:
            st.subheader("Who would have bought anyway? (model scores, test shoppers)")
            st.write("High purchase probability but near-zero uplift = the shopper would have bought anyway, "
                     "so the ad money is wasted.")
            sample = scored.sample(min(3000, len(scored)), random_state=0)
            st.plotly_chart(px.scatter(sample, x="p_convert", y="uplift", opacity=0.4,
                                       labels={"p_convert": "Chance of buying (if retargeted)",
                                               "uplift": "Extra chance of buying caused by the ad"}), width='stretch')

# ============================================================
# TAB 4: Profit simulator
# ============================================================
with tab4:
    st.subheader("Targeting rule simulator")
    if scores is None:
        st.info("Upload the model outputs file in the sidebar.")
        st.stop()

    labels = {"uplift": "Highest uplift", "p_click": "Highest click probability",
              "p_convert": "Highest purchase probability"}
    rules = {labels[c]: c for c in labels if c in data.columns}
    rules["Random"] = None
    have_pconv = "p_convert" in data.columns
    have_uplift = "uplift" in data.columns

    # keep only shoppers with scores (the test set), so the scores are not over-optimistic
    score_cols = [c for c in ["p_click", "p_convert", "uplift"] if c in data.columns]
    base = data.dropna(subset=score_cols)
    if len(base) < 100:
        st.warning("Too few scored shoppers with these filters. Widen the filters on the left.")
        st.stop()
    if "split" in base.columns and not have_uplift:
        if st.checkbox("Evaluate on test shoppers only (recommended)", value=True):
            base = base[base["split"] == "test"]

    st.write("Choose a rule and how many shoppers to retarget. Profit is **measured with the random control group**: "
             "conversion of retargeted minus control inside the chosen group, times the margin, minus the ad cost.")

    c1, c2 = st.columns(2)
    rule = c1.radio("Targeting rule", list(rules.keys()))
    population = c2.number_input("Shoppers in the pool", value=int(len(base)), step=1000)
    c2.caption(f"{len(base):,} = the test shoppers used in the team's slides. Enter 20,000 to scale to the full pool.")

    col = rules[rule]
    mode = "Top share of shoppers"
    if col is not None:
        mode = st.radio("Choose shoppers by", ["Top share of shoppers", f"{col} above a value"],
                        index=1 if col == "uplift" else 0, horizontal=True, key=f"mode_{col}")
    if mode == "Top share of shoppers":
        share = st.slider("Share of shoppers to retarget", 0.05, 1.0, 0.30, 0.05)
    else:
        lo, hi = float(base[col].min()), float(base[col].max())
        default = float(np.clip(cost / margin, lo, hi)) if col == "uplift" else float(base[col].median())
        thr = st.slider(f"Retarget shoppers with {col} above", lo, hi, default, key=f"thr_{col}")
        if col == "uplift":
            st.caption(f"Break-even uplift is cost / margin = {cost / margin:.2%}. Targeting above it is the team's rule.")

    scale = population / len(base)

    def pick(frame, rule_name, share_value):
        k = int(len(frame) * share_value)
        c = rules[rule_name]
        if c is None:
            return frame.sample(k, random_state=0)
        return frame.sort_values(c, ascending=False).head(k)

    def stats(group):
        n = len(group)
        t, c = group[group["retargeted"] == 1], group[group["retargeted"] == 0]
        if len(t) >= 20 and len(c) >= 20:
            extra = (t["converted"].mean() - c["converted"].mean()) * n
        else:
            extra = np.nan
        out = {"shoppers": n * scale, "extra orders": extra * scale, "cost (EUR)": n * cost * scale,
               "profit (EUR)": extra * margin * scale - n * cost * scale}
        out["cost per extra order (EUR)"] = (n * cost) / extra if extra and extra > 0 else np.nan
        out["expected orders"] = group["p_convert"].sum() * scale if have_pconv else np.nan
        return out

    if mode == "Top share of shoppers":
        chosen = pick(base, rule, share)
    else:
        chosen = base[base[col] >= thr]
    mine = stats(chosen)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Shoppers targeted", f"{mine['shoppers']:,.0f}", f"{len(chosen) / len(base):.0%} of the pool", delta_color="off")
    m2.metric("Extra orders", f"{mine['extra orders']:,.0f}" if not np.isnan(mine["extra orders"]) else "n/a")
    m3.metric("Cost (EUR)", f"{mine['cost (EUR)']:,.0f}")
    m4.metric("Profit (EUR)", f"{mine['profit (EUR)']:,.0f}" if not np.isnan(mine["profit (EUR)"]) else "n/a")
    if have_pconv:
        e1, e2 = st.columns(2)
        e1.metric("Expected orders from these shoppers (sum of p_convert)", f"{mine['expected orders']:,.0f}")
        e2.metric("Expected order value (EUR) = orders x margin", f"{mine['expected orders'] * margin:,.0f}")
        st.caption("Expected orders count every likely purchase, also those that would have happened without the ad. "
                   "Only the extra orders above are caused by the ads.")

    # comparison with other strategies
    rows = {"Your rule": mine, "Target everyone": stats(base),
            "Target nobody": {"shoppers": 0, "extra orders": 0, "cost (EUR)": 0, "profit (EUR)": 0,
                              "cost per extra order (EUR)": np.nan}}
    k = len(chosen)
    if "p_click" in base.columns:
        rows["Top clickers (same size)"] = stats(base.sort_values("p_click", ascending=False).head(k))
    if have_pconv:
        rows["Top buyers (same size)"] = stats(base.sort_values("p_convert", ascending=False).head(k))
    comp_df = pd.DataFrame(rows).T
    st.subheader("Comparison")
    st.dataframe(comp_df[["shoppers", "extra orders", "cost (EUR)", "profit (EUR)", "cost per extra order (EUR)"]].round(1))
    st.plotly_chart(px.bar(comp_df.reset_index(), x="index", y="profit (EUR)", labels={"index": ""}), width='stretch')

    # profit curve
    st.subheader("Profit curve: how many shoppers to target?")
    curve = []
    for rule_name in rules:
        for sh in np.arange(0.1, 1.01, 0.1):
            curve.append({"rule": rule_name, "share": sh, "profit": stats(pick(base, rule_name, sh))["profit (EUR)"]})
    curve = pd.DataFrame(curve).dropna()
    st.plotly_chart(px.line(curve, x="share", y="profit", color="rule", markers=True,
                            labels={"profit": "Profit (EUR)", "share": "Share of shoppers retargeted"}), width='stretch')

    best = curve.loc[curve["profit"].idxmax()]
    all_profit = stats(base)["profit (EUR)"]
    if best["profit"] <= 0:
        st.warning("With these settings no rule makes a profit: the best choice is to not retarget.")
    elif best["rule"] == "Random":
        st.success(f"Best option: retarget **{best['share']:.0%}** of shoppers at random, profit about "
                   f"**{best['profit']:,.0f} EUR**. Ranking with the models does not beat random here.")
    else:
        st.success(f"Best option on this curve: **{best['rule']}**, retarget the top **{best['share']:.0%}** of shoppers, "
                   f"profit about **{best['profit']:,.0f} EUR** (vs {all_profit:,.0f} EUR if we retarget everyone).")

# ============================================================
# TAB 5: Recommendation (team's final numbers)
# ============================================================
with tab5:
    strat = read_extra("targeting_strategies.csv")
    if strat is None:
        st.info("Add the folder dashboard_data to see the final recommendation.")
    else:
        rule_row = strat[strat["strategy"] == "Uplift rule"].iloc[0]
        all_row = strat[strat["strategy"] == "Target everyone"].iloc[0]
        st.subheader("Recommendation for the CMO")
        st.success(
            f"Retarget a shopper only if the predicted uplift is above cost / margin (1.50 / 45 = 3.33 points). "
            f"This targets {rule_row['shoppers'] / all_row['shoppers']:.0%} of shoppers and makes "
            f"**{rule_row['profit']:,.0f} EUR** instead of {all_row['profit']:,.0f} EUR when retargeting everyone "
            f"({rule_row['profit'] / all_row['profit']:.1f}x), at {rule_row['cost_per_extra_order']:.1f} EUR per extra order "
            f"instead of {all_row['cost_per_extra_order']:.1f} EUR. Results on the 6,000 test shoppers.")

        st.plotly_chart(px.bar(strat, x="strategy", y="profit", labels={"profit": "Profit (EUR)", "strategy": ""},
                               title="Profit of the 5 strategies (test set)"), width='stretch')
        show = strat.rename(columns={"extra_orders": "extra orders", "cost_per_extra_order": "cost per extra order (EUR)",
                                     "cost": "cost (EUR)", "profit": "profit (EUR)"}).round(1)
        st.dataframe(show, hide_index=True)

        dec = read_extra("uplift_deciles.csv")
        if dec is not None:
            fig = px.bar(dec, x="decile", y="uplift_pts", title="Measured uplift by decile (points of conversion)",
                         labels={"uplift_pts": "Uplift (points)", "decile": "Decile (1 = highest predicted uplift)"})
            fig.add_hline(y=float(dec["break_even_pts"].iloc[0]), line_dash="dash", line_color=GOLD,
                          annotation_text="Break-even 3.33 pts")
            st.plotly_chart(fig, width='stretch')
            st.caption("Only the top deciles earn more than the ad costs. The rest only cost money.")

        prof = read_extra("keep_vs_stop_profiles.csv")
        if prof is not None:
            st.subheader("Who to keep targeting, who to stop")
            pt = prof.set_index("group").T
            pt.index = ["New customers", "Breuninger card", "App users", "Newsletter", "Luxury brands",
                        "Email traffic", "Social traffic", "Past orders (average)"]
            pt = pt.rename(columns={"keep": "Keep targeting", "stop": "Stop"})
            pt_fmt = pt.copy().astype(object)
            for name in pt.index[:-1]:
                pt_fmt.loc[name] = [f"{v:.0%}" for v in pt.loc[name]]
            pt_fmt.loc["Past orders (average)"] = [f"{v:.1f}" for v in pt.loc["Past orders (average)"]]
            st.dataframe(pt_fmt)
            st.caption("Shoppers to keep are mostly new customers without card or app. Loyal shoppers would have bought anyway.")

        sc = read_extra("cost_margin_scenarios.csv")
        if sc is not None:
            st.subheader("What if cost or margin change?")
            sc = sc.copy()
            sc["gain vs everyone"] = sc["rule_profit"] - sc["everyone_profit"]
            t1, t2 = st.columns(2)
            t1.write("Profit of the rule (EUR)")
            t1.dataframe(sc.pivot(index="cost", columns="margin", values="rule_profit").round(0))
            t2.write("Profit of 'target everyone' (EUR)")
            t2.dataframe(sc.pivot(index="cost", columns="margin", values="everyone_profit").round(0))
            st.caption("Rows = cost per shopper (EUR), columns = margin per order (EUR). The rule stays profitable in every scenario.")
