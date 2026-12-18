import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
from explain import top_factors, explain_rules

st.set_page_config(page_title="Readmission Risk", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "models" / "xgb_model.joblib")
    return model, shap.TreeExplainer(model)


@st.cache_data
def load_data():
    X = pd.read_csv(ROOT / "app_data" / "X_test.csv")
    scored = pd.read_csv(ROOT / "app_data" / "scored.csv")
    X.index = scored["patient_id"].values
    scored = scored.set_index("patient_id")
    return X, scored


model, explainer = load_model()
X, scored = load_data()
BASE = scored["actual"].mean()

page = st.sidebar.radio("Page", ["Overview", "Risk trends", "Patient lookup", "Model performance"])
st.sidebar.caption("Demo on public data (UCI Diabetes 130-US Hospitals). Not for clinical use.")

if page == "Overview":
    st.title("Patient readmission risk")
    top_pct = st.slider("Flag the riskiest X% of patients", 5, 30, 20)
    thr = np.percentile(scored["risk"], 100 - top_pct)
    flagged = scored[scored["risk"] >= thr]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", f"{len(scored):,}")
    c2.metric("Average predicted risk", f"{scored['risk'].mean():.1%}")
    c3.metric("Flagged high-risk", f"{len(flagged):,}")
    c4.metric("Readmission rate in flagged", f"{flagged['actual'].mean():.1%}",
              f"{flagged['actual'].mean() / BASE:.1f}x average")
    st.plotly_chart(px.histogram(scored, x="risk", nbins=50,
                                 title="Distribution of predicted risk"), use_container_width=True)

elif page == "Risk trends":
    st.title("Risk by segment")
    st.caption("This dataset has no dates, so trends are shown by patient segment, not over time.")
    seg = st.selectbox("Segment by", ["age", "diag_1_group", "number_inpatient",
                                      "time_in_hospital", "gender"])
    d = scored.copy()
    if seg == "number_inpatient":
        d[seg] = d[seg].clip(upper=4).astype(str).replace("4", "4+")
    g = d.groupby(seg).agg(patients=("risk", "size"), predicted=("risk", "mean"),
                           actual=("actual", "mean")).reset_index()
    if seg in ("time_in_hospital",):
        g = g.sort_values(seg)
    fig = px.bar(g.melt(id_vars=[seg, "patients"], value_vars=["predicted", "actual"],
                        var_name="type", value_name="rate"),
                 x=seg, y="rate", color="type", barmode="group")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(g.round(3), use_container_width=True)

elif page == "Patient lookup":
    st.title("Patient lookup")
    order = scored.sort_values("risk", ascending=False)
    pid = st.selectbox("Patient (sorted by risk, highest first)", order.index[:500])
    row = scored.loc[pid]
    pos = X.index.get_loc(pid)
    sv = explainer(X.iloc[[pos]])
    risk = float(row["risk"])

    c1, c2 = st.columns([1, 2])
    with c1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=risk * 100, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 50]},
                   "steps": [{"range": [0, 9], "color": "#d9f0d3"},
                             {"range": [9, 18], "color": "#fff2b3"},
                             {"range": [18, 50], "color": "#f7c4c4"}]}))
        gauge.update_layout(height=260, margin=dict(t=30, b=0))
        st.plotly_chart(gauge, use_container_width=True)
        st.write(f"Age {row['age']} | {row['gender']} | {row['diag_1_group']}")
    with c2:
        factors = top_factors(sv.values[0], X.iloc[pos].values, list(X.columns))
        st.subheader("Explanation")
        st.write(explain_rules(risk, factors))

    st.subheader("What drove this score (SHAP)")
    plt.figure()
    shap.plots.waterfall(sv[0], max_display=10, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)
    st.caption("SHAP values are on the model's raw scale. Positive pushes risk up.")

else:
    st.title("Model performance")
    y, r = scored["actual"], scored["risk"]
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", f"{roc_auc_score(y, r):.3f}")
    c2.metric("PR-AUC", f"{average_precision_score(y, r):.3f}", f"baseline {BASE:.3f}")
    fpr, tpr, _ = roc_curve(y, r)
    fig = px.area(x=fpr, y=tpr, labels={"x": "False positive rate", "y": "True positive rate"},
                  title="ROC curve")
    fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dash"))
    st.plotly_chart(fig, use_container_width=True)

    top_pct = st.slider("Flag the riskiest X%", 5, 50, 20, key="perf")
    flagged = r >= np.percentile(r, 100 - top_pct)
    st.write(f"Flagging the top {top_pct}% catches **{y[flagged].sum() / y.sum():.1%}** of "
             f"readmissions, with **{y[flagged].mean():.1%}** precision "
             f"(average is {BASE:.1%}).")
