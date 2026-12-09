from pathlib import Path
import io
import re
import warnings
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Nassau Candy Intelligence", page_icon="🍬", layout="wide")
ROOT = Path(__file__).resolve().parents[1]
DATA_PATHS = [ROOT / "dataset" / "Nassau Candy Distributor.csv",
              ROOT.parent / "dataset" / "Nassau Candy Distributor.csv"]
DATA_PATH = next((p for p in DATA_PATHS if p.exists()), None)

FACTORIES = ["Lot's O' Nuts", "Wicked Choccy's", "Sugar Shack", "Secret Factory", "The Other Factory"]
PRODUCT_FACTORY = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack", "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack", "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Lickable Wallpaper": "Secret Factory", "Wonka Gum": "Secret Factory",
    "Hair Toffee": "The Other Factory", "Kazookles": "The Other Factory",
}
FACTORY_COORDS = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107),
}

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

def money(v):
    return f"${v:,.2f}" if pd.notna(v) else "—"

def safe_num(series):
    return pd.to_numeric(series, errors="coerce")

def section_header(title, subtitle=None):
    st.header(title)
    if subtitle:
        st.caption(subtitle)

def make_features(source):
    d = source.copy()
    if "Product Name" in d:
        d["Current Factory"] = d["Product Name"].map(PRODUCT_FACTORY).fillna("Unmapped")
    if {"Gross Profit", "Sales"}.issubset(d.columns):
        d["Profit Margin (%)"] = np.where(safe_num(d["Sales"]).ne(0),
            safe_num(d["Gross Profit"]) / safe_num(d["Sales"]) * 100, np.nan)
    if {"Sales", "Units"}.issubset(d.columns):
        d["Sales per Unit"] = np.where(safe_num(d["Units"]).ne(0),
            safe_num(d["Sales"]) / safe_num(d["Units"]), np.nan)
    if {"Cost", "Units"}.issubset(d.columns):
        d["Cost per Unit"] = np.where(safe_num(d["Units"]).ne(0),
            safe_num(d["Cost"]) / safe_num(d["Units"]), np.nan)
    if "Order Date" in d:
        parsed = pd.to_datetime(d["Order Date"], format="%d-%m-%Y", errors="coerce")
        d["Order Month"] = parsed.dt.to_period("M").astype("string")
        d["Order Year"] = parsed.dt.year
    if {"Ship Date", "Order Date"}.issubset(d.columns):
        order = pd.to_datetime(d["Order Date"], format="%d-%m-%Y", errors="coerce")
        ship = pd.to_datetime(d["Ship Date"], format="%d-%m-%Y", errors="coerce")
        d["Derived Lead Time (days)"] = (ship - order).dt.days
    return d

def apply_sidebar_filters(data, columns):
    result = data.copy()
    with st.sidebar.expander("Global filters", expanded=True):
        for col in columns:
            if col not in result:
                continue
            s = result[col]
            if (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)) and s.nunique(dropna=True) <= 80:
                vals = sorted(s.dropna().astype(str).unique().tolist())
                chosen = st.multiselect(col, vals, default=vals, key=f"global_{col}")
                if len(chosen) != len(vals):
                    result = result[result[col].astype(str).isin(chosen)]
            elif pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 1 and s.nunique(dropna=True) <= 1000:
                n = safe_num(s).dropna()
                if not n.empty and n.min() < n.max():
                    lo, hi = float(n.min()), float(n.max())
                    bounds = st.slider(col, lo, hi, (lo, hi), key=f"global_num_{col}")
                    result = result[safe_num(result[col]).between(bounds[0], bounds[1])]
    return result

def build_pdf(summary_text):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm)
        styles = getSampleStyleSheet()
        story = [Paragraph("Nassau Candy Intelligence — Report", styles["Title"]), Spacer(1, 12)]
        for line in summary_text.splitlines():
            story.append(Paragraph(line.replace("&", "&amp;"), styles["BodyText"]))
            story.append(Spacer(1, 5))
        doc.build(story)
        return buf.getvalue()
    except Exception:
        return None

if DATA_PATH is None:
    st.error("Dataset not found. Place Nassau Candy Distributor.csv in the project's dataset folder.")
    st.code("Nassau_Candy_Optimization_Project/dataset/Nassau Candy Distributor.csv")
    st.stop()

raw = load_data(str(DATA_PATH))
df = make_features(raw)

# ---------- Sidebar / global state ----------
st.sidebar.title("🍬 Nassau Candy")
st.sidebar.caption("Factory Reallocation & Shipping Optimization")
pages = [
    "Executive Dashboard", "Data Explorer", "Business Analytics",
    "Machine Learning Lab", "Factory Optimization", "Shipping Intelligence",
    "AI Business Analyst", "Reports & Exports"
]
page = st.sidebar.radio("Navigation", pages)
st.sidebar.divider()
st.sidebar.subheader("Feature selection")
all_features = list(df.columns)
default_features = all_features.copy()
selected_features = st.sidebar.multiselect(
    "Add or remove columns used in analysis",
    options=all_features, default=default_features,
    help="This controls analytical availability; it never deletes columns from the source CSV."
)
if not selected_features:
    st.warning("Select at least one feature in the sidebar.")
    st.stop()
analysis = df[selected_features].copy()
filterable = [c for c in ["Region", "Division", "Ship Mode", "Country/Region", "Current Factory", "Product Name"] if c in selected_features]
filtered = apply_sidebar_filters(analysis, filterable)
st.sidebar.caption(f"{len(filtered):,} rows · {len(selected_features)} selected features")
st.sidebar.button("Reset dashboard filters", on_click=lambda: st.rerun())

# Common columns / calculations
has_sales = "Sales" in filtered
has_profit = "Gross Profit" in filtered
has_units = "Units" in filtered
has_cost = "Cost" in filtered

# ---------- 1. Executive Dashboard ----------
if page == "Executive Dashboard":
    section_header("Executive Dashboard", "A live summary of the selected features and filtered records.")
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Records", f"{len(filtered):,}")
    c2.metric("Sales", money(safe_num(filtered["Sales"]).sum()) if has_sales else "Feature not selected")
    c3.metric("Gross profit", money(safe_num(filtered["Gross Profit"]).sum()) if has_profit else "Feature not selected")
    c4.metric("Units", f"{safe_num(filtered['Units']).sum():,.0f}" if has_units else "Feature not selected")
    if has_sales and has_profit:
        sales_total = safe_num(filtered["Sales"]).sum()
        margin = safe_num(filtered["Gross Profit"]).sum() / sales_total * 100 if sales_total else np.nan
        c5.metric("Profit margin", f"{margin:.2f}%" if pd.notna(margin) else "—")
    else:
        c5.metric("Customers", f"{filtered['Customer ID'].nunique():,}" if "Customer ID" in filtered else "Feature not selected")

    left,right = st.columns(2)
    with left:
        st.subheader("Sales by region")
        if {"Region","Sales"}.issubset(filtered.columns):
            st.bar_chart(filtered.groupby("Region")["Sales"].sum().sort_values(ascending=False))
        else: st.info("Select Region and Sales in the feature panel.")
    with right:
        st.subheader("Gross profit by factory")
        if {"Current Factory","Gross Profit"}.issubset(filtered.columns):
            st.bar_chart(filtered.groupby("Current Factory")["Gross Profit"].sum().sort_values(ascending=False))
        else: st.info("Select Current Factory and Gross Profit.")
    st.subheader("Top products")
    if {"Product Name","Sales"}.issubset(filtered.columns):
        top = filtered.groupby("Product Name")["Sales"].sum().sort_values(ascending=False).head(10)
        st.bar_chart(top)
    st.subheader("Selected data preview")
    st.dataframe(filtered.head(250), use_container_width=True, hide_index=True)

# ---------- 2. Data Explorer ----------
elif page == "Data Explorer":
    section_header("Data Explorer", "Select features, filter records, build a chart, and export the exact data behind it.")
    st.write(f"**{len(filtered):,}** records · **{len(selected_features)}** active features")
    st.dataframe(filtered.head(1000), use_container_width=True, hide_index=True)
    st.download_button("Download filtered dataset CSV", filtered.to_csv(index=False).encode("utf-8"),
                       "nassau_filtered_data.csv", "text/csv")
    st.divider()
    st.subheader("Custom graph builder")
    numeric = [c for c in filtered.columns if pd.api.types.is_numeric_dtype(filtered[c])]
    categorical = [c for c in filtered.columns if c not in numeric and filtered[c].nunique(dropna=True) <= 300]
    x_options = categorical + numeric
    if not x_options or not numeric:
        st.info("Keep at least one numeric feature and one suitable grouping feature selected.")
    else:
        a,b,c = st.columns(3)
        x = a.selectbox("Grouping / X feature", x_options, index=0)
        y = b.selectbox("Numeric measure", numeric, index=numeric.index("Sales") if "Sales" in numeric else 0)
        agg = c.selectbox("Aggregation", ["sum","mean","median","min","max","count"])
        chart_type = st.radio("Visualization", ["Bar","Line","Area","Scatter"], horizontal=True)
        if chart_type == "Scatter":
            x_num = st.selectbox("Scatter X variable", numeric, key="scatter_x")
            y_num = st.selectbox("Scatter Y variable", numeric, index=min(1,len(numeric)-1), key="scatter_y")
            points = filtered[[x_num,y_num]].apply(safe_num).dropna()
            if not points.empty: st.scatter_chart(points, x=x_num, y=y_num, use_container_width=True)
        elif x in numeric:
            st.info("For an aggregated chart, choose a categorical feature as the grouping variable.")
        else:
            chart_data = filtered.groupby(x, dropna=False)[y].agg(agg).reset_index().dropna()
            chart_data = chart_data.sort_values(y, ascending=False if chart_type=="Bar" else True)
            st.subheader(f"{agg.title()} of {y} by {x}")
            if chart_type=="Bar": st.bar_chart(chart_data.set_index(x), y=y, use_container_width=True)
            elif chart_type=="Line": st.line_chart(chart_data.set_index(x), y=y, use_container_width=True)
            else: st.area_chart(chart_data.set_index(x), y=y, use_container_width=True)
            st.dataframe(chart_data, use_container_width=True, hide_index=True)
            st.download_button("Download chart data", chart_data.to_csv(index=False).encode("utf-8"),
                               "nassau_chart_data.csv", "text/csv", key="chart_export")

# ---------- 3. Business Analytics ----------
elif page == "Business Analytics":
    section_header("Business Analytics", "Profitability, customer behaviour, Pareto contribution, trends and anomalies.")
    if {"Product Name","Sales"}.issubset(filtered.columns):
        st.subheader("Product profitability and sales")
        product_metrics = filtered.groupby("Product Name").agg(
            Sales=("Sales","sum"),
            Gross_Profit=("Gross Profit","sum") if "Gross Profit" in filtered else ("Sales","sum"),
            Units=("Units","sum") if "Units" in filtered else ("Sales","count")
        ).reset_index()
        st.dataframe(product_metrics.sort_values("Sales",ascending=False), use_container_width=True, hide_index=True)
        st.bar_chart(product_metrics.set_index("Product Name")[["Sales","Gross_Profit"]])
        st.subheader("Pareto analysis — sales contribution")
        pareto = product_metrics.sort_values("Sales",ascending=False).copy()
        pareto["Cumulative Sales %"] = pareto["Sales"].cumsum()/pareto["Sales"].sum()*100
        st.line_chart(pareto.set_index("Product Name")["Cumulative Sales %"])
        st.dataframe(pareto[["Product Name","Sales","Cumulative Sales %"]], use_container_width=True, hide_index=True)
    else:
        st.info("Select Product Name and Sales for product and Pareto analysis.")

    if {"Customer ID","Sales"}.issubset(filtered.columns):
        st.subheader("Customer segmentation")
        cust = filtered.groupby("Customer ID").agg(
            Orders=("Order ID","nunique") if "Order ID" in filtered else ("Sales","count"),
            Sales=("Sales","sum"),
            Units=("Units","sum") if "Units" in filtered else ("Sales","count"),
            Gross_Profit=("Gross Profit","sum") if "Gross Profit" in filtered else ("Sales","sum")
        ).fillna(0)
        try:
            from sklearn.preprocessing import StandardScaler
            from sklearn.cluster import KMeans
            k = st.slider("Number of customer groups",2,6,3)
            if len(cust) >= k:
                X = StandardScaler().fit_transform(cust)
                labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
                cust["Segment"] = labels.astype(str)
                st.dataframe(cust.groupby("Segment").mean(numeric_only=True).round(2), use_container_width=True)
                st.bar_chart(cust.groupby("Segment")["Sales"].mean())
            else: st.info("Not enough customers for the chosen number of groups.")
        except Exception as e: st.warning(f"Clustering unavailable: {e}")
    if len([c for c in ["Sales","Units","Cost","Gross Profit"] if c in filtered]) >= 2:
        st.subheader("Correlation analysis")
        corr_cols = [c for c in ["Sales","Units","Cost","Gross Profit","Profit Margin (%)","Sales per Unit"] if c in filtered]
        corr = filtered[corr_cols].apply(safe_num).corr()
        st.dataframe(corr.style.format("{:.2f}"), use_container_width=True)
        st.caption("Correlation describes association, not causation.")
    numeric_cols = [c for c in filtered if pd.api.types.is_numeric_dtype(filtered[c])]
    if numeric_cols:
        st.subheader("Outlier / anomaly screening")
        col = st.selectbox("Numeric feature to screen", numeric_cols)
        vals = safe_num(filtered[col]).dropna()
        if len(vals):
            q1,q3 = vals.quantile(.25), vals.quantile(.75)
            iqr=q3-q1
            low,high=q1-1.5*iqr,q3+1.5*iqr
            outliers=filtered[(safe_num(filtered[col])<low)|(safe_num(filtered[col])>high)]
            st.write(f"IQR bounds: **{low:,.3f}** to **{high:,.3f}** · flagged rows: **{len(outliers):,}**")
            st.dataframe(outliers.head(300), use_container_width=True, hide_index=True)
    if "Order Month" in filtered and "Sales" in filtered:
        st.subheader("Monthly sales trend")
        monthly=filtered.dropna(subset=["Order Month"]).groupby("Order Month")["Sales"].sum().sort_index()
        if not monthly.empty: st.line_chart(monthly)

# ---------- 4. Machine Learning Lab ----------
elif page == "Machine Learning Lab":
    section_header("Machine Learning Lab", "Compare model performance with different feature sets. This is a regression experiment, not causal proof.")
    numeric = [c for c in filtered if pd.api.types.is_numeric_dtype(filtered[c])]
    if len(numeric)<2:
        st.info("Select at least two numeric features.")
    else:
        try:
            from sklearn.model_selection import train_test_split
            from sklearn.pipeline import make_pipeline
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import StandardScaler
            from sklearn.ensemble import RandomForestRegressor, IsolationForest
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            from sklearn.inspection import permutation_importance
            target = st.selectbox("Prediction target", numeric, index=numeric.index("Gross Profit") if "Gross Profit" in numeric else 0)
            candidates = [c for c in numeric if c != target]
            selected_predictors = st.multiselect("Features included in model", candidates, default=candidates)
            st.caption("For a meaningful test, avoid predictors that mathematically reveal the target. Example: Gross Profit may be directly derived from Sales and Cost.")
            if len(selected_predictors)>=1:
                sample = filtered[selected_predictors+[target]].replace([np.inf,-np.inf],np.nan).dropna(subset=[target])
                X=sample[selected_predictors].apply(safe_num)
                y=safe_num(sample[target])
                if len(sample)>=20:
                    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,random_state=42)
                    model=make_pipeline(SimpleImputer(strategy="median"),RandomForestRegressor(n_estimators=150,random_state=42,min_samples_leaf=2))
                    model.fit(X_train,y_train)
                    pred=model.predict(X_test)
                    r2=r2_score(y_test,pred); mae=mean_absolute_error(y_test,pred); rmse=np.sqrt(mean_squared_error(y_test,pred))
                    x1,x2,x3=st.columns(3); x1.metric("R²",f"{r2:.3f}"); x2.metric("MAE",f"{mae:.3f}"); x3.metric("RMSE",f"{rmse:.3f}")
                    st.subheader("Permutation feature importance")
                    imp=permutation_importance(model,X_test,y_test,n_repeats=5,random_state=42)
                    imp_df=pd.DataFrame({"Feature":selected_predictors,"Importance":imp.importances_mean}).sort_values("Importance",ascending=False)
                    st.bar_chart(imp_df.set_index("Feature"))
                    st.dataframe(imp_df,use_container_width=True,hide_index=True)
                    st.subheader("Feature impact experiment")
                    experiment_rows=[]
                    for feature in selected_predictors:
                        subset=[f for f in selected_predictors if f!=feature]
                        if not subset: continue
                        m=make_pipeline(SimpleImputer(strategy="median"),RandomForestRegressor(n_estimators=100,random_state=42,min_samples_leaf=2))
                        m.fit(X_train[subset],y_train)
                        p=m.predict(X_test[subset])
                        experiment_rows.append({"Removed feature":feature,"R²":r2_score(y_test,p),"MAE":mean_absolute_error(y_test,p),"RMSE":np.sqrt(mean_squared_error(y_test,p))})
                    if experiment_rows:
                        impact=pd.DataFrame(experiment_rows)
                        st.dataframe(impact,use_container_width=True,hide_index=True)
                        st.caption("Each row retrains on the same train/test split after removing one predictor. Metrics are data-dependent and should be validated.")
                else: st.warning("At least 20 usable rows are recommended for this demonstration.")
            st.divider()
            st.subheader("Unsupervised anomaly detection")
            anomaly_features=st.multiselect("Features for anomaly detection",numeric,default=numeric[:min(3,len(numeric))],key="anom")
            contamination=st.slider("Expected anomaly fraction",.01,.15,.05)
            if anomaly_features:
                from sklearn.impute import SimpleImputer
                from sklearn.ensemble import IsolationForest
                vals=filtered[anomaly_features].apply(safe_num).replace([np.inf,-np.inf],np.nan)
                vals=SimpleImputer(strategy="median").fit_transform(vals)
                detector=IsolationForest(contamination=contamination,random_state=42)
                flags=detector.fit_predict(vals)
                result=filtered.copy(); result["Anomaly Flag"]=np.where(flags==-1,"Potential anomaly","Typical")
                st.metric("Potential anomalies",f"{(flags==-1).sum():,}")
                st.dataframe(result[result["Anomaly Flag"]=="Potential anomaly"].head(300),use_container_width=True,hide_index=True)
        except ImportError:
            st.error("Install scikit-learn using: pip install scikit-learn")

# ---------- 5. Factory Optimization ----------
elif page == "Factory Optimization":
    section_header("Factory Optimization", "Explore product-to-factory allocations. All cost and capacity values below are user-supplied scenario inputs, not facts from the dataset.")
    if not {"Product Name","Units","Sales","Gross Profit"}.issubset(filtered.columns):
        st.warning("Select Product Name, Units, Sales and Gross Profit in the sidebar.")
    else:
        base=filtered.groupby("Product Name").agg(Units=("Units","sum"),Sales=("Sales","sum"),Gross_Profit=("Gross Profit","sum")).reset_index()
        base["Current Factory"]=base["Product Name"].map(PRODUCT_FACTORY).fillna("Unmapped")
        st.subheader("Current product-to-factory allocation")
        st.dataframe(base,use_container_width=True,hide_index=True)
        st.subheader("Factory capacity and unit-cost assumptions")
        st.info("Enter verified or explicitly assumed inputs. Blank capacity/costs are not silently treated as zero.")
        if "factory_inputs" not in st.session_state:
            st.session_state.factory_inputs=pd.DataFrame({
                "Factory":FACTORIES,
                "Capacity Units":[np.nan]*len(FACTORIES),
                "Production Cost / Unit":[np.nan]*len(FACTORIES),
                "Transport Cost / Unit":[np.nan]*len(FACTORIES)
            })
        edited=st.data_editor(st.session_state.factory_inputs,use_container_width=True,hide_index=True,
            column_config={"Capacity Units":st.column_config.NumberColumn(min_value=0),"Production Cost / Unit":st.column_config.NumberColumn(min_value=0),"Transport Cost / Unit":st.column_config.NumberColumn(min_value=0)})
        st.session_state.factory_inputs=edited
        st.subheader("Reallocation what-if")
        product=st.selectbox("Product to reallocate",base["Product Name"].tolist())
        current=PRODUCT_FACTORY.get(product,"Unmapped")
        proposed=st.selectbox("Proposed factory",FACTORIES,index=FACTORIES.index(current) if current in FACTORIES else 0)
        row=base[base["Product Name"]==product].iloc[0]
        st.write(f"Current assignment: **{current}** · Proposed assignment: **{proposed}** · Historical units in filtered view: **{row['Units']:,.0f}**")
        inputs=edited.set_index("Factory")
        if proposed==current:
            st.success("Proposed assignment matches the documented current factory.")
        else:
            req=["Production Cost / Unit","Transport Cost / Unit","Capacity Units"]
            if current in inputs.index and proposed in inputs.index and inputs.loc[[current,proposed],req].notna().all().all():
                current_cost=float(inputs.loc[current,"Production Cost / Unit"]+inputs.loc[current,"Transport Cost / Unit"])
                proposed_cost=float(inputs.loc[proposed,"Production Cost / Unit"]+inputs.loc[proposed,"Transport Cost / Unit"])
                delta=(proposed_cost-current_cost)*float(row["Units"])
                cap=float(inputs.loc[proposed,"Capacity Units"])
                assigned=float(base.loc[base["Current Factory"]==proposed,"Units"].sum())
                feasible=(assigned+float(row["Units"])<=cap) if proposed!=current else True
                a,b,c=st.columns(3); a.metric("Scenario cost difference",money(delta)); b.metric("Proposed capacity",f"{cap:,.0f}"); c.metric("Capacity check","Feasible" if feasible else "Exceeds capacity")
                if delta<0: st.success(f"Estimated scenario cost reduction: {money(abs(delta))}")
                else: st.warning(f"Estimated scenario cost increase: {money(delta)}")
                st.caption("Estimate = historical product units × difference in user-entered production + transport cost per unit. This is a scenario, not verified savings.")
            else:
                st.warning("Enter capacity, production cost/unit and transport cost/unit for both current and proposed factories to calculate this scenario.")
        st.subheader("Compare allocation scenarios")
        scenario_rows=[]
        for fac in FACTORIES:
            scenario_rows.append({"Scenario":f"Move {product} to {fac}","Product":product,"Factory":fac,"Historical Units":row["Units"],"Current Factory":current})
        st.dataframe(pd.DataFrame(scenario_rows),use_container_width=True,hide_index=True)
        st.caption("Factory recommendation is constraint-based only after capacities and cost inputs are populated. No factory is declared optimal from historical sales alone.")
        st.subheader("Factory performance")
        factory_perf=base.groupby("Current Factory").agg(Products=("Product Name","nunique"),Units=("Units","sum"),Sales=("Sales","sum"),Gross_Profit=("Gross_Profit","sum")).reset_index()
        st.dataframe(factory_perf,use_container_width=True,hide_index=True)
        st.bar_chart(factory_perf.set_index("Current Factory")[["Sales","Gross_Profit"]])

# ---------- 6. Shipping Intelligence ----------
elif page == "Shipping Intelligence":
    section_header("Shipping Intelligence", "Shipping-mode summaries and factory location reference. Delivery-time prediction is deliberately disabled pending source-date validation.")
    if "Ship Mode" in filtered:
        st.subheader("Orders and sales by shipping mode")
        measure="Sales" if "Sales" in filtered else "Units" if "Units" in filtered else None
        if measure:
            st.bar_chart(filtered.groupby("Ship Mode")[measure].sum())
        st.dataframe(filtered.groupby("Ship Mode").size().rename("Records").reset_index(),use_container_width=True,hide_index=True)
    st.subheader("Factory location reference")
    locations=pd.DataFrame([{"Factory":k,"Latitude":v[0],"Longitude":v[1]} for k,v in FACTORY_COORDS.items()])
    st.map(locations.rename(columns={"Latitude":"lat","Longitude":"lon"}))
    st.dataframe(locations,use_container_width=True,hide_index=True)
    st.caption("Customer coordinates are not present in the supplied dataset. Map shows factory locations only; it does not invent customer routes or road distances.")
    st.subheader("Shipping date quality audit")
    if {"Order Date","Ship Date"}.issubset(raw.columns):
        audit=raw[["Order Date","Ship Date"]].copy()
        audit["Order Date Parsed"]=pd.to_datetime(audit["Order Date"],format="%d-%m-%Y",errors="coerce")
        audit["Ship Date Parsed"]=pd.to_datetime(audit["Ship Date"],format="%d-%m-%Y",errors="coerce")
        audit["Derived Lead Time (days)"]=(audit["Ship Date Parsed"]-audit["Order Date Parsed"]).dt.days
        st.warning("The source date fields previously produced implausible derived lead times (904–1,642 days) and conflict with order-ID year patterns. Validate source data before using these dates as actual transit times.")
        st.dataframe(audit.describe(include="all").T,use_container_width=True)
    st.subheader("Shipping scenario cost estimator")
    rate=st.number_input("User-entered transport cost per unit",min_value=0.0,value=0.0,step=0.1)
    units=float(safe_num(filtered["Units"]).sum()) if "Units" in filtered else 0
    st.metric("Illustrative transport cost",money(rate*units))
    st.caption("This is a user-input scenario estimate, not a carrier quote or observed shipping cost.")

# ---------- 7. AI Business Analyst ----------
elif page == "AI Business Analyst":
    section_header("AI Business Analyst", "Ask simple natural-language questions about the currently filtered dataset. This local analyst uses transparent query rules; it does not call an external LLM.")
    question=st.text_input("Ask about the data",placeholder="Example: Which region has the highest sales?")
    if st.button("Analyze question") and question.strip():
        q=question.lower()
        metric = "Gross Profit" if "profit" in q else "Units" if "unit" in q else "Sales" if "sales" in q or "revenue" in q else None
        group = "Region" if "region" in q else "Current Factory" if "factory" in q else "Product Name" if "product" in q else "Ship Mode" if "ship" in q else "Division" if "division" in q else None
        if metric and group and {metric,group}.issubset(filtered.columns):
            result=filtered.groupby(group)[metric].sum().sort_values(ascending=False)
            st.success(f"Highest {metric.lower()} by {group.lower()}: **{result.index[0]}** ({result.iloc[0]:,.2f}).")
            st.bar_chart(result)
            st.dataframe(result.rename(metric).reset_index(),use_container_width=True,hide_index=True)
        elif "top" in q and "Product Name" in filtered and metric:
            result=filtered.groupby("Product Name")[metric].sum().sort_values(ascending=False).head(10)
            st.bar_chart(result); st.dataframe(result)
        elif "correlation" in q or "relationship" in q:
            nums=[c for c in filtered if pd.api.types.is_numeric_dtype(filtered[c])]
            if len(nums)>=2: st.dataframe(filtered[nums].corr(),use_container_width=True)
            else: st.info("Select at least two numeric features.")
        else:
            st.info("Try questions such as: 'Which region has the highest sales?', 'Compare factory gross profit', 'Top products by sales', or 'Show correlation'.")
    st.subheader("Suggested questions")
    st.markdown("- Which region has the highest sales?\n- Compare factory gross profit.\n- Show top products by sales.\n- Which shipping mode has the most units?\n- Show correlations between numeric features.")
    st.caption("For a true generative AI assistant, connect an approved LLM endpoint and add access controls. This build intentionally works without paid API credentials.")

# ---------- 8. Reports & Exports ----------
elif page == "Reports & Exports":
    section_header("Reports & Exports", "Download filtered records, summary tables and a concise PDF report.")
    st.metric("Filtered records",f"{len(filtered):,}")
    st.download_button("Export filtered records CSV",filtered.to_csv(index=False).encode("utf-8"),"nassau_filtered_records.csv","text/csv")
    numeric=[c for c in filtered if pd.api.types.is_numeric_dtype(filtered[c])]
    if numeric:
        summary=filtered[numeric].describe().T.reset_index(names="Feature")
        st.subheader("Numerical summary")
        st.dataframe(summary,use_container_width=True,hide_index=True)
        st.download_button("Export numerical summary CSV",summary.to_csv(index=False).encode("utf-8"),"nassau_numeric_summary.csv","text/csv")
    lines=[
        f"Rows in filtered view: {len(filtered):,}",
        f"Selected features: {', '.join(selected_features)}",
        f"Sales total: {money(safe_num(filtered['Sales']).sum())}" if "Sales" in filtered else "Sales feature not selected",
        f"Gross profit total: {money(safe_num(filtered['Gross Profit']).sum())}" if "Gross Profit" in filtered else "Gross Profit feature not selected",
        f"Units total: {safe_num(filtered['Units']).sum():,.0f}" if "Units" in filtered else "Units feature not selected",
        "Caution: factory capacity, factory-level costs, verified carrier rates and customer coordinates are not included in the source dataset.",
        "Caution: shipping dates require validation; do not treat derived lead times as actual delivery performance."
    ]
    report="\n".join(lines)
    st.text_area("Report preview",report,height=180)
    pdf=build_pdf(report)
    if pdf:
        st.download_button("Download PDF report",pdf,"nassau_business_report.pdf","application/pdf")
    else:
        st.info("PDF export requires reportlab. CSV exports remain available.")

st.sidebar.divider()
st.sidebar.caption("Decision support only · validate assumptions before operational use")
