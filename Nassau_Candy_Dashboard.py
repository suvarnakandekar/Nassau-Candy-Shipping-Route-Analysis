import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# NASSAU CANDY DISTRIBUTOR - SHIPPING ROUTE ANALYSIS DASHBOARD
# ============================================================

st.set_page_config(
    page_title="Nassau Candy | Shipping Route Analysis",
    page_icon="🍬",
    layout="wide"
)

FACTORY_MAPPING = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Kazookles": "The Other Factory"
}


US_STATE_CODES = {
    "Alabama":"AL","Alaska":"AK","Arizona":"AZ","Arkansas":"AR","California":"CA",
    "Colorado":"CO","Connecticut":"CT","Delaware":"DE","Florida":"FL","Georgia":"GA",
    "Hawaii":"HI","Idaho":"ID","Illinois":"IL","Indiana":"IN","Iowa":"IA","Kansas":"KS",
    "Kentucky":"KY","Louisiana":"LA","Maine":"ME","Maryland":"MD","Massachusetts":"MA",
    "Michigan":"MI","Minnesota":"MN","Mississippi":"MS","Missouri":"MO","Montana":"MT",
    "Nebraska":"NE","Nevada":"NV","New Hampshire":"NH","New Jersey":"NJ","New Mexico":"NM",
    "New York":"NY","North Carolina":"NC","North Dakota":"ND","Ohio":"OH","Oklahoma":"OK",
    "Oregon":"OR","Pennsylvania":"PA","Rhode Island":"RI","South Carolina":"SC",
    "South Dakota":"SD","Tennessee":"TN","Texas":"TX","Utah":"UT","Vermont":"VT",
    "Virginia":"VA","Washington":"WA","West Virginia":"WV","Wisconsin":"WI","Wyoming":"WY",
    "District of Columbia":"DC"
}

REQUIRED_COLUMNS = [
    "Order ID", "Order Date", "Ship Date", "Ship Mode",
    "Region", "State/Province", "Product Name", "Sales", "Gross Profit"
]


@st.cache_data
def read_uploaded_file(file_bytes, file_name):
    """Read CSV bytes uploaded through Streamlit."""
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


@st.cache_data
def read_local_file(path):
    """Read the default local CSV file."""
    return pd.read_csv(path)


def prepare_data(raw_df):
    """Clean dates, numeric fields and create factory/route columns."""
    data = raw_df.copy()
    data.columns = data.columns.str.strip()

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    # Parse dates; dayfirst=True supports the supplied DD-MM-YYYY data.
    data["Order Date"] = pd.to_datetime(
        data["Order Date"], dayfirst=True, errors="coerce"
    )
    data["Ship Date"] = pd.to_datetime(
        data["Ship Date"], dayfirst=True, errors="coerce"
    )

    # Convert financial fields to numeric safely.
    for col in ["Sales", "Gross Profit"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["Shipping Lead Time"] = (
        data["Ship Date"] - data["Order Date"]
    ).dt.days

    data["Factory"] = data["Product Name"].map(FACTORY_MAPPING)

    # Avoid string concatenation errors when geography/factory is missing.
    data["Regional Route"] = (
        data["Factory"].astype("string")
        + " → "
        + data["Region"].astype("string")
    )
    data["State Route"] = (
        data["Factory"].astype("string")
        + " → "
        + data["State/Province"].astype("string")
    )

    invalid_date_mask = data["Order Date"].isna() | data["Ship Date"].isna()
    negative_lead_mask = data["Shipping Lead Time"] < 0
    unmapped_factory_mask = data["Factory"].isna()

    # Only valid, non-negative lead times are used in delivery-time metrics.
    data["Valid Lead Time"] = data["Shipping Lead Time"].where(
        data["Shipping Lead Time"].notna()
        & (data["Shipping Lead Time"] >= 0)
    )

    quality = {
        "rows": len(data),
        "unique_orders": data["Order ID"].nunique(),
        "invalid_date_rows": int(invalid_date_mask.sum()),
        "negative_lead_rows": int(negative_lead_mask.sum()),
        "unmapped_product_rows": int(unmapped_factory_mask.sum()),
        "missing_sales_rows": int(data["Sales"].isna().sum()),
        "missing_profit_rows": int(data["Gross Profit"].isna().sum()),
    }
    return data, quality


def shipment_level(frame, keys):
    """
    One record per shipment event at the selected grain.
    Grouping columns are kept from the group index and are not aggregated
    a second time. Lead time is recalculated from the aggregated dates.
    """
    valid = frame.dropna(subset=keys).copy()

    aggregations = {
        "Order_Date": ("Order Date", "min"),
        "Ship_Date": ("Ship Date", "max"),
    }

    # Do not create an aggregated output column if that information is
    # already present as a grouping column. This prevents reset_index()
    # from trying to insert duplicate columns such as Factory or Region.
    if "Ship Mode" not in keys:
        aggregations["Ship_Mode"] = ("Ship Mode", "first")
    if "Region" not in keys:
        aggregations["Region"] = ("Region", "first")
    if "State/Province" not in keys:
        aggregations["State"] = ("State/Province", "first")
    if "Factory" not in keys:
        aggregations["Factory"] = ("Factory", "first")

    result = (
        valid.groupby(keys, dropna=False)
        .agg(**aggregations)
        .reset_index()
    )

    # Add standard helper aliases when the corresponding source column
    # was itself part of the group keys. The group key already exists,
    # so create only the differently named alias (never duplicate a key).
    if "State/Province" in result.columns and "State" not in result.columns:
        result["State"] = result["State/Province"]
    if "Ship Mode" in result.columns and "Ship_Mode" not in result.columns:
        result["Ship_Mode"] = result["Ship Mode"]

    result["Shipping_Lead_Time"] = (
        result["Ship_Date"] - result["Order_Date"]
    ).dt.days

    return result


def financial_summary(frame, group_col):
    """Financial totals always use original product-level rows."""
    return (
        frame.groupby(group_col, dropna=False)
        .agg(
            Total_Sales=("Sales", "sum"),
            Total_Gross_Profit=("Gross Profit", "sum")
        )
        .reset_index()
    )


def add_margin(frame):
    frame = frame.copy()
    frame["Gross_Profit_Margin"] = (
        frame["Total_Gross_Profit"]
        .div(frame["Total_Sales"].replace(0, pd.NA))
        .mul(100)
    )
    return frame


def route_summary(frame, route_col, group_cols, min_shipments=1):
    """Combine route shipment/lead-time metrics with product-line finances."""
    events = shipment_level(frame, group_cols)

    # Rebuild the route label on the deduplicated shipment-event table.
    if route_col == "State Route":
        events[route_col] = (
            events["Factory"].astype("string")
            + " → "
            + events["State"].astype("string")
        )
    elif route_col == "Regional Route":
        events[route_col] = (
            events["Factory"].astype("string")
            + " → "
            + events["Region"].astype("string")
        )
    else:
        raise ValueError(f"Unsupported route column: {route_col}")

    lead = (
        events.groupby(route_col, dropna=False)
        .agg(
            Total_Shipments=("Order ID", "nunique"),
            Average_Lead_Time=("Shipping_Lead_Time", "mean"),
            Median_Lead_Time=("Shipping_Lead_Time", "median"),
            Minimum_Lead_Time=("Shipping_Lead_Time", "min"),
            Maximum_Lead_Time=("Shipping_Lead_Time", "max"),
            Lead_Time_Variability=("Shipping_Lead_Time", "std")
        )
        .reset_index()
    )

    money = financial_summary(frame, route_col)
    output = lead.merge(money, on=route_col, how="left")
    output = add_margin(output)
    return output[output["Total_Shipments"] >= min_shipments].copy()


# -------------------------- Load data --------------------------

st.sidebar.title("Data")
uploaded_file = st.sidebar.file_uploader("Upload Nassau Candy CSV", type=["csv"])

if uploaded_file is not None:
    try:
        raw = read_uploaded_file(uploaded_file.getvalue(), uploaded_file.name)
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        st.stop()
else:
    default_path = r"C:\Users\Dell\Downloads\Nassau Candy Distributor.csv"
    try:
        raw = read_local_file(default_path)
        st.sidebar.caption("Using the default CSV file on this computer.")
    except Exception:
        st.info(
            "Upload your Nassau Candy Distributor CSV using the sidebar "
            "to start the dashboard."
        )
        st.stop()

try:
    df, quality = prepare_data(raw)
except Exception as exc:
    st.error(str(exc))
    st.stop()

# -------------------------- Sidebar filters --------------------------

st.sidebar.divider()
st.sidebar.subheader("Dashboard Filters")

valid_order_dates = df["Order Date"].dropna()
if not valid_order_dates.empty:
    min_date = valid_order_dates.min().date()
    max_date = valid_order_dates.max().date()
    selected_dates = st.sidebar.date_input(
        "Order date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
else:
    selected_dates = None

regions_all = sorted(df["Region"].dropna().astype(str).unique().tolist())
regions = st.sidebar.multiselect(
    "Region",
    options=regions_all,
    default=regions_all
)

states_all = sorted(df["State/Province"].dropna().astype(str).unique().tolist())
states = st.sidebar.multiselect(
    "State / Province",
    options=states_all,
    default=states_all
)

modes_all = sorted(df["Ship Mode"].dropna().astype(str).unique().tolist())
ship_modes = st.sidebar.multiselect(
    "Ship Mode",
    options=modes_all,
    default=modes_all
)

factories_all = sorted(df["Factory"].dropna().astype(str).unique().tolist())
factories = st.sidebar.multiselect(
    "Factory",
    options=factories_all,
    default=factories_all
)

filtered_df = df[
    df["Region"].astype(str).isin(regions)
    & df["State/Province"].astype(str).isin(states)
    & df["Ship Mode"].astype(str).isin(ship_modes)
    & df["Factory"].astype(str).isin(factories)
].copy()

if selected_dates and len(selected_dates) == 2:
    start_date, end_date = selected_dates
    filtered_df = filtered_df[
        filtered_df["Order Date"].dt.date.between(start_date, end_date)
    ]

if filtered_df.empty:
    st.warning("No records match the selected filters. Change the filters.")
    st.stop()

# -------------------------- Build correct aggregation levels --------------------------

# Overall order KPI: one record per Order ID, not one product row.
# min Order Date / max Ship Date handles orders represented on multiple rows.
order_events = shipment_level(filtered_df, ["Order ID"])

# Route-level shipment event: one order on one factory-to-state route.
state_events = shipment_level(
    filtered_df, ["Order ID", "Factory", "State/Province"]
)
regional_events = shipment_level(
    filtered_df, ["Order ID", "Factory", "Region"]
)

# Financial KPIs use every filtered product-level row (no drop_duplicates).
total_sales = filtered_df["Sales"].sum()
total_profit = filtered_df["Gross Profit"].sum()
profit_margin = (
    total_profit / total_sales * 100 if total_sales else 0
)

total_orders = filtered_df["Order ID"].nunique()
avg_lead = order_events["Shipping_Lead_Time"].mean()
median_lead = order_events["Shipping_Lead_Time"].median()

# -------------------------- Dashboard header --------------------------

st.title("🍬 Nassau Candy Distributor")
st.subheader("Shipping Route Efficiency Analysis")
st.caption(
    "Interactive analysis of shipment volume, recorded lead time, "
    "factory-to-customer routes, regions and shipping modes."
)

# -------------------------- Data quality --------------------------

with st.expander("Data quality checks", expanded=False):
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Rows", f"{quality['rows']:,}")
    q2.metric("Unique orders", f"{quality['unique_orders']:,}")
    q3.metric("Invalid date rows", f"{quality['invalid_date_rows']:,}")
    q4.metric("Negative lead-time rows", f"{quality['negative_lead_rows']:,}")

    st.write(
        f"Unmapped product rows: **{quality['unmapped_product_rows']:,}**"
    )
    st.write(
        f"Rows with missing Sales: **{quality['missing_sales_rows']:,}**"
    )
    st.write(
        f"Rows with missing Gross Profit: **{quality['missing_profit_rows']:,}**"
    )

# -------------------------- KPI cards --------------------------

st.header("Project Overview")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Orders", f"{total_orders:,}")
k2.metric(
    "Average Recorded Lead Time",
    f"{avg_lead:,.2f} days" if pd.notna(avg_lead) else "N/A"
)
k3.metric(
    "Median Recorded Lead Time",
    f"{median_lead:,.2f} days" if pd.notna(median_lead) else "N/A"
)
k4.metric("Total Sales", f"{total_sales:,.2f}")
k5.metric("Gross Profit Margin", f"{profit_margin:.2f}%")

k6, k7, k8 = st.columns(3)
k6.metric("Total Gross Profit", f"{total_profit:,.2f}")
k7.metric(
    "Factory-to-State Routes",
    f"{filtered_df[['Factory', 'State/Province']].dropna().drop_duplicates().shape[0]:,}"
)
k8.metric("Factories", f"{filtered_df['Factory'].nunique():,}")

st.caption(
    "Order KPIs count unique Order IDs. Route shipment counts use unique "
    "Order ID + Factory + destination combinations. Sales and Gross Profit "
    "are summed from all product-level rows."
)
st.divider()

# -------------------------- Regional analysis --------------------------

st.header("1. Regional Analysis")

region_events = shipment_level(filtered_df, ["Order ID", "Region"])
region_lead = (
    region_events.groupby("Region")
    .agg(
        Total_Shipments=("Order ID", "nunique"),
        Average_Lead_Time=("Shipping_Lead_Time", "mean")
    )
    .reset_index()
)
region_finance = financial_summary(filtered_df, "Region")
region_data = add_margin(
    region_lead.merge(region_finance, on="Region", how="left")
)

a, b = st.columns(2)
with a:
    fig = px.bar(
        region_data, x="Region", y="Total_Shipments",
        title="Orders by Region", text_auto=True
    )
    st.plotly_chart(fig, use_container_width=True)
with b:
    fig = px.bar(
        region_data, x="Region", y="Total_Sales",
        title="Sales by Region", text_auto=".2s"
    )
    st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    region_data.round(2), use_container_width=True, hide_index=True
)

# -------------------------- State analysis --------------------------

st.header("2. State Analysis")

state_events_by_state = shipment_level(filtered_df, ["Order ID", "State/Province"])
state_data = (
    state_events_by_state.groupby("State")
    .agg(
        Total_Shipments=("Order ID", "nunique"),
        Average_Lead_Time=("Shipping_Lead_Time", "mean")
    )
    .reset_index()
)

a, b = st.columns(2)
with a:
    fig = px.bar(
        state_data.nlargest(10, "Total_Shipments"),
        x="Total_Shipments", y="State", orientation="h",
        title="Top 10 States by Shipment Count", text_auto=True
    )
    st.plotly_chart(fig, use_container_width=True)
with b:
    slow_states = state_data.dropna(subset=["Average_Lead_Time"]).nlargest(
        10, "Average_Lead_Time"
    )
    fig = px.bar(
        slow_states, x="Average_Lead_Time", y="State",
        orientation="h", title="10 States with Highest Average Lead Time",
        text_auto=".1f"
    )
    st.plotly_chart(fig, use_container_width=True)


# -------------------------- Geographic shipping map --------------------------

st.header("3. Geographic Shipping Map")
st.caption(
    "State shading shows average recorded lead time. Validate the source dates "
    "before interpreting these values as actual delivery durations."
)

map_events = shipment_level(filtered_df, ["Order ID", "State/Province"])
map_states = (
    map_events.groupby("State", dropna=False)
    .agg(
        Total_Shipments=("Order ID", "nunique"),
        Average_Lead_Time=("Shipping_Lead_Time", "mean")
    )
    .reset_index()
)
map_states["State_Code"] = map_states["State"].astype(str).str.strip().map(US_STATE_CODES)
map_states = map_states.dropna(subset=["State_Code", "Average_Lead_Time"])

if not map_states.empty:
    map_metric = st.selectbox(
        "Geographic map metric",
        ["Average_Lead_Time", "Total_Shipments"],
        format_func=lambda x: "Average lead time (days)" if x == "Average_Lead_Time" else "Shipment count"
    )
    map_fig = px.choropleth(
        map_states,
        locations="State_Code",
        locationmode="USA-states",
        color=map_metric,
        scope="usa",
        hover_name="State",
        hover_data=["Total_Shipments", "Average_Lead_Time"],
        color_continuous_scale="RdYlGn_r" if map_metric == "Average_Lead_Time" else "Blues",
        title="US Shipping Efficiency Heatmap" if map_metric == "Average_Lead_Time" else "US Shipment Volume"
    )
    st.plotly_chart(map_fig, use_container_width=True)
else:
    st.warning("No full US state names matched the map lookup. Check the State/Province values.")

# -------------------------- Factory-to-state route analysis --------------------------

st.header("4. Factory-to-State Route Analysis")

state_route = route_summary(
    filtered_df,
    route_col="State Route",
    group_cols=["Order ID", "Factory", "State/Province"],
    min_shipments=1
)

st.subheader("Busiest 10 State Routes")
st.dataframe(
    state_route.sort_values("Total_Shipments", ascending=False).head(10).round(2),
    use_container_width=True,
    hide_index=True
)

min_route_shipments = st.slider(
    "Minimum shipments for reliable route comparison",
    min_value=1, max_value=30, value=10
)
reliable_routes = state_route[
    state_route["Total_Shipments"] >= min_route_shipments
].copy()

left, right = st.columns(2)
with left:
    st.subheader("Fastest Reliable Routes")
    st.dataframe(
        reliable_routes.nsmallest(10, "Average_Lead_Time").round(2),
        use_container_width=True, hide_index=True
    )
with right:
    st.subheader("Slowest Reliable Routes")
    st.dataframe(
        reliable_routes.nlargest(10, "Average_Lead_Time").round(2),
        use_container_width=True, hide_index=True
    )

if not reliable_routes.empty:
    max_avg = reliable_routes["Average_Lead_Time"].max()

if max_avg > 0:
    reliable_routes["Route_Efficiency_Score"] = (
        100 * (
            1 - reliable_routes["Average_Lead_Time"] / max_avg
        )
    )
else:
    reliable_routes["Route_Efficiency_Score"] = 100


# Top 10 Efficient Routes
st.subheader("Top 10 Efficient Routes")

st.dataframe(
    reliable_routes.sort_values(
        "Route_Efficiency_Score",
        ascending=False
    ).head(10).round(2),
    use_container_width=True,
    hide_index=True
)


# Bottom 10 Efficient Routes
st.subheader("Bottom 10 Efficient Routes")

st.dataframe(
    reliable_routes.sort_values(
        "Route_Efficiency_Score",
        ascending=True
    ).head(10).round(2),
    use_container_width=True,
    hide_index=True
)

route_leaderboard = reliable_routes.sort_values(
    "Route_Efficiency_Score",
    ascending=False
)

st.download_button(
    "Download route leaderboard (CSV)",
    data=route_leaderboard.to_csv(index=False).encode("utf-8"),
    file_name="nassau_route_leaderboard.csv",
    mime="text/csv"
)


# -------------------------- Geographic bottleneck analysis --------------------------

st.header("5. Geographic Bottleneck Analysis")

st.subheader("Interactive Lead Time Threshold")

lead_time_threshold = st.slider(
    "Select Maximum Acceptable Lead Time (Days)",
    min_value=0,
    max_value=10,
    value=5,
    step=1
)

st.write(
    f"Selected Lead Time Threshold: {lead_time_threshold} days"
)

# Identify routes exceeding the selected threshold

delayed_routes = state_route[
    state_route["Average_Lead_Time"] > lead_time_threshold
].copy()

normal_routes = state_route[
    state_route["Average_Lead_Time"] <= lead_time_threshold
].copy()

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Routes Within Threshold",
        len(normal_routes)
    )

with col2:
    st.metric(
        "Routes Exceeding Threshold",
        len(delayed_routes)
    )

st.subheader("Routes Exceeding Lead Time Threshold")

if not delayed_routes.empty:

    st.dataframe(
        delayed_routes.sort_values(
            "Average_Lead_Time",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

else:
    st.success("No routes exceed the selected lead time threshold.")

if not delayed_routes.empty:

    fig = px.bar(
        delayed_routes,
        x="State Route",
        y="Average_Lead_Time",
        color="Average_Lead_Time",
        title="Routes Exceeding Lead Time Threshold",
        hover_data=["Total_Shipments"]
    )

    fig.add_hline(
        y=lead_time_threshold,
        line_dash="dash",
        annotation_text="Selected Threshold"
    )

    st.plotly_chart(fig, use_container_width=True)   
     


st.subheader("Interactive Route Bottleneck Visualization")
st.caption("The upper-right area highlights routes with both higher shipment volume and longer recorded lead time.")
scatter_data = state_route.dropna(subset=["Total_Shipments", "Average_Lead_Time"]).copy()
if not scatter_data.empty:
    bottleneck_fig = px.scatter(
        scatter_data,
        x="Total_Shipments",
        y="Average_Lead_Time",
        size="Total_Shipments",
        color="Average_Lead_Time",
        hover_name="State Route",
        hover_data=["Total_Sales", "Total_Gross_Profit"],
        title="Shipment Volume vs Average Lead Time",
        labels={"Total_Shipments": "Shipment count", "Average_Lead_Time": "Average lead time (days)"},
        color_continuous_scale="YlOrRd"
    )
    bottleneck_fig.add_hline(
        y=lead_time_threshold,
        line_dash="dash",
        annotation_text="Selected lead-time threshold"
    )
    st.plotly_chart(bottleneck_fig, use_container_width=True)

if not state_route.empty:
    volume_cutoff = state_route["Total_Shipments"].median()
    lead_cutoff = state_route["Average_Lead_Time"].median()

    bottlenecks = state_route[
        (state_route["Total_Shipments"] >= volume_cutoff)
        & (state_route["Average_Lead_Time"] >= lead_cutoff)
    ].copy()

    st.write(
        f"High-volume threshold: **{volume_cutoff:.0f} shipments** | "
        f"High lead-time threshold: **{lead_cutoff:.2f} days**"
    )
    st.dataframe(
        bottlenecks.sort_values(
            ["Total_Shipments", "Average_Lead_Time"],
            ascending=[False, False]
        ).round(2),
        use_container_width=True, hide_index=True
    )
else:
    st.info("No route records are available for bottleneck analysis.")

# -------------------------- Regional route analysis --------------------------

st.header("6. Factory-to-Region Route Analysis")

regional_route = route_summary(
    filtered_df,
    route_col="Regional Route",
    group_cols=["Order ID", "Factory", "Region"],
    min_shipments=1
)

a, b = st.columns(2)
with a:
    st.subheader("Regional Routes by Shipment Volume")
    st.dataframe(
        regional_route.sort_values(
            "Total_Shipments", ascending=False
        ).head(10).round(2),
        use_container_width=True, hide_index=True
    )
with b:
    st.subheader("Regional Routes by Average Lead Time")
    st.dataframe(
        regional_route.sort_values(
            "Average_Lead_Time", ascending=False
        ).head(10).round(2),
        use_container_width=True, hide_index=True
    )


# REGIONAL BOTTLENECK ANALYSIS

regional_volume_cutoff = regional_route["Total_Shipments"].median()

regional_lead_cutoff = regional_route["Average_Lead_Time"].median()

regional_bottlenecks = regional_route[
    (regional_route["Total_Shipments"] >= regional_volume_cutoff)
    & (regional_route["Average_Lead_Time"] >= regional_lead_cutoff)
].copy()

st.subheader("High-Volume Regional Bottlenecks")

st.dataframe(
    regional_bottlenecks.sort_values(
        "Average_Lead_Time",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)    

#--------------------------------------------Delay Frequency Analysis---------------------------------------------

delay_data = shipment_level(
    filtered_df,
    ["Order ID", "Factory", "State/Province"]
)

delay_data["Delayed"] = (
    delay_data["Shipping_Lead_Time"] > lead_time_threshold
)

total_shipments = len(delay_data)

delayed_shipments = int(delay_data["Delayed"].sum())

delay_frequency = (
    delayed_shipments / total_shipments * 100
    if total_shipments > 0 else 0
)

st.subheader("Delay Frequency Analysis")

d1, d2, d3 = st.columns(3)

d1.metric("Total Shipments", f"{total_shipments:,}")
d2.metric("Delayed Shipments", f"{delayed_shipments:,}")
d3.metric("Delay Frequency", f"{delay_frequency:.2f}%")


# Route-wise Delay Frequency Analysis

route_delay = (
    delay_data.groupby(["Factory", "State/Province"])
    .agg(
        Total_Shipments=("Delayed", "count"),
        Delayed_Shipments=("Delayed", "sum")
    )
    .reset_index()
)

route_delay["Delay_Frequency"] = (
    route_delay["Delayed_Shipments"]
    / route_delay["Total_Shipments"] * 100
)

route_delay["Factory-to-State Route"] = (
    route_delay["Factory"].astype(str)
    + " → "
    + route_delay["State/Province"].astype(str)
)

st.subheader("Route-Wise Delay Frequency")

st.dataframe(
    route_delay.sort_values(
        "Delay_Frequency",
        ascending=False
    ).round(2),
    use_container_width=True,
    hide_index=True
)


# -------------------------- Ship mode analysis --------------------------

st.header("7. Ship Mode Analysis")

mode_events = shipment_level(filtered_df, ["Order ID"])
mode_lead = (
    mode_events.groupby("Ship_Mode")
    .agg(
        Total_Shipments=("Order ID", "nunique"),
        Average_Lead_Time=("Shipping_Lead_Time", "mean"),
        Median_Lead_Time=("Shipping_Lead_Time", "median"),
        Minimum_Lead_Time=("Shipping_Lead_Time", "min"),
        Maximum_Lead_Time=("Shipping_Lead_Time", "max"),
        Lead_Time_Variability=("Shipping_Lead_Time", "std")
    )
    .reset_index()
    .rename(columns={"Ship_Mode": "Ship Mode"})
)
mode_finance = financial_summary(filtered_df, "Ship Mode")
ship_mode_data = add_margin(
    mode_lead.merge(mode_finance, on="Ship Mode", how="left")
)

a, b = st.columns(2)
with a:
    fig = px.bar(
        ship_mode_data, x="Ship Mode", y="Total_Shipments",
        title="Orders by Ship Mode", text_auto=True
    )
    st.plotly_chart(fig, use_container_width=True)
with b:
    fig = px.bar(
        ship_mode_data, x="Ship Mode", y="Average_Lead_Time",
        title="Average Recorded Lead Time by Ship Mode", text_auto=".1f"
    )
    st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    ship_mode_data.round(2), use_container_width=True, hide_index=True
)

# Standard vs Expedited comparison

mode_comparison = shipment_level(
    filtered_df,
    ["Order ID", "Ship Mode"]
)

mode_comparison["Shipping_Category"] = (
    mode_comparison["Ship_Mode"].map({
        "Standard Class": "Standard",
        "First Class": "Expedited",
        "Second Class": "Expedited",
        "Same Day": "Expedited"
    })
)

comparison_data = (
    mode_comparison.groupby("Shipping_Category")
    .agg(
        Total_Shipments=("Order ID", "nunique"),
        Average_Lead_Time=("Shipping_Lead_Time", "mean"),
        Lead_Time_Variability=("Shipping_Lead_Time", "std")
    )
    .reset_index()
)

st.subheader("Standard vs Expedited Shipping Comparison")

st.dataframe(
    comparison_data.round(2),
    use_container_width=True,
    hide_index=True
)

fig = px.bar(
    comparison_data,
    x="Shipping_Category",
    y="Average_Lead_Time",
    title="Standard vs Expedited Average Lead Time",
    text_auto=".2f"
)

st.plotly_chart(fig, use_container_width=True)



# -------------------------- Route drill-down --------------------------

st.header("8. Route Drill-Down")

route_options = sorted(state_route["State Route"].dropna().unique().tolist())
if route_options:
    selected_route = st.selectbox("Select a factory-to-state route", route_options)
    selected_route_rows = state_route[
        state_route["State Route"] == selected_route
    ]
    st.dataframe(
        selected_route_rows.round(2),
        use_container_width=True,
        hide_index=True
    )

    # Product-line detail is shown separately; it is not deduplicated.
    detail = filtered_df[filtered_df["State Route"] == selected_route]
    product_detail = (
        detail.groupby("Product Name")
        .agg(
            Product_Rows=("Order ID", "size"),
            Unique_Orders=("Order ID", "nunique"),
            Total_Sales=("Sales", "sum"),
            Total_Gross_Profit=("Gross Profit", "sum")
        )
        .reset_index()
    )
    st.caption("Product-level financial detail for the selected route.")
    st.dataframe(
        product_detail.round(2),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No factory-to-state routes are available for the current filters.")


st.subheader("Order-Level Shipment Timeline")
timeline_events = order_events.dropna(subset=["Order_Date", "Ship_Date"]).copy()
timeline_orders = timeline_events.sort_values("Order_Date", ascending=False)["Order ID"].astype(str).unique().tolist()
if timeline_orders:
    selected_order = st.selectbox("Select an Order ID", timeline_orders, key="order_timeline_selector")
    order_rows = filtered_df[filtered_df["Order ID"].astype(str) == selected_order].copy()
    order_timeline = shipment_level(order_rows, ["Order ID"])
    if not order_timeline.empty:
        event = order_timeline.iloc[0]
        st.metric(
            "Recorded order lead time",
            f"{event['Shipping_Lead_Time']} days" if pd.notna(event["Shipping_Lead_Time"]) else "N/A"
        )
        if pd.notna(event["Order_Date"]) and pd.notna(event["Ship_Date"]):
            timeline_fig = px.timeline(
                pd.DataFrame({
                    "Milestone": ["Order placed to shipped"],
                    "Start": [event["Order_Date"]],
                    "Finish": [event["Ship_Date"]],
                    "Order ID": [selected_order]
                }),
                x_start="Start", x_end="Finish", y="Milestone",
                hover_data=["Order ID"], title=f"Shipment Timeline — Order {selected_order}"
            )
            timeline_fig.update_yaxes(autorange="reversed")
            st.plotly_chart(timeline_fig, use_container_width=True)
        st.dataframe(
            order_rows[["Order ID", "Order Date", "Ship Date", "Ship Mode", "Region",
                        "State/Province", "Factory", "Product Name", "Sales", "Gross Profit"]],
            use_container_width=True, hide_index=True
        )
else:
    st.info("No orders with valid dates are available for the timeline.")

# -------------------------- Reconciliation checks --------------------------

st.header("9. Financial Reconciliation")

col_a, col_b = st.columns(2)
with col_a:
    st.metric("Filtered product-row Sales", f"{filtered_df['Sales'].sum():,.2f}")
    st.metric("Regional totals Sales", f"{region_data['Total_Sales'].sum():,.2f}")
    st.metric("Ship-mode totals Sales", f"{ship_mode_data['Total_Sales'].sum():,.2f}")
with col_b:
    st.metric(
        "Filtered product-row Gross Profit",
        f"{filtered_df['Gross Profit'].sum():,.2f}"
    )
    st.metric(
        "Regional totals Gross Profit",
        f"{region_data['Total_Gross_Profit'].sum():,.2f}"
    )
    st.metric(
        "Ship-mode totals Gross Profit",
        f"{ship_mode_data['Total_Gross_Profit'].sum():,.2f}"
    )

sales_ok = (
    abs(region_data["Total_Sales"].sum() - filtered_df["Sales"].sum()) < 0.01
    and abs(ship_mode_data["Total_Sales"].sum() - filtered_df["Sales"].sum()) < 0.01
)
profit_ok = (
    abs(region_data["Total_Gross_Profit"].sum() - filtered_df["Gross Profit"].sum()) < 0.01
    and abs(ship_mode_data["Total_Gross_Profit"].sum() - filtered_df["Gross Profit"].sum()) < 0.01
)

if sales_ok and profit_ok:
    st.success("Financial totals reconcile across the filtered dataset, regions and ship modes.")
else:
    st.error(
        "Financial totals do not reconcile. Check missing Region/Ship Mode values "
        "or records excluded by the current filters."
    )

# -------------------------- Interpretation Warning --------------------------

st.warning(
    "Interpretation Note: Order Date and Ship Date have been modified "
    "using simulated dates for 2025 to generate lead times of 0, 3, 5, "
    "and 10 days. Original Ship Mode values have been retained without "
    "modification. Therefore, lead-time and Ship Mode comparisons are "
    "illustrative and should not be interpreted as actual historical "
    "shipping performance of Nassau Candy Distributor."
)

st.success("Dashboard analysis completed.")