import streamlit as st
import plotly.graph_objects as go

from src.inventory import generate_inventory_recommendation
from src.forecasting import sales_df, generate_forecast


# Page configuration

st.set_page_config(
    page_title="Demand Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("Retail Demand Forecasting")
st.write(
    "Machine Learning based demand forecasting "
    "using XGBoost."
)


# Forecast configuration

st.sidebar.header("Forecast Configuration")

store_options = sorted(
    sales_df["store_nbr"].unique()
)

selected_store = st.sidebar.selectbox(
    "Select Store",
    store_options
)

family_options = sorted(
    sales_df["family"].unique()
)

selected_family = st.sidebar.selectbox(
    "Select Product Family",
    family_options
)

forecast_horizon = st.sidebar.selectbox(
    "Forecast Horizon",
    [7, 14, 30]
)


# Inventory parameters

st.sidebar.subheader("Inventory Parameters")

current_inventory = st.sidebar.number_input(
    "Current inventory (units)",
    min_value=0,
    value=500,
    step=1
)

lead_time = st.sidebar.number_input(
    "Lead time (days)",
    min_value=1,
    max_value=forecast_horizon,
    value=5,
    step=1
)

service_level = st.sidebar.selectbox(
    "Service level (%)",
    options=[90, 95, 97.5, 99],
    index=1
)

ordering_cost = st.sidebar.number_input(
    "Ordering cost ($/order)",
    min_value=0.01,
    value=50.0,
    step=5.0
)

holding_cost = st.sidebar.number_input(
    "Annual holding cost ($/unit)",
    min_value=0.01,
    value=2.0,
    step=0.5
)

generate_button = st.sidebar.button(
    "Generate Forecast",
    type="primary"
)


# Generate forecast

if generate_button:

    with st.spinner("Generating demand forecast..."):

        forecast_df = generate_forecast(
            store_nbr=selected_store,
            family=selected_family,
            horizon=forecast_horizon
        )

    st.success("Forecast generated successfully!")

    # Forecast results

    st.subheader("Forecast Results")

    total_demand = forecast_df["predicted_sales"].sum()
    average_demand = forecast_df["predicted_sales"].mean()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Forecast Horizon",
        f"{forecast_horizon} Days"
    )

    col2.metric(
        "Total Forecast Demand",
        f"{total_demand:,.2f}"
    )

    col3.metric(
        "Average Daily Demand",
        f"{average_demand:,.2f}"
    )

    # Display forecast table

    display_df = forecast_df.copy()

    display_df["date"] = display_df["date"].dt.strftime(
        "%d-%m-%Y"
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # Historical demand chart

    historical_df = sales_df[
        (sales_df["store_nbr"] == selected_store) &
        (sales_df["family"] == selected_family)
    ].copy()

    historical_df = historical_df.sort_values(
        "date"
    ).tail(90)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=historical_df["date"],
            y=historical_df["sales"],
            name="Historical Sales",
            mode="lines"
        )
    )

    fig.update_layout(
        title="Historical Demand",
        xaxis_title="Date",
        yaxis_title="Sales",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Future demand forecast chart

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["predicted_sales"],
            name="Forecasted Demand",
            mode="lines+markers"
        )
    )

    fig.update_layout(
        title="Future Demand Forecast",
        xaxis_title="Date",
        yaxis_title="Predicted Sales",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Inventory optimization calculations

    inventory_results = generate_inventory_recommendation(
        forecast=forecast_df["predicted_sales"],
        historical_sales=historical_df["sales"],
        current_inventory=current_inventory,
        lead_time=lead_time,
        service_level=service_level,
        ordering_cost=ordering_cost,
        holding_cost=holding_cost
    )

    # Display inventory optimization results

    st.subheader("Inventory Optimization")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Daily Demand",
        f"{inventory_results['average_demand']:.2f}"
    )

    col2.metric(
        "Safety Stock",
        f"{inventory_results['safety_stock']:,} units"
    )

    col3.metric(
        "Reorder Point",
        f"{inventory_results['reorder_point']:,} units"
    )

    col4, col5 = st.columns(2)

    col4.metric(
        "Economic Order Quantity",
        f"{inventory_results['eoq']:,} units"
    )

    col5.metric(
        "Recommended Order Quantity",
        f"{inventory_results['order_quantity']:,} units"
    )

    # Reorder recommendation

    if inventory_results["reorder_required"]:

        st.warning(
            f"Reorder recommended. Current inventory is at or below "
            f"the reorder point. Place an order for "
            f"{inventory_results['order_quantity']:,} units."
        )

    else:

        st.success(
            "No immediate reorder required. Current inventory "
            "is above the reorder point."
        )