import math

import pandas as pd


SERVICE_LEVEL_Z = {
    90: 1.282,
    95: 1.645,
    97.5: 1.960,
    99: 2.326
}

def calculate_average_demand(forecast: pd.Series) -> float:
    return float(forecast.mean())

def calculate_safety_stock(
    demand_std: float,
    lead_time: int,
    service_level: float
) -> float:

    z_score = SERVICE_LEVEL_Z[service_level]

    return z_score * demand_std * math.sqrt(lead_time)

def calculate_reorder_point(
    average_demand: float,
    lead_time: int,
    safety_stock: float
) -> float:

    return average_demand * lead_time + safety_stock

def calculate_eoq(
    average_demand: float,
    ordering_cost: float,
    holding_cost: float
) -> float:

    if holding_cost <= 0:
        raise ValueError("Holding cost must be greater than zero.")

    annual_demand = average_demand * 365

    return math.sqrt(
        (2 * annual_demand * ordering_cost) / holding_cost
    )


def calculate_replenishment_quantity(
    current_inventory: int,
    reorder_point: float,
    eoq: float
) -> int:

    if current_inventory <= reorder_point:
        return math.ceil(eoq)

    return 0


def generate_inventory_recommendation(
    forecast: pd.Series,
    historical_sales: pd.Series,
    current_inventory: int,
    lead_time: int,
    service_level: float,
    ordering_cost: float,
    holding_cost: float
) -> dict:

    if forecast.empty or historical_sales.empty:
        raise ValueError("Forecast and historical sales are required.")

    if lead_time < 1 or lead_time > len(forecast):
        raise ValueError("Lead time must be within the forecast horizon.")

    if current_inventory < 0 or ordering_cost <= 0 or holding_cost <= 0:
        raise ValueError("Invalid inventory or cost inputs.")

    average_demand = calculate_average_demand(forecast)

    demand_std = float(historical_sales.std(ddof=1))

    if pd.isna(demand_std):
        raise ValueError("At least two historical sales observations are required.")

    safety_stock = calculate_safety_stock(
        demand_std, lead_time, service_level
    )

    reorder_point = calculate_reorder_point(
        average_demand, lead_time, safety_stock
    )

    eoq = calculate_eoq(
        average_demand, ordering_cost, holding_cost
    )

    order_quantity = calculate_replenishment_quantity(
        current_inventory, reorder_point, eoq
    )

    return {
        "average_demand": average_demand,
        "safety_stock": math.ceil(safety_stock),
        "reorder_point": math.ceil(reorder_point),
        "eoq": math.ceil(eoq),
        "order_quantity": order_quantity,
        "reorder_required": current_inventory <= reorder_point
    }