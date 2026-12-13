import io
import math
from typing import Dict, Tuple, Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pulp
import streamlit as st

# ============================================================
# Integrated Supply Chain Optimization Decision Support System
# Multi-period MILP: procurement, production, inventory,
# distribution, backorders, setup decisions and carbon cap.
# ============================================================

st.set_page_config(
    page_title="Integrated Supply Chain Optimizer",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------- DEFAULT DATA --------------------

SUPPLIERS = ["S1", "S2"]
PLANTS = ["P1", "P2"]
DCS = ["DC1", "DC2"]
PRODUCTS = ["A", "B", "C"]
MATERIALS = ["R1", "R2"]
CUSTOMERS = ["Market1", "Market2", "Market3"]
MONTHS = [1, 2, 3]

BOM_DEFAULT = pd.DataFrame(
    [
        ["A", "R1", 2.0], ["A", "R2", 1.0],
        ["B", "R1", 1.0], ["B", "R2", 2.0],
        ["C", "R1", 2.0], ["C", "R2", 2.0],
    ],
    columns=["Product", "Material", "Units_per_product"],
)

DEMAND_DEFAULT = pd.DataFrame(
    [
        [c, k, t, q]
        for c, rows in {
            "Market1": {"A": [65, 70, 75], "B": [45, 50, 55], "C": [30, 35, 40]},
            "Market2": {"A": [50, 55, 60], "B": [55, 60, 65], "C": [35, 40, 45]},
            "Market3": {"A": [40, 45, 50], "B": [35, 40, 45], "C": [50, 55, 60]},
        }.items()
        for k, values in rows.items()
        for t, q in enumerate(values, start=1)
    ],
    columns=["Customer", "Product", "Month", "Demand"],
)

PURCHASE_DEFAULT = pd.DataFrame(
    [
        ["S1", "R1", 8.0, 450], ["S1", "R2", 10.0, 450],
        ["S2", "R1", 9.0, 500], ["S2", "R2", 8.0, 500],
    ],
    columns=["Supplier", "Material", "Unit_cost", "Monthly_capacity"],
)

PLANT_DEFAULT = pd.DataFrame(
    [
        ["P1", 500, 200], ["P2", 450, 200]
    ],
    columns=["Plant", "Monthly_hours_capacity", "Finished_goods_storage"],
)

PRODUCT_DEFAULT = pd.DataFrame(
    [
        ["A", 2.0, 35.0, 300.0, 0.8],
        ["B", 1.5, 28.0, 250.0, 0.6],
        ["C", 2.5, 45.0, 350.0, 1.0],
    ],
    columns=["Product", "Hours_per_unit", "Production_cost", "Setup_cost", "Production_emission"],
)

LANE_DEFAULT = pd.DataFrame(
    [
        ["P1", "DC1", 4.0, 300, 0.15],
        ["P1", "DC2", 7.0, 300, 0.15],
        ["P2", "DC1", 6.0, 300, 0.15],
        ["P2", "DC2", 3.0, 300, 0.15],
    ],
    columns=["Origin", "Destination", "Unit_cost", "Monthly_capacity", "Emission_per_unit"],
)

CUSTOMER_LANE_DEFAULT = pd.DataFrame(
    [
        [w, c, cost, 250, 0.10]
        for w, costs in {
            "DC1": {"Market1": 3, "Market2": 5, "Market3": 8},
            "DC2": {"Market1": 7, "Market2": 4, "Market3": 3},
        }.items()
        for c, cost in costs.items()
    ],
    columns=["Origin", "Destination", "Unit_cost", "Monthly_capacity", "Emission_per_unit"],
)

DC_DEFAULT = pd.DataFrame(
    [["DC1", 350], ["DC2", 350]],
    columns=["DC", "Storage_capacity"],
)

MATERIAL_EMISSIONS_DEFAULT = pd.DataFrame(
    [["R1", 0.30], ["R2", 0.40]],
    columns=["Material", "Emission_per_unit"],
)


def init_state():
    defaults = {
        "demand_df": DEMAND_DEFAULT.copy(),
        "purchase_df": PURCHASE_DEFAULT.copy(),
        "plant_df": PLANT_DEFAULT.copy(),
        "product_df": PRODUCT_DEFAULT.copy(),
        "bom_df": BOM_DEFAULT.copy(),
        "lane_df": LANE_DEFAULT.copy(),
        "customer_lane_df": CUSTOMER_LANE_DEFAULT.copy(),
        "dc_df": DC_DEFAULT.copy(),
        "material_emissions_df": MATERIAL_EMISSIONS_DEFAULT.copy(),
        "last_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# --------------------------- HELPERS -------------------------

def money(x: float) -> str:
    return f"{x:,.2f}"


def validate_inputs(data: Dict[str, pd.DataFrame]) -> list:
    errors = []
    required = {
        "demand_df": {"Customer", "Product", "Month", "Demand"},
        "purchase_df": {"Supplier", "Material", "Unit_cost", "Monthly_capacity"},
        "plant_df": {"Plant", "Monthly_hours_capacity", "Finished_goods_storage"},
        "product_df": {"Product", "Hours_per_unit", "Production_cost", "Setup_cost", "Production_emission"},
        "bom_df": {"Product", "Material", "Units_per_product"},
        "lane_df": {"Origin", "Destination", "Unit_cost", "Monthly_capacity", "Emission_per_unit"},
        "customer_lane_df": {"Origin", "Destination", "Unit_cost", "Monthly_capacity", "Emission_per_unit"},
        "dc_df": {"DC", "Storage_capacity"},
        "material_emissions_df": {"Material", "Emission_per_unit"},
    }
    for name, cols in required.items():
        df = data[name]
        missing = cols - set(df.columns)
        if missing:
            errors.append(f"{name}: missing columns {sorted(missing)}")
        elif df.empty:
            errors.append(f"{name}: table is empty")

    if errors:
        return errors

    numeric_cols = {
        "demand_df": ["Month", "Demand"],
        "purchase_df": ["Unit_cost", "Monthly_capacity"],
        "plant_df": ["Monthly_hours_capacity", "Finished_goods_storage"],
        "product_df": ["Hours_per_unit", "Production_cost", "Setup_cost", "Production_emission"],
        "bom_df": ["Units_per_product"],
        "lane_df": ["Unit_cost", "Monthly_capacity", "Emission_per_unit"],
        "customer_lane_df": ["Unit_cost", "Monthly_capacity", "Emission_per_unit"],
        "dc_df": ["Storage_capacity"],
        "material_emissions_df": ["Emission_per_unit"],
    }
    for name, cols in numeric_cols.items():
        for col in cols:
            try:
                vals = pd.to_numeric(data[name][col], errors="raise")
                if vals.isna().any() or (vals < 0).any():
                    errors.append(f"{name}.{col}: values must be nonnegative numbers")
            except Exception:
                errors.append(f"{name}.{col}: contains non-numeric values")

    if not errors:
        months = set(pd.to_numeric(data["demand_df"]["Month"]).astype(int))
        if months != set(MONTHS):
            errors.append("Demand table must contain months 1, 2 and 3.")
        if data["demand_df"].duplicated(["Customer", "Product", "Month"]).any():
            errors.append("Demand table has duplicate Customer/Product/Month rows.")
        if data["bom_df"].duplicated(["Product", "Material"]).any():
            errors.append("BOM table has duplicate Product/Material rows.")
    return errors


def make_variable_dict(name, dimensions, low_bound=0, up_bound=None, category=pulp.LpContinuous):
    """Create nested PuLP variables without relying on LpVariable.dicts().

    This helper is compatible with PuLP installations where the convenience
    class method ``LpVariable.dicts`` is unavailable.
    """
    dimensions = tuple(dimensions)

    def build(level, path):
        result = {}
        for key in dimensions[level]:
            current_path = path + (key,)
            if level == len(dimensions) - 1:
                suffix = "_".join(str(part) for part in current_path)
                safe_suffix = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in suffix)
                # Pass bounds and category positionally for compatibility
                # with PuLP-compatible builds whose constructor parameter
                # names differ from the canonical lowBound/upBound/cat names.
                result[key] = pulp.LpVariable(
                    f"{name}_{safe_suffix}",
                    low_bound,
                    up_bound,
                    category,
                )
            else:
                result[key] = build(level + 1, current_path)
        return result

    if not dimensions:
        return {}
    return build(0, ())


def solve_supply_chain(data: Dict[str, pd.DataFrame], carbon_limit: float,
                       raw_holding: float, plant_holding: float,
                       dc_holding: float, backorder_penalty: float,
                       terminal_backorder_penalty: float,
                       require_zero_final_backlog: bool,
                       solver_time: int, mip_gap: float) -> Dict[str, Any]:
    # Convert editable tables to lookup dictionaries.
    demand_df = data["demand_df"].copy()
    purchase_df = data["purchase_df"].copy()
    plant_df = data["plant_df"].copy()
    product_df = data["product_df"].copy()
    bom_df = data["bom_df"].copy()
    lane_df = data["lane_df"].copy()
    cust_lane_df = data["customer_lane_df"].copy()
    dc_df = data["dc_df"].copy()
    mat_em_df = data["material_emissions_df"].copy()

    S = sorted(purchase_df["Supplier"].astype(str).unique().tolist())
    P = sorted(plant_df["Plant"].astype(str).unique().tolist())
    W = sorted(dc_df["DC"].astype(str).unique().tolist())
    K = sorted(product_df["Product"].astype(str).unique().tolist())
    R = sorted(purchase_df["Material"].astype(str).unique().tolist())
    C = sorted(demand_df["Customer"].astype(str).unique().tolist())
    T = MONTHS

    # Check network consistency.
    if set(bom_df["Product"]) != set(K):
        raise ValueError("BOM products must match the product table.")
    if set(bom_df["Material"]) - set(R):
        raise ValueError("BOM contains a material not listed in supplier procurement data.")
    if set(demand_df["Product"]) - set(K):
        raise ValueError("Demand table contains an unknown product.")
    if set(lane_df["Origin"]) - set(P) or set(lane_df["Destination"]) - set(W):
        raise ValueError("Plant-to-DC lanes contain an unknown plant or DC.")
    if set(cust_lane_df["Origin"]) - set(W) or set(cust_lane_df["Destination"]) - set(C):
        raise ValueError("DC-to-customer lanes contain an unknown DC or customer.")

    # Lookup dictionaries.
    buy_cost = {(r.Supplier, r.Material): float(r.Unit_cost) for r in purchase_df.itertuples()}
    supplier_cap = {(r.Supplier, r.Material): float(r.Monthly_capacity) for r in purchase_df.itertuples()}
    plant_hours = {r.Plant: float(r.Monthly_hours_capacity) for r in plant_df.itertuples()}
    plant_storage = {r.Plant: float(r.Finished_goods_storage) for r in plant_df.itertuples()}
    hours = {r.Product: float(r.Hours_per_unit) for r in product_df.itertuples()}
    prod_cost = {r.Product: float(r.Production_cost) for r in product_df.itertuples()}
    setup_cost = {r.Product: float(r.Setup_cost) for r in product_df.itertuples()}
    prod_emission = {r.Product: float(r.Production_emission) for r in product_df.itertuples()}
    bom = {(r.Product, r.Material): float(r.Units_per_product) for r in bom_df.itertuples()}
    raw_emission = {r.Material: float(r.Emission_per_unit) for r in mat_em_df.itertuples()}
    dc_storage = {r.DC: float(r.Storage_capacity) for r in dc_df.itertuples()}
    p_lanes = {(r.Origin, r.Destination): (float(r.Unit_cost), float(r.Monthly_capacity), float(r.Emission_per_unit))
               for r in lane_df.itertuples()}
    c_lanes = {(r.Origin, r.Destination): (float(r.Unit_cost), float(r.Monthly_capacity), float(r.Emission_per_unit))
               for r in cust_lane_df.itertuples()}
    dem = {(r.Customer, r.Product, int(r.Month)): float(r.Demand) for r in demand_df.itertuples()}

    p_arcs = list(p_lanes.keys())
    c_arcs = list(c_lanes.keys())

    model = pulp.LpProblem("Integrated_Multi_Period_Supply_Chain", pulp.LpMinimize)

    # Decision variables.
    Q = make_variable_dict("Purchase", (S, P, R, T), low_bound=0)
    raw_inv = make_variable_dict("RawInv", (P, R, T), low_bound=0)
    X = make_variable_dict("Production", (P, K, T), low_bound=0)
    Y = make_variable_dict("Setup", (P, K, T), category=pulp.LpBinary)
    F = make_variable_dict("PlantToDC", (p_arcs, K, T), low_bound=0)
    G = make_variable_dict("DCToCustomer", (c_arcs, K, T), low_bound=0)
    plant_inv = make_variable_dict("PlantFGInv", (P, K, T), low_bound=0)
    dc_inv = make_variable_dict("DCInv", (W, K, T), low_bound=0)
    backlog = make_variable_dict("Backlog", (C, K, T), low_bound=0)

    # Objective cost components.
    procurement_cost = pulp.lpSum(
        buy_cost[s, r] * Q[s][p][r][t]
        for s in S for p in P for r in R for t in T
        if (s, r) in buy_cost
    )
    manufacturing_cost = pulp.lpSum(
        prod_cost[k] * X[p][k][t] for p in P for k in K for t in T
    )
    setup_total = pulp.lpSum(
        setup_cost[k] * Y[p][k][t] for p in P for k in K for t in T
    )
    plant_dc_transport = pulp.lpSum(
        p_lanes[a][0] * F[a][k][t] for a in p_arcs for k in K for t in T
    )
    dc_customer_transport = pulp.lpSum(
        c_lanes[a][0] * G[a][k][t] for a in c_arcs for k in K for t in T
    )
    inventory_cost = (
        raw_holding * pulp.lpSum(raw_inv[p][r][t] for p in P for r in R for t in T)
        + plant_holding * pulp.lpSum(plant_inv[p][k][t] for p in P for k in K for t in T)
        + dc_holding * pulp.lpSum(dc_inv[w][k][t] for w in W for k in K for t in T)
    )
    backlog_cost = backorder_penalty * pulp.lpSum(
        backlog[c][k][t] for c in C for k in K for t in T
    )
    terminal_cost = terminal_backorder_penalty * pulp.lpSum(
        backlog[c][k][T[-1]] for c in C for k in K
    )

    model += (
        procurement_cost + manufacturing_cost + setup_total
        + plant_dc_transport + dc_customer_transport
        + inventory_cost + backlog_cost + terminal_cost
    )

    # Supplier capacity and procurement eligibility.
    for s in S:
        for r in R:
            for t in T:
                if (s, r) in supplier_cap:
                    model += pulp.lpSum(Q[s][p][r][t] for p in P) <= supplier_cap[s, r]
                else:
                    for p in P:
                        model += Q[s][p][r][t] == 0

    # Raw material inventory balance, initial stock = 0.
    for p in P:
        for r in R:
            for t in T:
                prev = raw_inv[p][r][t - 1] if t > 1 else 0
                consumption = pulp.lpSum(
                    bom.get((k, r), 0.0) * X[p][k][t] for k in K
                )
                model += raw_inv[p][r][t] == prev + pulp.lpSum(
                    Q[s][p][r][t] for s in S
                ) - consumption

    # Production capacity and setup linking.
    for p in P:
        for t in T:
            model += pulp.lpSum(hours[k] * X[p][k][t] for k in K) <= plant_hours[p]
        for k in K:
            for t in T:
                big_m = plant_hours[p] / hours[k]
                model += X[p][k][t] <= big_m * Y[p][k][t]

    # Plant finished-goods balance and storage.
    for p in P:
        for k in K:
            for t in T:
                prev = plant_inv[p][k][t - 1] if t > 1 else 0
                outbound = pulp.lpSum(F[(p, w)][k][t] for w in W if (p, w) in p_lanes)
                model += plant_inv[p][k][t] == prev + X[p][k][t] - outbound
        for t in T:
            model += pulp.lpSum(plant_inv[p][k][t] for k in K) <= plant_storage[p]

    # Plant-to-DC lane capacities.
    for (p, w), (_, cap, _) in p_lanes.items():
        for t in T:
            model += pulp.lpSum(F[(p, w)][k][t] for k in K) <= cap

    # DC inventory balance and storage.
    for w in W:
        for k in K:
            for t in T:
                prev = dc_inv[w][k][t - 1] if t > 1 else 0
                inbound = pulp.lpSum(F[(p, w)][k][t] for p in P if (p, w) in p_lanes)
                outbound = pulp.lpSum(G[(w, c)][k][t] for c in C if (w, c) in c_lanes)
                model += dc_inv[w][k][t] == prev + inbound - outbound
        for t in T:
            model += pulp.lpSum(dc_inv[w][k][t] for k in K) <= dc_storage[w]

    # DC-to-customer lane capacities.
    for (w, c), (_, cap, _) in c_lanes.items():
        for t in T:
            model += pulp.lpSum(G[(w, c)][k][t] for k in K) <= cap

    # Customer backlog balance.
    for c in C:
        for k in K:
            for t in T:
                prev = backlog[c][k][t - 1] if t > 1 else 0
                served = pulp.lpSum(G[(w, c)][k][t] for w in W if (w, c) in c_lanes)
                model += backlog[c][k][t] == prev + dem.get((c, k, t), 0.0) - served
            if require_zero_final_backlog:
                model += backlog[c][k][T[-1]] == 0

    # Carbon emissions: purchased raw materials, production and both transport legs.
    emissions_expr = (
        pulp.lpSum(
            raw_emission[r] * Q[s][p][r][t]
            for s in S for p in P for r in R for t in T
            if r in raw_emission and (s, r) in buy_cost
        )
        + pulp.lpSum(prod_emission[k] * X[p][k][t] for p in P for k in K for t in T)
        + pulp.lpSum(p_lanes[a][2] * F[a][k][t] for a in p_arcs for k in K for t in T)
        + pulp.lpSum(c_lanes[a][2] * G[a][k][t] for a in c_arcs for k in K for t in T)
    )
    model += emissions_expr <= carbon_limit

    # Solve with a time limit and relative MIP gap.
    solver = pulp.PULP_CBC_CMD(
        msg=False,
        timeLimit=int(solver_time),
        gapRel=float(mip_gap),
    )
    model.solve(solver)
    status = pulp.LpStatus.get(model.status, str(model.status))

    if status not in ("Optimal", "Integer Feasible"):
        return {"status": status, "message": "No feasible solution was returned. Relax constraints or increase capacities."}

    def v(x):
        z = pulp.value(x)
        return float(z) if z is not None else 0.0

    def records(vars_, dimensions, names, value_name):
        rows = []
        for idx in dimensions:
            var = vars_
            for key in idx:
                var = var[key]
            amount = v(var)
            if abs(amount) > 1e-6:
                row = {n: key for n, key in zip(names, idx)}
                row[value_name] = amount
                rows.append(row)
        return pd.DataFrame(rows)

    purchase_rows = []
    for s in S:
        for p in P:
            for r in R:
                for t in T:
                    qty = v(Q[s][p][r][t])
                    if qty > 1e-6:
                        purchase_rows.append({"Supplier": s, "Plant": p, "Material": r, "Month": t, "Quantity": qty,
                                              "Unit cost": buy_cost.get((s, r), 0),
                                              "Extended cost": qty * buy_cost.get((s, r), 0)})

    production_rows = []
    for p in P:
        for k in K:
            for t in T:
                qty = v(X[p][k][t])
                production_rows.append({
                    "Plant": p, "Product": k, "Month": t,
                    "Production": qty, "Setup activated": int(round(v(Y[p][k][t]))),
                    "Hours used": qty * hours[k],
                })

    pship_rows = []
    for (p, w) in p_arcs:
        for k in K:
            for t in T:
                qty = v(F[(p, w)][k][t])
                if qty > 1e-6:
                    pship_rows.append({"From": p, "To": w, "Product": k, "Month": t, "Quantity": qty,
                                       "Unit cost": p_lanes[(p, w)][0], "Extended cost": qty*p_lanes[(p, w)][0]})

    cship_rows = []
    for (w, c) in c_arcs:
        for k in K:
            for t in T:
                qty = v(G[(w, c)][k][t])
                if qty > 1e-6:
                    cship_rows.append({"From": w, "To": c, "Product": k, "Month": t, "Quantity": qty,
                                       "Unit cost": c_lanes[(w, c)][0], "Extended cost": qty*c_lanes[(w, c)][0]})

    inventory_rows = []
    for p in P:
        for r in R:
            for t in T:
                inventory_rows.append({"Location": p, "Inventory type": "Raw material", "Item": r,
                                       "Month": t, "Ending inventory": v(raw_inv[p][r][t])})
        for k in K:
            for t in T:
                inventory_rows.append({"Location": p, "Inventory type": "Plant finished goods", "Item": k,
                                       "Month": t, "Ending inventory": v(plant_inv[p][k][t])})
    for w in W:
        for k in K:
            for t in T:
                inventory_rows.append({"Location": w, "Inventory type": "DC finished goods", "Item": k,
                                       "Month": t, "Ending inventory": v(dc_inv[w][k][t])})

    backlog_rows = []
    for c in C:
        for k in K:
            for t in T:
                b = v(backlog[c][k][t])
                backlog_rows.append({"Customer": c, "Product": k, "Month": t, "Ending backlog": b})

    cost_values = {
        "Raw material procurement": v(procurement_cost),
        "Manufacturing": v(manufacturing_cost),
        "Production setup": v(setup_total),
        "Plant-to-DC transportation": v(plant_dc_transport),
        "DC-to-customer transportation": v(dc_customer_transport),
        "Inventory holding": v(inventory_cost),
        "Backorder penalty": v(backlog_cost),
        "Terminal backlog penalty": v(terminal_cost),
    }

    total_emissions = v(emissions_expr)
    total_demand = sum(dem.values())
    final_backlog = sum(v(backlog[c][k][T[-1]]) for c in C for k in K)
    total_served = total_demand - final_backlog

    return {
        "status": status,
        "objective": v(model.objective),
        "emissions": total_emissions,
        "carbon_limit": carbon_limit,
        "total_demand": total_demand,
        "total_served_net": total_served,
        "final_backlog": final_backlog,
        "service_ratio_net": (total_served / total_demand * 100) if total_demand else 100,
        "costs": pd.DataFrame([{"Cost component": k, "Cost": val} for k, val in cost_values.items()]),
        "procurement": pd.DataFrame(purchase_rows),
        "production": pd.DataFrame(production_rows),
        "plant_shipments": pd.DataFrame(pship_rows),
        "customer_shipments": pd.DataFrame(cship_rows),
        "inventory": pd.DataFrame(inventory_rows),
        "backorders": pd.DataFrame(backlog_rows),
        "solver_status": status,
    }


# ---------------------------- HEADER -------------------------

st.title("🏭 Integrated Supply Chain Optimization")
st.markdown(
    "A configurable, multi-period **mixed-integer linear programming (MILP)** "
    "decision-support application for procurement, production, inventory, "
    "distribution, customer backlogs and carbon emissions."
)

with st.expander("Model scope and assumptions", expanded=False):
    st.markdown(
        """
        - Three-month deterministic planning horizon; all initial inventories and backlogs are zero.
        - Procurement and production are available in the same month (no lead-time delay).
        - Plant and DC inventory balances are end-of-month balances.
        - Unmet demand is carried forward as backlog; backlog is penalized each month.
        - The optional terminal service constraint requires zero backlog at the end of Month 3.
        - Production setup is charged whenever a plant-product-month production binary is activated.
        - Carbon emissions cover purchased raw materials, production, and both transportation legs.
        - The model is a cost-minimizing MILP; it does not currently include supplier selection binaries,
          fixed facility opening costs, perishability, or stochastic demand.
        """
    )

# ------------------------- SIDEBAR ---------------------------

st.sidebar.header("⚙️ Scenario controls")
st.sidebar.caption("Adjust model assumptions, then click Solve.")

carbon_limit = st.sidebar.number_input(
    "Carbon emission ceiling",
    min_value=100.0, max_value=1000000.0, value=5000.0, step=250.0
)
raw_holding = st.sidebar.number_input("Raw material holding cost / unit / month",
                                      min_value=0.0, value=1.0, step=0.25)
plant_holding = st.sidebar.number_input("Plant finished-goods holding cost / unit / month",
                                        min_value=0.0, value=2.0, step=0.25)
dc_holding = st.sidebar.number_input("DC holding cost / unit / month",
                                     min_value=0.0, value=2.5, step=0.25)
backorder_penalty = st.sidebar.number_input("Backorder penalty / unit / month",
                                            min_value=0.0, value=100.0, step=5.0)
terminal_backorder_penalty = st.sidebar.number_input("Additional terminal backlog penalty / unit",
                                                      min_value=0.0, value=150.0, step=10.0)
require_zero_final_backlog = st.sidebar.checkbox("Require all demand fulfilled by end of Month 3", value=False)
solver_time = st.sidebar.slider("Solver time limit (seconds)", 5, 300, 60, 5)
mip_gap = st.sidebar.select_slider("MIP optimality gap", options=[0.0, 0.001, 0.005, 0.01, 0.02, 0.05],
                                   value=0.01, format_func=lambda x: f"{x:.1%}")

# ----------------------- INPUT DATA TABS ---------------------

st.subheader("1. Scenario input data")
st.caption("Edit the tables directly. Changes are used in the next optimization run.")

input_tabs = st.tabs([
    "Demand", "Suppliers & materials", "Plants & products", "BOM",
    "Plant → DC lanes", "DC → customer lanes", "DC capacity", "Emissions"
])

with input_tabs[0]:
    st.session_state["demand_df"] = st.data_editor(
        st.session_state["demand_df"], key="demand_editor", use_container_width=True,
        num_rows="dynamic", column_config={
            "Month": st.column_config.NumberColumn(min_value=1, max_value=3, step=1),
            "Demand": st.column_config.NumberColumn(min_value=0.0, step=1.0),
        }
    )
with input_tabs[1]:
    st.session_state["purchase_df"] = st.data_editor(
        st.session_state["purchase_df"], key="purchase_editor", use_container_width=True,
        num_rows="dynamic", column_config={
            "Unit_cost": st.column_config.NumberColumn(min_value=0.0),
            "Monthly_capacity": st.column_config.NumberColumn(min_value=0.0),
        }
    )
with input_tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Plant capacity and storage**")
        st.session_state["plant_df"] = st.data_editor(
            st.session_state["plant_df"], key="plant_editor", use_container_width=True,
            num_rows="dynamic"
        )
    with c2:
        st.markdown("**Product production parameters**")
        st.session_state["product_df"] = st.data_editor(
            st.session_state["product_df"], key="product_editor", use_container_width=True,
            num_rows="dynamic"
        )
with input_tabs[3]:
    st.session_state["bom_df"] = st.data_editor(
        st.session_state["bom_df"], key="bom_editor", use_container_width=True,
        num_rows="dynamic"
    )
with input_tabs[4]:
    st.session_state["lane_df"] = st.data_editor(
        st.session_state["lane_df"], key="lane_editor", use_container_width=True,
        num_rows="dynamic"
    )
with input_tabs[5]:
    st.session_state["customer_lane_df"] = st.data_editor(
        st.session_state["customer_lane_df"], key="customer_lane_editor", use_container_width=True,
        num_rows="dynamic"
    )
with input_tabs[6]:
    st.session_state["dc_df"] = st.data_editor(
        st.session_state["dc_df"], key="dc_editor", use_container_width=True,
        num_rows="dynamic"
    )
with input_tabs[7]:
    st.session_state["material_emissions_df"] = st.data_editor(
        st.session_state["material_emissions_df"], key="material_emissions_editor",
        use_container_width=True, num_rows="dynamic"
    )

input_data = {
    "demand_df": st.session_state["demand_df"],
    "purchase_df": st.session_state["purchase_df"],
    "plant_df": st.session_state["plant_df"],
    "product_df": st.session_state["product_df"],
    "bom_df": st.session_state["bom_df"],
    "lane_df": st.session_state["lane_df"],
    "customer_lane_df": st.session_state["customer_lane_df"],
    "dc_df": st.session_state["dc_df"],
    "material_emissions_df": st.session_state["material_emissions_df"],
}

# ------------------------ SOLVE BUTTON -----------------------

left, right = st.columns([1, 3])
with left:
    solve_clicked = st.button("🚀 Solve optimization", type="primary", use_container_width=True)
with right:
    st.caption("The model is rebuilt from the current editable input tables each time you solve.")

if solve_clicked:
    errors = validate_inputs(input_data)
    if errors:
        for err in errors:
            st.error(err)
    else:
        try:
            with st.spinner("Building and solving the MILP model..."):
                result = solve_supply_chain(
                    input_data, carbon_limit, raw_holding, plant_holding,
                    dc_holding, backorder_penalty, terminal_backorder_penalty,
                    require_zero_final_backlog, solver_time, mip_gap
                )
            st.session_state["last_result"] = result
        except Exception as exc:
            st.session_state["last_result"] = None
            st.error(f"Could not build the model: {exc}")

# ------------------------- RESULTS ---------------------------

result = st.session_state.get("last_result")

if result:
    st.divider()
    st.subheader("2. Optimization results")

    if result["status"] not in ("Optimal", "Integer Feasible"):
        st.error(f"Solver status: {result['status']}. {result.get('message', '')}")
        st.info("Check input consistency, relax the carbon ceiling, increase capacities, or allow terminal backlog.")
    else:
        st.success(f"Solution returned by CBC solver: {result['status']}")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Minimum total cost", f"{money(result['objective'])}")
        k2.metric("Carbon emissions", f"{money(result['emissions'])}",
                  f"{result['emissions'] - carbon_limit:,.1f} vs cap")
        k3.metric("Final backlog", f"{money(result['final_backlog'])} units")
        k4.metric("Net horizon service", f"{result['service_ratio_net']:.1f}%")

        if result["emissions"] > result["carbon_limit"] + 1e-5:
            st.warning("Reported emissions exceed the cap; inspect solver status and numerical tolerance.")
        else:
            st.progress(min(1.0, result["emissions"] / result["carbon_limit"]),
                        text=f"Carbon cap utilization: {result['emissions'] / result['carbon_limit']:.1%}")

        tabs = st.tabs([
            "Executive dashboard", "Procurement", "Production", "Distribution",
            "Inventory", "Customer service", "All data & exports"
        ])

        with tabs[0]:
            a, b = st.columns(2)
            with a:
                st.markdown("**Cost composition**")
                cost_df = result["costs"].query("Cost > 0")
                if not cost_df.empty:
                    fig = px.pie(cost_df, names="Cost component", values="Cost", hole=0.45)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No positive cost components.")
            with b:
                st.markdown("**Monthly production by product**")
                pvt = result["production"].groupby(["Month", "Product"], as_index=False)["Production"].sum()
                fig = px.bar(pvt, x="Month", y="Production", color="Product", barmode="group")
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("**Cost summary**")
            st.dataframe(result["costs"].style.format({"Cost": "{:,.2f}"}), use_container_width=True)
            st.markdown("**Key operational indicators**")
            st.write({
                "Total demand over horizon": round(result["total_demand"], 2),
                "Net fulfilled demand (total demand less final backlog)": round(result["total_served_net"], 2),
                "Final outstanding backlog": round(result["final_backlog"], 2),
                "Carbon cap utilization": f"{result['emissions'] / result['carbon_limit']:.1%}",
            })

        with tabs[1]:
            st.markdown("**Optimal raw material procurement plan**")
            if result["procurement"].empty:
                st.info("No procurement recorded.")
            else:
                st.dataframe(result["procurement"].style.format({
                    "Quantity": "{:,.2f}", "Unit cost": "{:,.2f}", "Extended cost": "{:,.2f}"
                }), use_container_width=True)
                chart = result["procurement"].groupby(["Month", "Supplier", "Material"], as_index=False)["Quantity"].sum()
                st.plotly_chart(px.bar(chart, x="Month", y="Quantity", color="Supplier",
                                       facet_col="Material", barmode="group"),
                                use_container_width=True)

        with tabs[2]:
            st.markdown("**Production plan by plant, product and month**")
            st.dataframe(result["production"].style.format({
                "Production": "{:,.2f}", "Hours used": "{:,.2f}"
            }), use_container_width=True)
            chart = result["production"].groupby(["Month", "Plant"], as_index=False)["Hours used"].sum()
            st.plotly_chart(px.bar(chart, x="Month", y="Hours used", color="Plant", barmode="group"),
                            use_container_width=True)
            setup_count = int(result["production"]["Setup activated"].sum())
            st.metric("Number of activated plant-product-month setups", setup_count)

        with tabs[3]:
            st.markdown("**Plant-to-DC shipments**")
            st.dataframe(result["plant_shipments"], use_container_width=True)
            st.markdown("**DC-to-customer shipments**")
            st.dataframe(result["customer_shipments"], use_container_width=True)
            if not result["plant_shipments"].empty:
                chart = result["plant_shipments"].groupby(["From", "To"], as_index=False)["Quantity"].sum()
                st.plotly_chart(px.bar(chart, x="From", y="Quantity", color="To",
                                       title="Total plant-to-DC flows over the horizon"),
                                use_container_width=True)
            if not result["customer_shipments"].empty:
                chart = result["customer_shipments"].groupby(["From", "To"], as_index=False)["Quantity"].sum()
                st.plotly_chart(px.bar(chart, x="From", y="Quantity", color="To",
                                       title="Total DC-to-customer flows over the horizon"),
                                use_container_width=True)

        with tabs[4]:
            st.markdown("**Ending inventory at each location**")
            st.dataframe(result["inventory"].style.format({"Ending inventory": "{:,.2f}"}),
                         use_container_width=True)
            inv_chart = result["inventory"].groupby(["Month", "Inventory type"], as_index=False)["Ending inventory"].sum()
            st.plotly_chart(px.line(inv_chart, x="Month", y="Ending inventory",
                                    color="Inventory type", markers=True),
                            use_container_width=True)

        with tabs[5]:
            st.markdown("**Outstanding customer backlog at each month-end**")
            st.dataframe(result["backorders"].style.format({"Ending backlog": "{:,.2f}"}),
                         use_container_width=True)
            bo_chart = result["backorders"].groupby(["Month", "Customer"], as_index=False)["Ending backlog"].sum()
            st.plotly_chart(px.line(bo_chart, x="Month", y="Ending backlog",
                                    color="Customer", markers=True),
                            use_container_width=True)
            if result["final_backlog"] > 1e-5:
                st.warning("Some demand remains outstanding at the end of the horizon. Increase capacity, relax constraints, or enable the zero-final-backlog requirement.")
            else:
                st.success("All demand is fulfilled by the end of the planning horizon.")

        with tabs[6]:
            tables = {
                "Cost summary": result["costs"],
                "Procurement": result["procurement"],
                "Production": result["production"],
                "Plant-to-DC shipments": result["plant_shipments"],
                "DC-to-customer shipments": result["customer_shipments"],
                "Inventory": result["inventory"],
                "Backorders": result["backorders"],
            }
            for title, df in tables.items():
                with st.expander(title):
                    st.dataframe(df, use_container_width=True)

            # Multi-sheet Excel export.
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                for sheet, df in tables.items():
                    safe_sheet = sheet[:31]
                    df.to_excel(writer, sheet_name=safe_sheet, index=False)
            st.download_button(
                "⬇️ Download complete results (Excel)",
                data=excel_buffer.getvalue(),
                file_name="supply_chain_optimization_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

            # Combined CSV ZIP export.
            import zipfile
            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
                for sheet, df in tables.items():
                    zf.writestr(f"{sheet.lower().replace(' ', '_')}.csv", df.to_csv(index=False))
            st.download_button(
                "⬇️ Download all result tables (ZIP of CSV files)",
                data=zip_buffer.getvalue(),
                file_name="supply_chain_optimization_csvs.zip",
                mime="application/zip",
                use_container_width=True,
            )

else:
    st.info("Edit the input tables if required, configure the scenario, and click **Solve optimization**.")

# -------------------------- FOOTER ---------------------------

st.divider()
st.caption(
    "Operations Research Decision Support System | PuLP + CBC + Streamlit | "
    "Illustrative data; validate business assumptions before operational use."
)
