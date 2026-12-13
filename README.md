# Integrated Supply Chain Optimization – Streamlit Application

A configurable, multi-period **Mixed-Integer Linear Programming (MILP)** decision-support application for integrated supply chain planning. The application uses **Streamlit** for its interactive interface, **PuLP/CBC** for optimization, **Pandas** for tabular data handling, and **Plotly** for interactive visualizations.

 **Important:** The included datasets are illustrative. Validate data, business rules, units, and model assumptions before using the results for operational decisions.

## 1. Overview

The application optimizes a three-month supply chain network comprising:

- Raw-material suppliers
- Manufacturing plants
- Distribution centres (DCs)
- Customer markets
- Multiple products and raw materials

It jointly determines procurement, production, inventory, inter-facility shipments, customer deliveries, and backlogs while minimizing total modeled cost and respecting operational capacities and a carbon-emissions ceiling.

### Main capabilities

1. Edit demand by customer, product, and month.
2. Edit supplier procurement costs and monthly material capacities.
3. Edit plant production-hour capacities and finished-goods storage limits.
4. Edit product processing hours, manufacturing costs, setup costs, and production emissions.
5. Edit the bill of materials (BOM).
6. Edit plant-to-DC and DC-to-customer transport lanes, costs, capacities, and emissions.
7. Edit DC storage capacities and raw-material emissions.
8. Set inventory holding costs, backlog penalties, carbon ceiling, solver time limit, and MIP gap.
9. Solve the MILP and inspect procurement, production, shipment, inventory, backlog, cost, and emissions results.
10. Export results to a multi-sheet Excel workbook or a ZIP archive of CSV files.

## 2. Network and planning scope

The default illustrative network contains:

| Element | Default count |
|---|---:|
| Suppliers | 2 |
| Manufacturing plants | 2 |
| Distribution centres | 2 |
| Products | 3 |
| Raw materials | 2 |
| Customer markets | 3 |
| Planning periods | 3 months |

Default products are A, B, and C; raw materials are R1 and R2; periods are Month 1, Month 2, and Month 3.

The physical flow is:

`Suppliers → Manufacturing plants → Distribution centres → Customer markets`

Raw materials are purchased from suppliers and allocated to plants. Plants consume materials to manufacture products. Finished goods move from plants to DCs, then from DCs to customers. Inventory can be carried between months at plants and DCs, and unmet demand is carried as customer backlog.

## 3. Mathematical formulation

### 3.1 Sets

- \(s \in S\): suppliers
- \(p \in P\): manufacturing plants
- \(w \in W\): distribution centres
- \(k \in K\): products
- \(r \in R\): raw materials
- \(c \in C\): customers
- \(t \in T=\{1,2,3\}\): planning months

### 3.2 Decision variables

| Variable | Meaning |
|---|---|
| \(Q_{s,p,r,t}\) | Quantity of raw material \(r\) purchased from supplier \(s\) and sent to plant \(p\) in month \(t\) |
| \(R_{p,r,t}\) | Ending raw-material inventory at plant \(p\) |
| \(X_{p,k,t}\) | Product \(k\) produced at plant \(p\) |
| \(Y_{p,k,t}\) | Binary variable: 1 if plant \(p\) activates production of product \(k\) in month \(t\) |
| \(F_{p,w,k,t}\) | Shipment of product \(k\) from plant \(p\) to DC \(w\) |
| \(G_{w,c,k,t}\) | Shipment of product \(k\) from DC \(w\) to customer \(c\) |
| \(I_{p,k,t}\) | Ending finished-goods inventory at plant \(p\) |
| \(D_{w,k,t}\) | Ending finished-goods inventory at DC \(w\) |
| \(B_{c,k,t}\) | Ending customer backlog for product \(k\) at customer \(c\) |

All quantity variables are nonnegative. Setup variables are binary.

### 3.3 Objective

The model minimizes the sum of:

\[
\begin{aligned}
\min Z ={}&
C_{\text{procurement}}+
C_{\text{manufacturing}}+
C_{\text{setup}}\\
&+C_{\text{plant-DC transport}}+
C_{\text{DC-customer transport}}\\
&+C_{\text{inventory holding}}+
C_{\text{backlog}}+
C_{\text{terminal backlog}}
\end{aligned}
\]

The application calculates these cost components separately and presents them in the dashboard.

### 3.4 Main constraints

**Supplier capacity**

\[
\sum_{p \in P} Q_{s,p,r,t}
\leq SupplyCap_{s,r}
\]

**Raw-material balance**

\[
R_{p,r,t}=R_{p,r,t-1}
+\sum_s Q_{s,p,r,t}
-\sum_k BOM_{k,r}X_{p,k,t}
\]

Initial raw-material inventory is zero.

**Plant production capacity**

\[
\sum_k Hours_k X_{p,k,t}
\leq PlantHoursCap_p
\]

**Production setup linking**

\[
X_{p,k,t}\leq
\frac{PlantHoursCap_p}{Hours_k}Y_{p,k,t}
\]

This ensures positive production requires the corresponding binary setup variable to be active.

**Plant finished-goods balance**

\[
I_{p,k,t}=I_{p,k,t-1}+X_{p,k,t}
-\sum_w F_{p,w,k,t}
\]

**Plant storage capacity**

\[
\sum_k I_{p,k,t}\leq PlantStorage_p
\]

**Plant-to-DC lane capacity**

\[
\sum_k F_{p,w,k,t}\leq LaneCap_{p,w}
\]

**DC inventory balance**

\[
D_{w,k,t}=D_{w,k,t-1}
+\sum_p F_{p,w,k,t}
-\sum_c G_{w,c,k,t}
\]

**DC storage capacity**

\[
\sum_k D_{w,k,t}\leq DCStorage_w
\]

**DC-to-customer lane capacity**

\[
\sum_k G_{w,c,k,t}\leq LaneCap_{w,c}
\]

**Customer backlog balance**

\[
B_{c,k,t}=B_{c,k,t-1}+Demand_{c,k,t}
-\sum_w G_{w,c,k,t}
\]

Backlog is carried forward from one month to the next. An optional setting forces all final-month backlog to zero.

**Carbon-emissions ceiling**

\[
\begin{aligned}
&\sum_{s,p,r,t} RawEmission_r Q_{s,p,r,t}\\
+&\sum_{p,k,t} ProductionEmission_k X_{p,k,t}\\
+&\sum_{p,w,k,t} LaneEmission_{p,w}F_{p,w,k,t}\\
+&\sum_{w,c,k,t} LaneEmission_{w,c}G_{w,c,k,t}
\leq CarbonLimit
\end{aligned}
\]

The emissions boundary includes purchased raw materials, manufacturing, plant-to-DC transport, and DC-to-customer transport.

## 4. User interface and functionality

### 4.1 Scenario controls

The sidebar provides the following scenario parameters:

| Control | Function |
|---|---|
| Carbon emission ceiling | Maximum total modeled emissions |
| Raw-material holding cost | Cost per unit of raw inventory per month |
| Plant finished-goods holding cost | Cost per unit of plant inventory per month |
| DC holding cost | Cost per unit of DC inventory per month |
| Backorder penalty | Cost per outstanding unit per month |
| Additional terminal backlog penalty | Additional penalty for backlog remaining after Month 3 |
| Require zero final backlog | Enforces complete demand fulfillment by the end of the horizon |
| Solver time limit | Maximum CBC solve time in seconds |
| MIP optimality gap | Relative gap accepted by CBC |

### 4.2 Editable input tables

The input area is divided into tabs:

- **Demand:** customer, product, month, and demand quantity.
- **Suppliers & materials:** supplier, material, procurement unit cost, and monthly supply capacity.
- **Plants & products:** plant production-hour capacity and storage; product hours, production cost, setup cost, and production emissions.
- **BOM:** units of each raw material required per unit of each product.
- **Plant → DC lanes:** route unit cost, monthly capacity, and emissions per shipped unit.
- **DC → customer lanes:** route unit cost, monthly capacity, and emissions per shipped unit.
- **DC capacity:** storage capacity for each distribution centre.
- **Emissions:** emissions per unit of each raw material.

Input tables can be edited directly in Streamlit. Changes are used when the next optimization run is started.

### 4.3 Optimization results

After clicking **Solve optimization**, the app validates the input tables, constructs the MILP, invokes CBC, and stores the latest returned solution in the Streamlit session.

The results area contains:

**Executive dashboard**
- Minimum modeled total cost
- Total carbon emissions and carbon-cap utilization
- Final outstanding backlog
- Net horizon service indicator
- Cost composition pie chart
- Monthly production chart
- Cost summary and operational indicators

**Procurement**
- Supplier-to-plant raw-material purchase quantities
- Material, month, unit cost, and extended cost
- Procurement quantity chart by supplier and material

**Production**
- Plant, product, and month production quantities
- Setup activation indicator
- Production hours consumed
- Monthly plant-hours chart
- Number of activated setup decisions

**Distribution**
- Plant-to-DC shipment table
- DC-to-customer shipment table
- Aggregated network flow charts

**Inventory**
- Raw-material inventory at plants
- Finished goods at plants
- Finished goods at DCs
- Monthly inventory trend chart

**Customer service**
- Month-end backlog by customer, product, and month
- Customer backlog trend
- Warning when final backlog remains outstanding

**Exports**
- Multi-sheet Excel workbook
- ZIP archive containing each result table as a CSV file

## 5. Installation and execution

### Requirements

- Python 3.9 or later is recommended.
- Internet access is required to install packages, but not to run the application after installation.
- A compatible environment for PuLP's CBC solver is required. Recent PuLP distributions commonly provide a CBC executable interface; if CBC is unavailable in your environment, install/configure a supported solver and adjust the PuLP solver call.

### Install

Place `supply_chain_optimizer_app.py` and `requirements.txt` in the same directory.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch:

```bash
streamlit run supply_chain_optimizer_app.py
```

Streamlit will display a local URL in the terminal, usually `http://localhost:8501`.

## 6. Suggested scenario experiments

1. **Demand surge:** increase demand by 20–30% and inspect capacity use, backlog, and total cost.
2. **Tighter carbon cap:** lower the carbon ceiling and observe whether the model changes production and route allocation or becomes infeasible.
3. **Plant disruption:** reduce one plant's monthly hours capacity and inspect production reallocation.
4. **Supplier constraint:** reduce a supplier's material capacity and examine procurement substitutions and production effects.
5. **Transportation disruption:** reduce a lane capacity or increase its cost and inspect alternative routes.
6. **Service-level requirement:** enable zero final backlog and examine whether the network can meet all demand by the horizon end.
7. **Inventory economics:** vary holding costs and inspect the timing of procurement, production, and shipments.

## 7. Important modeling assumptions and limitations

The current implementation is a deterministic, three-period MILP prototype. It is designed for education, experimentation, and further development.

1. **No lead times:** raw materials purchased in a month are available to production in that same month.
2. **Zero initial inventory:** all raw-material and finished-goods inventory begins at zero.
3. **Zero initial backlog:** there are no pre-existing customer backorders.
4. **Aggregate monthly capacities:** supplier, plant, storage, and lane capacities are modeled at monthly level.
5. **Single product flow accounting:** production and shipment quantities are continuous; they are not restricted to integer units.
6. **Fixed setup decisions:** setup costs are incurred for each plant-product-month in which the binary setup variable is active.
7. **No explicit supplier-selection binary:** supplier procurement is continuous and may be split across eligible suppliers.
8. **No facility opening/closing decisions:** all listed plants and DCs are available.
9. **No stochastic uncertainty:** demand, costs, capacities, and emissions are treated as known inputs.
10. **Carbon boundary:** emissions are included only for the activities explicitly modeled.
11. **Backlog convention:** backlog is a cumulative end-of-month balance; the monthly penalty is applied to each month-end backlog.
12. **Terminal penalty:** the additional terminal penalty is applied to the final-month backlog in addition to the normal monthly backlog penalty.
13. **Service indicator:** the displayed net horizon service indicator is calculated as `(total horizon demand − final backlog) / total horizon demand`. It is a horizon-end net measure, not a conventional fill rate or on-time delivery metric.
14. **No explicit minimum order quantities or vehicle-level routing:** lane capacities are aggregate quantities rather than truck-routing decisions.

The application should be tested with the organization's own data and independently validated before operational deployment.

## 8. Troubleshooting

**The model reports infeasible or no solution**
- Increase the carbon ceiling.
- Increase supplier, plant, storage, or transportation capacities.
- Check whether all demand products have BOM entries and procurement sources.
- Check that the lane tables provide paths from plants through DCs to customers.
- Disable the zero-final-backlog requirement temporarily to diagnose capacity shortages.

**The solver is slow**
- Increase the solver time limit.
- Use a larger MIP gap for a faster acceptable incumbent where supported.
- Reduce network size or planning horizon while testing.
- Review redundant or excessively large input capacities.

**Input validation errors**
- Confirm required columns are present.
- Ensure numeric fields are nonnegative.
- Ensure demand contains months 1, 2, and 3 without duplicate customer-product-month rows.
- Ensure BOM product and material names match the product and procurement tables.
- Ensure route endpoints match plant, DC, and customer names exactly.

**Excel export fails**
- Confirm `openpyxl` is installed.
- Check that the application has permission to use memory for the generated workbook.

## 9. Project files

```text
project/
├── supply_chain_optimizer_app.py
├── requirements.txt
└── README.md
```

The companion technical documentation describes the case study, formulation, user interface, features, assumptions, and recommended extensions.

## 10. Potential extensions

The prototype can be developed into a broader Operations Research laboratory by adding:

- Stochastic programming with demand and supply scenarios.
- Robust optimization for uncertain parameters.
- Supplier failure, plant disruption, and recovery simulation.
- Multi-objective optimization of cost, service, and emissions.
- Pareto-frontier visualization.
- Sensitivity analysis and shadow-price reporting (using an appropriate LP relaxation or solver duals).
- Genetic algorithms and metaheuristics for comparative experimentation.
- Demand forecasting integration with machine learning.
- Lead-time-aware procurement and production.
- Safety stock, service-level, and minimum-order constraints.
- Vehicle routing and shipment consolidation.
- Automated PDF/management reporting and scenario comparison.

---

**Application:** Integrated Supply Chain Optimization  
**Optimization class:** Mixed-Integer Linear Programming  
**Interface:** Streamlit  
**Modeling library:** PuLP  
**Solver interface:** CBC  
**Visualization:** Plotly  
**Data handling:** Pandas
