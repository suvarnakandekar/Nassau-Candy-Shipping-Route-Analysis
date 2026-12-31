import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"C:\Users\Dell\Desktop\Unified Mentor Material\Project Material\Project 1\Nassau Candy Distributor.csv")
print (df.head(3))

#check the datatype of date
print(df["Order Date"].dtype)
print(df["Ship Date"].dtype)

#converting to datetime format
df["Order Date"]= pd.to_datetime(df["Order Date"],format ="%d-%m-%Y",errors = "coerce")
df["Ship Date"]= pd.to_datetime(df["Ship Date"],format ="%d-%m-%Y",errors = "coerce")

#check the new datatype of date
print(df["Order Date"].dtype)
print(df["Ship Date"].dtype)

#check missing/invalid dates
print("Invalid Order Date: ",df["Order Date"].isna().sum())
print("Invalid Ship Date: ",df["Ship Date"].isna().sum())

print(df["Order Date"].count())

#Invalid shipment records
Invalid_Dates =df[df["Ship Date"]< df["Order Date"]]
print("Invalid shipment records:", len(Invalid_Dates))

#Calculating shipping lead time
df["Shipping Lead Time"] = (df["Ship Date"] - df["Order Date"]).dt.days

# Check missing values in important shipment columns
required_columns = ["Order ID","Order Date","Ship Date","Ship Mode","Product Name", "Region","State/Province"]

print("\nMissing Values Before Cleaning:")
print(df[required_columns].isnull().sum())

# Remove records with missing required shipment information
df = df.dropna(subset=required_columns).copy()

# Remove records with invalid or negative lead time
df = df[df["Shipping Lead Time"].notna()].copy()
df = df[df["Shipping Lead Time"] >= 0].copy()

print("\nData Cleaning Summary")
print("Valid records after cleaning:", len(df))
print("Missing values after cleaning:")
print(df[required_columns].isnull().sum())

#checking negative lead time
print("Negative lead time: ", (df["Shipping Lead Time"] < 0) .sum())

# Standardize geographic fields
df["Region"] = df["Region"].astype(str).str.strip().str.title()
df["State/Province"] = (df["State/Province"].astype(str).str.strip().str.title())

# Standardize product names before factory mapping
df["Product Name"] = df["Product Name"].astype(str).str.strip()

#creating dict for factory and product
factory_mapping = {
    "Wonka Bar - Nutty Crunch Surprise" : "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows" : "Lot's O' Nuts",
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

df["Factory"] = df["Product Name"].map(factory_mapping)

print(df["Factory"].isna().sum())

# Check products without factory mapping
unmapped_products = df[df["Factory"].isna()]["Product Name"].unique()

print("\nProducts without Factory Mapping:")
print(unmapped_products)

# Remove records where factory is unknown
df = df.dropna(subset=["Factory"]).copy()

print("Records after factory mapping validation:", len(df))


#Creating the route
#Factory -> Customer Region
df["Regional Route"] = (df["Factory"] + "->" + df["Region"])

#Factory -> Customer State
df["State Route"] = (df["Factory"] + "->" + df["State/Province"])


#-------------------------------------- State Route ----------------------------------------------

# Create order-level state route data
state_route_orders = df.drop_duplicates(
    subset=["Order ID", "Factory", "State/Province"]
).copy()

# Analyze each state route
state_route_analysis = (
    state_route_orders.groupby("State Route")
    .agg(
        Total_Shipments=("Order ID", "nunique"),
        Average_Lead_Time=("Shipping Lead Time", "mean"),
        Median_Lead_Time=("Shipping Lead Time", "median"),
        Minimum_Lead_Time=("Shipping Lead Time", "min"),
        Maximum_Lead_Time=("Shipping Lead Time", "max"),
        Lead_Time_Variability=("Shipping Lead Time",lambda x: x.std(ddof=0))
    )
    .reset_index()
)

#Financial metrics using original dataset
state_route_financials = (
    df.groupby("State Route")
    .agg(
        Total_Sales=("Sales", "sum"),
        Total_Gross_Profit=("Gross Profit", "sum")
    )
    .reset_index()
)

#Merge shipment analysis and financial metrics
state_route_analysis = state_route_analysis.merge(
    state_route_financials,
    on="State Route",
    how="left"
)

#Calculate Gross Profit Margin
state_route_analysis["Gross_Profit_Margin"] = (
    state_route_analysis["Total_Gross_Profit"] /
    state_route_analysis["Total_Sales"]
) * 100

print("\nstate_route_analysis \n", state_route_analysis.head())

#Finding Top 10 and Bottom 10 State Routes from Lead Time
#Top 10 State Routes
Top_10_Routes = state_route_analysis.sort_values("Average_Lead_Time",ascending =True).head(10) 
print("\nTop 10 State Routes \n",Top_10_Routes) 

#Bottom 10 State Routes
Bottom_10_Routes = state_route_analysis.sort_values("Average_Lead_Time",ascending =False).head(10)
print("\nBottom 10 State Routes \n",Bottom_10_Routes)

#Finding the busiest state routes
busiest_state_routes = state_route_analysis.sort_values("Total_Shipments", ascending= False).head(10)
print("\nBusiest 10 State Routes \n",busiest_state_routes)

#Consider routes with at least 10 shipments : using at least 10 shipments so that a route with only 1 shipment doesn't appear as a major bottleneck.
reliable_state_route = state_route_analysis[ state_route_analysis["Total_Shipments"] >= 10 ].copy()

#finding fastest reliable state route : lowest recorded lead times
fastest_reliable_state_route = reliable_state_route.sort_values("Average_Lead_Time", ascending = True).head(10)
print("\nFastest 10 reliable State Routes \n",fastest_reliable_state_route)

#finding slowest reliable state route : highest recorded lead times
slowest_reliable_state_route = reliable_state_route.sort_values("Average_Lead_Time", ascending=False).head(10)
print("\nSlowest 10 reliable State Routes \n",slowest_reliable_state_route)


#Calculate route efficiency score Using reliable_routes DataFrame:
maximum_lead_time = reliable_state_route["Average_Lead_Time"].max()

if maximum_lead_time > 0:
    reliable_state_route["Route_Efficiency_Score"] = (
        100 *
        (1 - reliable_state_route["Average_Lead_Time"] / maximum_lead_time)
    )
else:
    reliable_state_route["Route_Efficiency_Score"] = 100

print(reliable_state_route.head(10))

#Finding the top 10 routes by score
top_efficiency_routes = reliable_state_route.sort_values(
    "Route_Efficiency_Score",
    ascending=False
).head(10)

print("\nTop 10 Efficient Routes:")
print(top_efficiency_routes)

#Finding the bottom 10 routes by score
bottom_efficiency_routes = reliable_state_route.sort_values(
    "Route_Efficiency_Score",
    ascending=True
).head(10)

print("\nBottom 10 Efficient Routes:")
print(bottom_efficiency_routes)



#------------------------------------------- Ship Mode ----------------------------------------

#Perform Ship-Mode Analysis:
Ship_Mode_Analysis = (
    state_route_orders.groupby("Ship Mode")
    .agg(
        Total_Shipments = ("Order ID", "nunique"),
        Average_Lead_Time = ("Shipping Lead Time", "mean"),
        Minimum_Lead_Time = ("Shipping Lead Time", "min"),
        Maximum_Lead_Time = ("Shipping Lead Time", "max"),
        Lead_Time_Variability=("Shipping Lead Time", lambda x: x.std(ddof=0))        
    )
    .reset_index()
)

#Financial metrics using original dataset
ship_mode_financials = (
    df.groupby("Ship Mode")
    .agg(
        Total_Sales=("Sales", "sum"),
        Total_Gross_Profit=("Gross Profit", "sum")
    )
    .reset_index()
)

#Merge ship mode analysis and financial metrics
Ship_Mode_Analysis = Ship_Mode_Analysis.merge(
    ship_mode_financials,
    on="Ship Mode",
    how="left"
)

#Calculate Gross Profit Margin
Ship_Mode_Analysis["Gross_Profit_Margin"] = (
    Ship_Mode_Analysis["Total_Gross_Profit"] /
    Ship_Mode_Analysis["Total_Sales"]
) * 100

print("\nShip_Mode_Analysis \n", Ship_Mode_Analysis.head())

#Sort shipping modes by shipment volume
ship_mode_volume = Ship_Mode_Analysis.sort_values("Total_Shipments", ascending= False)
print("\n Ship Mode by Shipping Volume :\n ",ship_mode_volume)

#Ship Mode Cost-Time Tradeoff
Ship_Mode_Analysis["Gross_Profit_Margin"] = (
    Ship_Mode_Analysis["Total_Gross_Profit"] /
    Ship_Mode_Analysis["Total_Sales"]
) * 100

print("\nShip Mode Cost-Time Analysis:")
print(Ship_Mode_Analysis)


#---------------------------------- Regional Route -------------------------------------------

#create order-level regional route data
regional_route_orders = df.drop_duplicates(
    subset=["Order ID", "Factory", "Region"]
).copy()

#Analyzing each Regional route
regional_route_analysis =(
    regional_route_orders.groupby("Regional Route")
    .agg(
        Total_Shipments = ("Order ID", "nunique"),
        Average_Lead_Time = ("Shipping Lead Time", "mean"),
        Maximum_Lead_Time = ("Shipping Lead Time", "max"),
        Minimum_Lead_Time = ("Shipping Lead Time","min"),
        Lead_Time_Variability=("Shipping Lead Time", lambda x: x.std(ddof=0))
    )
    .reset_index()
)

#Financial metrics using original dataset
regional_route_financials = (
    df.groupby("Regional Route")
    .agg(
        Total_Sales=("Sales", "sum"),
        Total_Gross_Profit=("Gross Profit", "sum")
    )
    .reset_index()
)

#Merge shipment analysis and financial metrics
regional_route_analysis = regional_route_analysis.merge(
    regional_route_financials,
    on="Regional Route",
    how="left"
)

#Calculate Gross Profit Margin
regional_route_analysis["Gross_Profit_Margin"] = (
    regional_route_analysis["Total_Gross_Profit"] /
    regional_route_analysis["Total_Sales"]
) * 100

print("\nregional_route_analysis \n", regional_route_analysis.head())


#Finding Top 10 and Bottom 10 Regional Routes from Lead Time
#Top 10 Routes
Top_10_Regional_Routes = regional_route_analysis.sort_values("Average_Lead_Time",ascending = True).head(10)
print("\nTop 10 Regional Routes \n", Top_10_Regional_Routes)

#Bottom 10 Routes
Bottom_10_Regional_Routes = regional_route_analysis.sort_values("Average_Lead_Time",ascending = False).head(10)
print("\nBottom 10 Regional Routes \n", Bottom_10_Regional_Routes)


#---------------------------------------------Geographic Bottleneck Analysis----------------------------------------------

regional_route_analysis = regional_route_analysis.sort_values("Average_Lead_Time", ascending=False)

print("\nRegion Performance:")
print(regional_route_analysis)

#High-volume and poor-performance State routes
shipment_volume_limit = state_route_analysis["Total_Shipments"].median()

lead_time_limit = state_route_analysis["Average_Lead_Time"].median()

bottleneck_routes = state_route_analysis[
    (state_route_analysis["Total_Shipments"] >= shipment_volume_limit) &
    (state_route_analysis["Average_Lead_Time"] >= lead_time_limit)
].copy()

print("\n High Volume Poor Performance Routes:\n",bottleneck_routes)


#High-volume and poor-performance Regional routes
regional_shipment_volume_limit = regional_route_analysis["Total_Shipments"].median()

regional_lead_time_limit = regional_route_analysis["Average_Lead_Time"].median()

regional_bottleneck_routes = regional_route_analysis[
    (regional_route_analysis["Total_Shipments"] >= regional_shipment_volume_limit) &
    (regional_route_analysis["Average_Lead_Time"] >= regional_lead_time_limit)
].copy()

print("\nHigh Volume Poor Performance Routes:")
print(regional_bottleneck_routes)


# High Lead-Time States 

high_lead_time_states = state_route_analysis[
    state_route_analysis["Average_Lead_Time"] >=
    state_route_analysis["Average_Lead_Time"].median()
].sort_values(
    "Average_Lead_Time",
    ascending=False
)

print("\nStates with High Average Lead Time")
print(high_lead_time_states.head(10))


# High Lead-Time Regions 

high_lead_time_regions = regional_route_analysis[
    regional_route_analysis["Average_Lead_Time"] >=
    regional_route_analysis["Average_Lead_Time"].median()
].sort_values(
    "Average_Lead_Time",
    ascending=False
)

print("\nRegions with High Average Lead Time")
print(high_lead_time_regions)



# -------------------------------- Delay Frequency Analysis --------------------------------
#Delay Frequency = Percentage of shipments exceeding the lead-time threshold.

# Set lead-time threshold in days
lead_time_threshold = 5

# Create shipment-level data
shipment_data = df.drop_duplicates(
    subset=["Order ID", "Factory", "State/Province"]
).copy()

# Identify delayed shipments
shipment_data["Delayed"] = (
    shipment_data["Shipping Lead Time"] > lead_time_threshold
)

# Calculate total and delayed shipments
total_shipments = shipment_data["Order ID"].nunique()

delayed_shipments = shipment_data["Delayed"].sum()


# Calculate delay frequency
delay_frequency = (delayed_shipments / total_shipments) * 100  if total_shipments > 0 else 0

print("\nDelay Frequency Analysis")
print("Lead Time Threshold:", lead_time_threshold, "days")
print("Total Shipments:", total_shipments)
print("Delayed Shipments:", delayed_shipments)
print("Delay Frequency:", round(delay_frequency, 2), "%")



# -------------------------------- Route-wise delay frequency --------------------------------

route_delay_analysis = (
    shipment_data.groupby("State Route")
    .agg(
        Total_Shipments=("Order ID", "nunique"),
        Delayed_Shipments=("Delayed", "sum")
    )
    .reset_index()
)

route_delay_analysis["Delay_Frequency_Percentage"] = (
    route_delay_analysis["Delayed_Shipments"] /
    route_delay_analysis["Total_Shipments"]
) * 100

route_delay_analysis = route_delay_analysis.sort_values(
    "Delay_Frequency_Percentage",
    ascending=False
)

print("\nRoute-wise delay frequency")
print(route_delay_analysis.head(10))



# -------------------------------- Standard Vs Expedited Ship Mode Comparison --------------------------------

ship_mode_comparison = shipment_data.copy()

ship_mode_comparison["Shipping_Category"] = (
    ship_mode_comparison["Ship Mode"].map({
        "Standard Class": "Standard",
        "First Class": "Expedited",
        "Second Class": "Expedited",
        "Same Day": "Expedited"
    })
)

standard_expedited_analysis = (
    ship_mode_comparison.groupby("Shipping_Category")
    .agg(
        Total_Shipments=("Order ID", "nunique"),
        Average_Lead_Time=("Shipping Lead Time", "mean"),
        Lead_Time_Variability=("Shipping Lead Time", lambda x: x.std(ddof=0))
    )
    .reset_index()
)

print("\nStandard Vs Expedited Shipping")
print(standard_expedited_analysis)



#--------------------------------Overall Project KPIs-------------------------------------

# Shipment-level data
shipment_data = df.drop_duplicates(
    subset=["Order ID", "Factory", "State/Province"]
).copy()

total_shipments = shipment_data["Order ID"].nunique()

average_lead_time = shipment_data[
    "Shipping Lead Time"
].mean()

median_lead_time = shipment_data[
    "Shipping Lead Time"
].median()

total_routes = df[
    ["Factory", "State/Province"]
].drop_duplicates().shape[0]

total_factories = df["Factory"].nunique()

total_states = df["State/Province"].nunique()

# Financial KPIs from original dataset
total_sales = df["Sales"].sum()

total_gross_profit = df["Gross Profit"].sum()

gross_profit_margin = (
    total_gross_profit / total_sales
) * 100


print("\nPROJECT KPIs")

print("Total Shipments:", total_shipments)
print("Average Lead Time:", average_lead_time)
print("Median Lead Time:", median_lead_time)
print("Total Routes:", total_routes)
print("Total Factories:", total_factories)
print("Total States:", total_states)
print("Total Sales:", total_sales)
print("Total Gross Profit:", total_gross_profit)
print("Gross Profit Margin:", gross_profit_margin,"%")
print("Delayed Shipments:", delayed_shipments)
print("Delay Frequency:",round(delay_frequency, 2),"%")
print("Lead Time Threshold:",lead_time_threshold,"days")