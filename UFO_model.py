import pandas as pd 
import matplotlib.pyplot as plt 
import urllib.request, os 
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

url = "https://raw.githubusercontent.com/planetsig/ufo-reports/master/csv-data/ufo-scrubbed-geocoded-time-standardized.csv"
os.makedirs("data", exist_ok= True)
urllib.request.urlretrieve(url, "data/UAP.csv")
columns = ["datetime", "city", "state", "country", "shape", "duration_seconds",
"duration_text", "comments", "date_posted", "latitude", "longitude"]
df = pd.read_csv("data/UAP.csv",header=None, names= columns, low_memory= False)
print("shape:",df.shape)
print("head:",df.head())
print(len(columns))
print(df.isnull().sum())
print("end")

df["latitude"] = pd.to_numeric(df["latitude"], errors= "coerce")
print(df["latitude"].isna().sum())
df["duration_seconds"] = pd.to_numeric(df["duration_seconds"], errors= "coerce")
print(df["duration_seconds"].isna().sum())
df = df.dropna(subset=["latitude"])
df = df.dropna(subset= ["duration_seconds"])
print(df["country"].value_counts())

is_us = df["country"] == "us" 
us = df[is_us].copy()
us["date"] = pd.to_datetime(us["datetime"].str.split(" ").str[0], format= "%m/%d/%Y", errors= "coerce")
print(us["date"].isna().sum())
print(us.shape)

lat_group = us["lat_group"] = np.floor(us["latitude"])
sightings = us["lat_group"].value_counts().sort_index()
print(sightings)

plt.bar(sightings.index, sightings.values)
plt.xlabel("latitude")
plt.ylabel("Number of sightings")
plt.title("sightings by latitude degrees")


pop = pd.read_csv("https://www2.census.gov/geo/docs/reference/cenpop2010/county/CenPop2010_Mean_CO.txt", encoding="latin-1")
print(pop.head())

pop["lat_group"] = np.floor(pop["LATITUDE"])
total_pop = pop.groupby("lat_group") ["POPULATION"].sum()
print(total_pop)
rate = sightings / total_pop * 100000 
rate = rate.loc[25:48]
print(rate.sort_values(ascending= False))

us["year"] = us["date"].dt.year
us["month"] = us["date"].dt.month 
print(us[["date", "year", "month"]].head())

per_year = us["year"].value_counts().sort_index()
print(per_year)
plt.figure(figsize=(10,5))
plt.bar(per_year.index, per_year.values)
plt.xlabel("year")
plt.ylabel("number of sightings")
plt.title("sightings per year")
plt.show()

print(us["date"].max())
keep = (us["year"] >= 1995) & (us["year"] <= 2013)
recent = us[keep].copy()

keep_lat = (recent["lat_group"] >= 25) & (recent["lat_group"] <= 48)
print(keep_lat.sum(), "out of", len(recent))
recent = recent[keep_lat].copy()
table = recent.groupby(["year", "month", "lat_group"]).size()
table = table.unstack("lat_group", fill_value=0).stack()
table = table.reset_index(name = "count")

print(table.shape)
print(table.head())
table = table.sort_values(["lat_group", "year", "month"])
table["last_month"] = table.groupby("lat_group")["count"].shift(1)
table["last_year"] = table.groupby("lat_group")["count"].shift(12)
table = table.dropna()
print(table.shape)

train = table[table["year"] <= 2012]
test = table[table["year"] == 2013]

features = ["lat_group", "year", "month", "last_month", "last_year"]
X_train = train[features]
X_test = test[features]

y_train = train["count"]
y_test = test["count"]

print(X_train.shape, X_test.shape)
baseline_mae = mean_absolute_error(y_test, X_test["last_year"])
print("baseline:", baseline_mae)

models = {
    "linear": LinearRegression(),
    "Forest": RandomForestRegressor(random_state= 42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    Mae = mean_absolute_error(y_test, y_pred)
    print(name, Mae)

best = models["linear"]
results = test.copy()
results["predicted"] = best.predict(X_test)
monthly = results.groupby("month")[["count", "predicted"]].sum()

plt.figure(figsize=[10,5])
plt.plot(monthly.index, monthly["count"], marker = "o", label= "actual")
plt.plot(monthly.index, monthly["predicted"], marker = "o", label= "predicted")
plt.legend()
