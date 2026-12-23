import pandas as pd
from sklearn.linear_model import LinearRegression

cars = pd.DataFrame({
    "year": [2015, 2016, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2017],
    "km": [150000, 140000, 100000, 90000, 70000, 60000, 40000, 25000, 10000, 120000],
    "price": [30000, 35000, 55000, 62000, 80000, 88000, 110000, 125000, 150000, 45000]
})

model = LinearRegression()
model.fit(cars[["year", "km"]], cars["price"])

year = int(input("Year: "))
km = int(input("Km: "))
print(model.predict([[year, km]]))
