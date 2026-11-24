import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

df1 = pd.DataFrame({"city": ["Patna", "Delhi", "Patna", "Mumbai", "Delhi", "Mumbai"]})
one_hot = pd.get_dummies(df1["city"], prefix="city")
print(one_hot)


df2 = pd.DataFrame({"shirt_size": ["Small", "Large", "Medium", "Small", "Large"]})
encoder = OrdinalEncoder(categories=[["Small", "Medium", "Large"]])
df2["shirt_size_encoded"] = encoder.fit_transform(df2[["shirt_size"]])
print(df2)


df3 = pd.DataFrame({
    "city": ["Patna", "Delhi", "Patna", "Mumbai", "Delhi", "Mumbai"],
    "purchase_amount": [500, 800, 600, 200, 900, 250]
})
city_avg = df3.groupby("city")["purchase_amount"].mean()
df3["city_target_encoded"] = df3["city"].map(city_avg)
print(df3)
