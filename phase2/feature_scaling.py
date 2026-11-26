from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pandas as pd

df = pd.DataFrame({
    "age": [22, 25, 47, 35, 46],
    "income": [25000, 32000, 95000, 60000, 52000]
})

standard_scaler = StandardScaler()
df_standard_scaled = pd.DataFrame(standard_scaler.fit_transform(df), columns=df.columns)
print("Standardized:", df_standard_scaled)

max_scaler = MinMaxScaler()
df_max_scaled = pd.DataFrame(max_scaler.fit_transform(df), columns=df.columns)
print("Min Max Scaled:", df_max_scaled)

print("Mean", df_standard_scaled.mean())
print("STD:", df_standard_scaled.std(ddof=0))
print("STD1:", df_standard_scaled.std())

print("Normalized min:", df_max_scaled.min())
print("Normalized max:", df_max_scaled.max())