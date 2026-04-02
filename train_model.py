import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib

print("Generating synthetic disaster data...")
# 1. Generate 5000 rows of fake disaster data
np.random.seed(42)
data = {
    'disaster_type': np.random.choice([0, 1, 2, 3], 5000), # 0:Flood, 1:Earthquake, etc.
    'severity': np.random.randint(1, 11, 5000),
    'population': np.random.randint(1000, 1000000, 5000),
    'infra_damage': np.random.randint(0, 101, 5000)
}
df = pd.DataFrame(data)

# 2. Create "Answers" using your Sphere math + random noise (so the ML has to learn it)
water_target = (15 * 3 * df['population']) * (1 + df['severity']/10) * (1 + df['infra_damage']/100)
df['target_water'] = water_target + np.random.normal(0, water_target * 0.05) # Add 5% noise
df['target_food'] = (df['population']) * (1 + df['severity']/10) + np.random.normal(0, df['population'] * 0.05)
df['target_med'] = (df['population'] * 0.3) * (1 + df['severity']/10) + np.random.normal(0, df['population'] * 0.02)

# 3. Train the Machine Learning Model
print("Training Random Forest AI Model...")
X = df[['disaster_type', 'severity', 'population', 'infra_damage']]
y = df[['target_water', 'target_food', 'target_med']]

model = RandomForestRegressor(n_estimators=50, random_state=42)
model.fit(X, y)

# 4. Save the model
joblib.dump(model, 'disaster_model.pkl')
print("✅ Real ML Model saved as 'disaster_model.pkl'!")