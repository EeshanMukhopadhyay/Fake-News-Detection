import pandas as pd

# Load data
true_df = pd.read_csv("True.csv")
fake_df = pd.read_csv("Fake.csv")

# Label the data
true_df['label'] = 'REAL'
fake_df['label'] = 'FAKE'

# Combine datasets
df = pd.concat([true_df, fake_df], ignore_index=True)

# Keep only 'text' and 'label' columns
df = df[['text', 'label']]

# Drop any missing values
df = df.dropna()

# Save to a single file
df.to_csv("news.csv", index=False)

print("✅ Dataset prepared and saved as 'news.csv'")
