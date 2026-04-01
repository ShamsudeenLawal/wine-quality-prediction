import requests
import pandas as pd

# load test data
test_features = pd.read_csv('data/binary_wine_test_features.csv')
test_labels = pd.read_csv('data/binary_wine_test_labels.csv')
complete_data = pd.concat([test_features, test_labels], axis=1)

# prepare features as list of lists
data = {"wine": test_features.values.tolist()}

# send to API
url = "http://127.0.0.1:8000/predict"
resp = requests.post(url, json=data)  # <--- key fix

# parse response
response_dict = resp.json()
predictions = response_dict["predictions"]

# combine predictions with original data
predictions_df = pd.DataFrame(predictions, columns=["predictions"])
predicted_df = pd.concat([complete_data, predictions_df], axis=1)

# save to CSV
predicted_df.to_csv("data/server_predictions.csv", index=False)

print(predicted_df.head())