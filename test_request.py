import requests

# Dịch văn bản đơn
response = requests.post(
    "http://127.0.0.1:8080/translate",
    json={"text": "Hello world! How are you today? I hope you're doing well."},
)
print(response.json()["translation"])

# Dịch batch
response = requests.post(
    "http://127.0.0.1:8080/translate/batch",
    json={"texts": ["Hello!", "Good morning!", "Thank you very much!"]},
)
for item in response.json()["translations"]:
    print(f"{item['original']} → {item['translation']}")
