import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# -----------------------
# 1️⃣ User input
# -----------------------
user_input = {
    'gender': 'Men',
    'body_type': 'Pear',
    'skin_tone': 'Medium',
    'preferred_style': 'Party',
    'usage': 'Casual'
}

# -----------------------
# 2️⃣ Categories and corresponding subcategories
# -----------------------
categories = {
    'Topwear': ['Topwear', 'Dress', 'Shirts', 'Tops'],
    'Bottomwear': ['Bottomwear', 'Jeans', 'Pants', 'Skirts'],
    'Footwear': ['Shoes', 'Sandals', 'Flip Flops'],
    'Accessory': ['Watches', 'Bags', 'Jewellery', 'Belts']
}

# -----------------------
# 3️⃣ Load trained models & encoders
# -----------------------
models = {cat: joblib.load(f"models/{cat.lower()}_model.pkl") for cat in categories}
encoders = {cat: joblib.load(f"models/{cat.lower()}_encoders.pkl") for cat in categories}

# Features used in training
features = ['gender','body_type','skin_tone','preferred_style','usage']

# -----------------------
# 4️⃣ Function to predict one outfit set
# -----------------------
def predict_outfit(user_input):
    outfit_set = {}
    for cat_name in categories:
        model = models[cat_name]
        encoder = encoders[cat_name]

        # Encode user input
        encoded_input = []
        for col in features:
            encoded_input.append(encoder[col].transform([user_input[col]])[0])

        # Predict
        probs = model.predict_proba([encoded_input])[0]
        top_idx = probs.argmax()
        predicted_item = encoder['articleType'].inverse_transform([top_idx])[0]

        outfit_set[cat_name] = predicted_item
    return outfit_set

li=[]
for _ in range(5):
    outfit = predict_outfit(user_input)
    li.append(outfit)

for i in li:
    print("👗 Recommended Outfit Set:")
    for cat, item in i.items():
        print(f"{cat}: {item}")
