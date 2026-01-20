import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# -----------------------
# 1️⃣ Load dataset
# -----------------------
df = pd.read_csv("csv/gender_modified.csv")  # Make sure it has columns: id, productDisplayName, articleType, subCategory

# -----------------------
# 2️⃣ User input
# -----------------------
user_input = {
    'gender': 'Men',
    'body_type': 'Pear',
    'skin_tone': 'Medium',
    'preferred_style': 'Party',
    'usage': 'Casual'
}

# -----------------------
# 3️⃣ Categories and subcategories
# -----------------------
categories = {
    'Topwear': ['Topwear', 'Dress', 'Shirts', 'Tops'],
    'Bottomwear': ['Bottomwear', 'Jeans', 'Pants', 'Skirts'],
    'Footwear': ['Shoes', 'Sandals', 'Flip Flops'],
    'Accessory': ['Watches', 'Bags', 'Jewellery', 'Belts']
}

# -----------------------
# 4️⃣ Load models & encoders
# -----------------------
models = {cat: joblib.load(f"models/{cat.lower()}_model.pkl") for cat in categories}
encoders = {cat: joblib.load(f"models/{cat.lower()}_encoders.pkl") for cat in categories}

features = ['gender','body_type','skin_tone','preferred_style','usage']

# -----------------------
# 5️⃣ Function to predict outfit
# -----------------------
def predict_outfit(user_input):
    outfit_set = {}
    for cat_name in categories:
        model = models[cat_name]
        encoder = encoders[cat_name]

        # Encode input
        encoded_input = [encoder[col].transform([user_input[col]])[0] for col in features]

        # Predict
        probs = model.predict_proba([encoded_input])[0]
        top_idx = probs.argmax()
        predicted_article = encoder['articleType'].inverse_transform([top_idx])[0]

        # Find corresponding product(s) in dataset
        df_cat = df[df['articleType'] == predicted_article]
        if not df_cat.empty:
            # Pick first matching product (can be randomized or top N later)
            product_id = df_cat.iloc[0]['id']
            product_name = df_cat.iloc[0]['productDisplayName']
        else:
            product_id = None
            product_name = None

        # Store prediction
        outfit_set[cat_name] = {
            'articleType': predicted_article,
            'productDisplayName': product_name,
            'id': product_id
        }

    return outfit_set

# -----------------------
# 6️⃣ Predict outfit
# -----------------------
outfit = predict_outfit(user_input)

# -----------------------
# 7️⃣ Display results
# -----------------------
print("👗 Recommended Outfit Set with Product IDs:")
for cat, info in outfit.items():
    print(f"{cat}: {info['articleType']}")
    print(f"   Product Name: {info['productDisplayName']}")
    print(f"   Product ID: {info['id']}\n")
