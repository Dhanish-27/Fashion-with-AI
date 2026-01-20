# multi_outfit_training.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1️⃣ Load dataset
df = pd.read_csv("/kaggle/gender_modified.csv")

# 2️⃣ User input features
features = ['gender','body_type','skin_tone','preferred_style','usage']

# 3️⃣ Define categories & subcategories
categories = {
    'Topwear': ['Topwear', 'Dress', 'Shirts', 'Tops'],
    'Bottomwear': ['Bottomwear', 'Jeans', 'Pants', 'Skirts'],
    'Footwear': ['Shoes', 'Sandals', 'Flip Flops'],
    'Accessory': ['Watches', 'Bags', 'Jewellery', 'Belts']
}

# 4️⃣ Train a model per category
for cat_name, subcats in categories.items():
    print(f"\nTraining model for {cat_name}...")

    # Filter dataset for relevant subcategories
    df_cat = df[df['subCategory'].isin(subcats)]

    # Skip if no data
    if df_cat.empty:
        print(f"No data for {cat_name}, skipping...")
        continue

    # Features and target
    X = df_cat[features].copy()
    y = df_cat['articleType'].copy()

    # Encode categorical variables
    encoders = {}
    for col in features + ['articleType']:
        le = LabelEncoder()
        if col in X.columns:
            X[col] = le.fit_transform(X[col].astype(str))
        else:
            y = le.fit_transform(y.astype(str))
        encoders[col] = le

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Random Forest
    model = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    acc = model.score(X_test, y_test)
    print(f"{cat_name} model accuracy: {acc:.2f}")

    # Save model & encoders
    joblib.dump(model, f"/kaggle/{cat_name.lower()}_model.pkl")
    joblib.dump(encoders, f"/kaggle/{cat_name.lower()}_encoders.pkl")
    print(f"Saved {cat_name} model and encoders!")
