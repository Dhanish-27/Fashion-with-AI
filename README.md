# 👗 Outfit Recommendation System

## Project Overview

This is an **AI-powered outfit recommendation system** that uses machine learning to suggest personalized clothing combinations based on user preferences and characteristics. The system analyzes fashion data and provides curated outfit suggestions for different occasions and body types.

## 🎯 Purpose

The project addresses the challenge of personal styling by automating outfit recommendations. Given user inputs (gender, body type, skin tone, preferred style, and usage context), the system predicts complementary clothing items across four key categories:
- **Topwear** (shirts, dresses, tops)
- **Bottomwear** (pants, jeans, skirts)
- **Footwear** (shoes, sandals)
- **Accessories** (watches, bags, jewelry, belts)

## 📊 Project Architecture

### Components

```
Mouse & Miniki/
├── app.py                          # Flask web application
├── train_model.py                  # Model training script
├── prediction.py                   # Standalone prediction script
├── prediction_with_ID.py           # Prediction with product details
├── csv/
│   ├── extended_fashion_data.csv   # Enhanced dataset with product details
│   ├── gender_modified.csv         # Dataset with gender classifications
│   └── styles.csv                  # Style preferences dataset
├── models/                         # Pre-trained models
│   ├── topwear_model.pkl
│   ├── topwear_encoders.pkl
│   ├── bottomwear_model.pkl
│   ├── bottomwear_encoders.pkl
│   ├── footwear_model.pkl
│   ├── footwear_encoders.pkl
│   ├── accessory_model.pkl
│   └── accessory_encoders.pkl
└── templates/
    └── index.html                  # Web UI with form and results
```

### Data Pipeline

1. **Data Sources**: Fashion datasets with product metadata
2. **Feature Engineering**: Input features include:
   - `gender` - User gender (Men/Women)
   - `body_type` - Body type (Pear, Apple, Hourglass, etc.)
   - `skin_tone` - Skin tone (Light, Medium, Dark, etc.)
   - `preferred_style` - Style preference (Party, Casual, Formal, etc.)
   - `usage` - Occasion/context (Casual, Professional, Sports, etc.)

## 🤖 Machine Learning Model

### Model Details

- **Algorithm**: Random Forest Classifier
- **Configuration**:
  - 50 estimators
  - Max depth: 15 levels
  - Random state: 42 (for reproducibility)
- **Training Strategy**: 
  - One model trained per clothing category
  - Each model predicts the best article type for that category
  - Label encoding used for categorical features
  - 80-20 train-test split

### Prediction Flow

1. User provides 5 feature inputs via the web interface
2. Each input feature is encoded using the category-specific LabelEncoder
3. Encoded input passed to the Random Forest model
4. Model returns probability distribution across clothing items
5. Item with highest probability selected
6. Product details (name, ID) retrieved from dataset

## 🌐 Web Application (Flask)

### Routes

- **`/` (GET/POST)**: Main interface
  - **GET**: Displays form with dropdown options
  - **POST**: Processes user input and returns outfit recommendations

### Features

- **Interactive UI**: Dropdown menus for all user inputs
- **Real-time Predictions**: Instantly generates outfit recommendations
- **Product Integration**: Displays recommended product names and IDs
- **Responsive Design**: Mobile and desktop compatible styling
- **Visual Feedback**: Hover effects and gradient background

## 📝 Usage

### Web Interface (Recommended)

1. Run the Flask application:
   ```bash
   python app.py
   ```
2. Open browser and navigate to `http://127.0.0.1:5000/`
3. Select your preferences from the dropdowns:
   - Gender
   - Body Type
   - Skin Tone
   - Preferred Style
   - Usage Context
4. Click "Get Recommendation" to receive outfit suggestions

### Standalone Scripts

#### `prediction.py` - Basic Predictions
Predicts outfit combinations without product details. Outputs 5 different outfit sets for the same user input.

```bash
python prediction.py
```

#### `prediction_with_ID.py` - Predictions with Product Information
Provides detailed predictions including product names and IDs from the dataset.

```bash
python prediction_with_ID.py
```

#### `train_model.py` - Model Training
Retrains the models on updated datasets. Reports accuracy per category.

```bash
python train_model.py
```

## 📈 Model Performance

The system trains individual models for each clothing category. Typical accuracy metrics:
- Each model is evaluated on a held-out 20% test set
- Accuracy printed during training phase
- Models save model files (`.pkl`) and encoder dictionaries for prediction

## 🔄 Workflow Summary

1. **Data Preparation** → Load and preprocess fashion datasets
2. **Model Training** → Train Random Forest classifiers per category
3. **Model Serialization** → Save trained models and encoders
4. **Deployment** → Flask web app loads models and serves predictions
5. **User Interaction** → Users input preferences and receive recommendations

## 🛠️ Technologies Used

- **Python 3.x**
- **Flask** - Web framework
- **scikit-learn** - Machine learning (Random Forest, LabelEncoder)
- **pandas** - Data manipulation
- **joblib** - Model serialization
- **HTML/CSS/Tailwind** - Frontend UI

## 📦 Dependencies

```
Flask
pandas
scikit-learn
joblib
```

Install with:
```bash
pip install flask pandas scikit-learn joblib
```

## 🚀 Key Features

✅ **Multi-category Recommendations** - Complete outfit suggestions across 4 clothing types  
✅ **Personalization** - Considers 5 different user characteristics  
✅ **Product Integration** - Links recommendations to actual product database  
✅ **Scalable Architecture** - Modular design allows easy addition of new categories  
✅ **Web Interface** - User-friendly application with immediate results  
✅ **Model Persistence** - Pre-trained models enable instant predictions  

## 📊 Input/Output Example

**Input:**
- Gender: Men
- Body Type: Pear
- Skin Tone: Medium
- Preferred Style: Party
- Usage: Casual

**Output:**
- Topwear: Shirt (Product ID: 12345, Name: "Casual Blue Button-Up")
- Bottomwear: Jeans (Product ID: 23456, Name: "Black Slim Fit Jeans")
- Footwear: Shoes (Product ID: 34567, Name: "Leather Oxford")
- Accessory: Watch (Product ID: 45678, Name: "Classic Analog Watch")

## 🔮 Future Enhancements

- Add user feedback loop for model improvement
- Implement recommendation ranking/scoring
- Expand to more clothing categories
- Add seasonal/weather considerations
- Implement collaborative filtering
- Add image-based recommendations
- Create user accounts and style history tracking
- Add color coordination suggestions

## 📝 Notes

- Models require CSV files to be in the correct directory structure
- Product IDs and names are populated from the extended fashion dataset
- The system handles missing product data gracefully (returns None)
- All categorical variables are label-encoded internally

---

**Project Name**: Mouse & Miniki  
**Type**: Machine Learning, Web Application  
**Status**: Active Development  
**Created**: January 2026
