from flask import Flask, render_template, request, jsonify, url_for
from outfit_recommendation import recommendation_outfit
import os

app = Flask(__name__)

# Dress page route (handles both GET and POST)
@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        # Get data from form inputs
        gender = request.form.get('gender')
        body_shape = request.form.get('body_shape')
        skin_tone = request.form.get('skin_tone')
        height = request.form.get('height')
        dress_type = request.form.get('dress_type')

        # Prepare preference dictionary
        preference = {
            'gender': gender,
            'body_shape': body_shape,
            'skin_tone': skin_tone,
            'height': height,
            'dress_type': dress_type
        }

        # Generate suggestions based on preference
        response = recommendation_outfit.generate_suggestions(preference)

        final_response = []
        for item in response:
            capitalized_item = {}
            for key, value in item.items():
                capitalized_item[key.title()] = value.title()
            final_response.append(capitalized_item)

        print('Final response:',final_response)


        # Render the dress template with recommendations and passed form values
        return render_template('home.html', final_response=final_response, 
                               gender=gender, body_shape=body_shape, skin_tone=skin_tone,
                               height=height, dress_type=dress_type)
    
    # If the request method is GET, render the dress page without recommendations
    return render_template('home.html')

if __name__ == '__main__':
    app.run(debug=True)