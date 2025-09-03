import pickle
import numpy as np
from flask import Flask, render_template_string, request

# Load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Flask app
app = Flask(__name__)

# HTML Template
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Smart Service Classifier</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background: #f8f9fa; }
        .container { max-width: 600px; margin: auto; background: #fff; padding: 30px; 
                     border-radius: 10px; box-shadow: 0px 4px 8px rgba(0,0,0,0.1);}
        h1 { text-align: center; color: #333; }
        input[type=text] { width: 100%; padding: 10px; margin-top: 10px; 
                           border: 1px solid #ccc; border-radius: 5px; }
        button { background: #007bff; color: white; padding: 10px 20px; margin-top: 10px; 
                 border: none; border-radius: 5px; cursor: pointer; }
        button:hover { background: #0056b3; }
        .result { margin-top: 20px; padding: 15px; background: #e9ecef; border-radius: 8px; }
        ul { list-style-type: none; padding: 0; }
        li { padding: 5px 0; font-weight: bold; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Smart Service Classifier</h1>
        <form method="post">
            <label>Enter client inquiry:</label>
            <input type="text" name="text" required>
            <button type="submit">Classify</button>
        </form>

        {% if predictions %}
        <div class="result">
            <h3>Top Predictions:</h3>
            <ul>
                {% for label, score in predictions %}
                    <li>{{ label }} - {{ score }}%</li>
                {% endfor %}
            </ul>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    predictions = None
    if request.method == "POST":
        user_text = request.form["text"]
        X = vectorizer.transform([user_text])
        probs = model.predict_proba(X)[0]
        
        # Get top 3 predictions
        top_indices = np.argsort(probs)[::-1][:3]
        classes = model.classes_
        predictions = [(classes[i], round(probs[i]*100, 2)) for i in top_indices]

    return render_template_string(HTML_PAGE, predictions=predictions)

if __name__ == "__main__":
    app.run(debug=True)
