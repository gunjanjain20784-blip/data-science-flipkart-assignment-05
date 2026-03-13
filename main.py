from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("flipkart_model_joblib")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/predict")
def project():
    return render_template("project.html")


@app.route("/predict", methods=["POST"])
def predict():

    rating = float(request.form["rating"])
    reviews = int(request.form["reviews"])
    price = float(request.form["price"])

    # Convert input to numpy array
    data = np.array([[rating, reviews, price]])

    prediction = model.predict(data)

    return render_template("project.html", prediction=round(prediction[0],2))


if __name__ == "__main__":
    app.run(debug=True)