from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    if request.method == "POST":
        dist = float(request.form["distance"])
        speed = float(request.form["speed"])
        temp = float(request.form["temperature"])
        weight = float(request.form["weight"])

        input_data = np.array([[dist, speed, temp, weight]])
        scaled = scaler.transform(input_data)
        pred = model.predict(scaled)[0]

        pred_percent = round(pred, 2)

        return render_template("result.html", result=pred_percent)

    return render_template("predict.html")

if __name__ == "__main__":
    app.run(debug=True)
