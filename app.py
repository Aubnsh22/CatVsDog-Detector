from flask import Flask, render_template, request
import joblib
from features import extract_features
import os


app = Flask(__name__)


model = joblib.load("ai_vs_real_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        file = request.files.get('image')
        if file:
            filepath = "temp.jpg"
            file.save(filepath)

            features = extract_features(filepath)
            if features is not None:
                scaled_features = scaler.transform([features])
                response = model.predict(scaled_features)
                result = "REAL" if response == 0 else "Not Real"
            else:
                result = "Image Cant Be Processed, Use Another One (: "
            
            
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except:
                    pass
        else:
            result = "No Image was uploaded :( "
    return render_template("index.html", result=result)

if __name__ == "__main__":
    
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
    