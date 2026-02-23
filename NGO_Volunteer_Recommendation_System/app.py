from flask import Flask, render_template, request
import os

from model import train_model, predict_skill


app = Flask(__name__)

# Train model once at startup (small dataset, fast)
DATA_PATH = os.path.join(os.path.dirname(__file__), 'dataset.csv')
MODEL = train_model(DATA_PATH)


@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        skill = request.form.get('skill', '').strip()
        if skill:
            result = predict_skill(MODEL, skill)
    return render_template('index.html', result=result)


if __name__ == '__main__':
    # Use 0.0.0.0 only if you need external access; default is fine for local testing
    app.run(debug=True)
