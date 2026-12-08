# 🚗 Budget Car Price Predictor

Hi! This is one of my first machine learning projects where I tried taking a model from a basic Python script all the way to a working web app. 

It predicts the estimated resale price of used budget cars in India based on details like brand, model, age, kilometers driven, fuel type, engine size, and power.

🔗 **Live Demo:** [Check out the live app here](https://budget-car-price-predictor.onrender.com/)

---

### 💡 Why I built this
While learning ML, I noticed luxury cars with huge price tags were skewing my regression predictions. To make the model more practical and accurate for everyday cars, I filtered the dataset to focus only on **10 popular budget brands** (Maruti, Hyundai, Honda, Mahindra, Toyota, Ford, Volkswagen, Renault, Tata, and Skoda).

### 🛠️ What I used & learned
* **Python & Pandas:** Filtering brands, and mapping categorical values.
* **Scikit-Learn:** Using `OneHotEncoder` for car brands/models, `StandardScaler` for numerical features, and training a `LinearRegression` model (with log transformation on prices to handle skewness).
* **Joblib:** Saving the trained model, encoder, and scaler so I didn't have to retrain on every request.
* **Flask, HTML & CSS:** Building a simple, clean web interface where users can select a brand and dynamically see matching models.

### 📁 Project Files
* `app.py` – The Flask backend that loads the saved model and handles predictions.
* `car_price_pred.py` – The script used to preprocess the data, train the model, and check MAE / R² scores.
* `car_price_pred.joblib` – Saved model pipeline (model + encoder + scaler).
* `templates/index.html` & `static/style.css` – Frontend form and styling.
* `requirements.txt` – Libraries needed to run the app.

### 🚀 How to run it locally
If you want to run this on your own machine:

1. Clone the repo:
   ```bash
   git clone https://github.com
   cd Budget-Car-Price-Predictor
   ```
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Flask app:
   ```bash
   python app.py
   ```
4. Open `http://127.0.0.1:5000` in your browser.

---

*Feedback and suggestions are always welcome as I'm still learning and improving!* 😊
