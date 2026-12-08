import pandas as pd
import numpy as np
import joblib
from flask import Flask,request,render_template

saved = joblib.load('car_price_pred.joblib')
model = saved['model']
enc = saved['enc']
scaler = saved['scaler']
cat = saved['cat']
num = saved['num']
binary = saved['binary']

app = Flask(__name__)

def transmission (a):
    if a == 'Automatic':
        return 0
    else:
        return 1

def seller(a):
    if a == 'Dealer':
        return 1
    elif a == 'Individual':
        return 2
    else:
        return 3

@app.route('/', methods = ['GET','POST'])
def home():
    price = None
    if request.method == 'POST':
        f = request.form

        car_info = pd.DataFrame([
            {
                'brand':f['brand'],
                'model':f['model'],
                'vehicle_age':int(f['vehicle_age']),
                'km_driven':int(f['km_driven']),
                'seller_type':seller(f['seller_type']),
                'fuel_type':f['fuel_type'],
                'transmission_type':transmission(f['transmission_type']),
                'mileage':float(f['mileage']),
                'engine':int(f['engine']),
                'max_power':float(f['max_power']),
                'seats':int(f['seats'])
            }
        ])

        def glue(cat_part,num_part,x_part):
            return pd.concat([
                pd.DataFrame(cat_part,columns=enc.get_feature_names_out()),
                pd.DataFrame(num_part,columns=num),
                x_part[binary]],axis=1)

        ready = glue(enc.transform(car_info[cat]),scaler.transform(car_info[num]),car_info)

        price = int(round(float(np.exp(model.predict(ready)[0]))))
    
    return render_template('index.html', price = price)

if __name__ == '__main__':
    app.run(debug=True)