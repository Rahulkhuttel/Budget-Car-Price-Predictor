import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score


car = pd.read_csv('car_price_dataset.csv')

budget_brand = ['Maruti','Hyundai','Honda','Mahindra','Toyota','Ford','Volkswagen','Renault','Tata','Skoda']
budget_car = car[car['brand'].isin(budget_brand)].copy()


del budget_car['Unnamed: 0']
del budget_car['car_name']

budget_car['transmission_type'] = budget_car['transmission_type'].map({'Automatic':0,'Manual':1})
budget_car['seller_type'] = budget_car['seller_type'].map({'Dealer':1,'Individual':2,'Trustmark Dealer':3})


X = budget_car.drop(columns='selling_price')
y = np.log(budget_car['selling_price'])

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.3,random_state=42)

cat = ['brand','model','fuel_type']
num = ['vehicle_age','km_driven','mileage','engine','max_power','seats']
binary = ['seller_type','transmission_type']


enc = OneHotEncoder(drop='first' , handle_unknown='ignore' , sparse_output=False)
cat_train = enc.fit_transform(X_train[cat])
cat_test = enc.transform(X_test[cat])


scaler = StandardScaler()
num_train = scaler.fit_transform(X_train[num])
num_test = scaler.transform(X_test[num])


def glue(cat_part,num_part,x_part):
    return pd.concat([
        pd.DataFrame(cat_part,columns=enc.get_feature_names_out()),
        pd.DataFrame(num_part,columns=num),
        x_part[binary].reset_index(drop=True)],axis=1
        )

train = glue(cat_train,num_train,X_train)
test = glue(cat_test,num_test,X_test)


model = LinearRegression().fit(train,y_train)

pred = model.predict(test)
pred_actual = np.exp(pred)
y_test_actual = np.exp(y_test)

for a,b in zip(train.columns,model.coef_):
    print(f'{a:22s} : {b:8.2f}')

print(f'Intercept : {round(model.intercept_,2)}')

print(f'MAE : {round(mean_absolute_error(y_test_actual,pred_actual),2)}')
print(f'R2_Score : {round(r2_score(y_test_actual,pred_actual),2)}')


car_info = pd.DataFrame([
    {
        'brand':'Maruti',
        'model':'Ciaz',
        'vehicle_age':6,
        'km_driven':180000,
        'seller_type':3,
        'fuel_type':'Diesel',
        'transmission_type':1,
        'mileage':23,
        'engine':1288,
        'max_power':83.3,
        'seats':5
    }
])

ready = glue(enc.transform(car_info[cat]),scaler.transform(car_info[num]),car_info)

print(f'Price : {round(np.exp(model.predict(ready)[0]))}')
