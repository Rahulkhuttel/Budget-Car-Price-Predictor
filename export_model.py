import joblib
import car_price_pred as cp

joblib.dump({
    'model':cp.model,
    'enc':cp.enc,
    'scaler':cp.scaler,
    'cat':cp.cat,
    'num':cp.num,
    'binary':cp.binary
}, 'car_price_pred.joblib')

print(f'Saved -> car_price_pred.joblib')