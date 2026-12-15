from sklearn.feature_extraction.text import TfidfVectorizer
from lightgbm import LGBMRegressor
import pandas as pd
import numpy as np
from joblib import dump

TEXT_TARGETS = (
    ('description', 'desc', 'description'),
    ('neighborhood_overview', 'neigh', 'neighborhood'),
    ('host_about', 'host', 'host'),
)

if __name__ == '__main__':
    X_train = pd.read_csv("../outputs/X_train.csv")
    X_dev = pd.read_csv("../outputs/X_dev.csv")
    y_train = pd.read_csv("../outputs/y_train.csv")

    for col, short_name, label in TEXT_TARGETS:
        tfidf = TfidfVectorizer(stop_words='english')
        train_vec = tfidf.fit_transform(X_train[col].replace(np.nan, ' '))
        print(f'Transformed train {label}')
        dev_vec = tfidf.transform(X_dev[col].replace(np.nan, ' '))
        print(f'Transformed test {label}')
        reg = LGBMRegressor(random_state=0).fit(train_vec, y_train)
        X_train[f'{short_name}_pred'] = reg.predict(train_vec)
        X_dev[f'{short_name}_pred'] = reg.predict(dev_vec)
        print(f'Trained {short_name} regressor')
        dump(reg, f'../models/{short_name}_reg.joblib')
