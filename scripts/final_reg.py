import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from lightgbm import LGBMRegressor
import torch
import torchvision
import torchvision.transforms as transforms
from image_reg import Net
from joblib import dump, load
from deltas import add_year_deltas

TEXT_TARGETS = (
    ('description', 'desc', 'description'),
    ('neighborhood_overview', 'neigh', 'neighborhood'),
    ('host_about', 'host', 'host'),
)

if __name__ == '__main__':
    net = Net()
    net.load_state_dict(torch.load('../models/cnn'))

    transform = transforms.Compose(
        [transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    X_dev = pd.read_csv('../outputs/X_dev.csv')
    y_dev = pd.read_csv('../outputs/y_dev.csv')
    X_test = pd.read_csv('../outputs/X_test.csv')

    data_2020 = [col for col in X_dev.columns if '_0' in col]
    data_2019 = [col for col in X_dev.columns if 'P00' in col or 'H00' in col]
    add_year_deltas(X_dev, data_2020, data_2019)
    add_year_deltas(X_test, data_2020, data_2019)

    devset = torchvision.datasets.ImageFolder(root='../outputs/images/dev', transform=transform)

    devloader = torch.utils.data.DataLoader(devset, batch_size=4,
                                            shuffle=False, num_workers=2)

    testloader = torch.utils.data.DataLoader(devset, batch_size=4,
                                            shuffle=False, num_workers=2)

    X_dev['host_pred'] = net(devloader)
    X_test['host_pred'] = net(testloader)

    for col, short_name, label in TEXT_TARGETS:
        tfidf = TfidfVectorizer(stop_words='english')
        reg = load(f'../models/{short_name}_reg.joblib')
        dev_vec = tfidf.fit_transform(X_dev[col].replace(np.nan, ' '))
        print(f'Transformed train {label}')
        test_vec = tfidf.transform(X_test[col].replace(np.nan, ' '))
        print(f'Transformed test {label}')
        X_dev[f'{short_name}_pred'] = reg.predict(dev_vec)
        X_test[f'{short_name}_pred'] = reg.predict(test_vec)

    X_dev.drop(['description', 'neighborhood_overview', 'host_about'], axis=1, inplace=True)
    X_test.drop(['description', 'neighborhood_overview', 'host_about'], axis=1, inplace=True)

    enc = OneHotEncoder(handle_unknown='ignore')

    X_dev = enc.fit_transform(X_dev)
    X_test = enc.transform(X_test)

    def _train_and_dump(features, message, output_path):
        reg = LGBMRegressor(random_state=0).fit(features, y_dev)
        print(message)
        dump(reg, output_path)

    _train_and_dump(X_dev, 'Trained final model', '../models/final_reg_all.joblib')

    X_delta = X_dev.drop(columns=data_2019).drop(columns=data_2020)
    _train_and_dump(X_delta, 'Trained delta model', '../models/final_reg_no_2019.joblib')

    X_2020 = X_delta.drop(columns=[col for col in X_dev.columns if "delta_" in col])
    _train_and_dump(X_2020, 'Trained delta model', '../models/final_2020.joblib')
