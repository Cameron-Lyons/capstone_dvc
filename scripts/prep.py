import os
import shutil
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from deltas import add_year_deltas


def parse_price_cents(prices: pd.Series) -> pd.Series:
    dollars = prices.str.replace('$', '', regex=False).str.replace(',', '', regex=False).astype(float)
    return (dollars * 100).round().astype(int)


def _download_split_images(picture_urls: pd.Series, path_prefix: str) -> None:
    for i, image_url in picture_urls.iteritems():
        r = requests.get(image_url, stream=True)
        if r.status_code == 200:
            with open(f"{path_prefix}{i}.jpg", 'wb') as f:
                r.raw.decode_content = True
                shutil.copyfileobj(r.raw, f)

if __name__ == '__main__':
    df = pd.read_csv("../outputs/final_df.csv", low_memory=False)

    df['calendar_updated'] = pd.to_datetime(df['calendar_updated'])
    df['first_review'] = pd.to_datetime(df['first_review'], errors='coerce')
    df['last_review'] = pd.to_datetime(df['last_review'], errors='coerce')
    df['host_since'] = pd.to_datetime(df['host_since'], errors='coerce')

    df = df.dropna(subset=['price','first_review','last_review','host_since'])

    data_2020 = [col for col in df.columns if '_0' in col]
    data_2019 = [col for col in df.columns if 'P00' in col or 'H00' in col]
    add_year_deltas(df, data_2020, data_2019)


    X = df.drop(['price', 'id', 'listing_url', 'scrape_id',
                'last_scraped',
                'host_id', 'host_url', 'host_name',
                'host_thumbnail_url', 'host_picture_url', 'calendar_last_scraped',
                ], axis=1)

    for col in ('calendar_updated', 'host_since', 'first_review', 'last_review'):
        X[col] = pd.to_numeric(pd.to_datetime(X[col]))

    y = parse_price_cents(df['price'])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    X_train, X_dev, y_train, y_dev = train_test_split(X_train, y_train, test_size=0.2, random_state=0)

    for split_name in ('train', 'dev', 'test'):
        os.makedirs(f'../outputs/images/{split_name}', exist_ok=True)

    splits = (
        ('train', X_train, y_train, '../outputs/images/train/'),
        ('dev', X_dev, y_dev, '../outputs/images/dev/'),
        ('test', X_test, y_test, '../outputs/images/test'),
    )
    for split_name, split_x, split_y, img_prefix in splits:
        _download_split_images(split_x["picture_url"], img_prefix)
        split_x.drop(['picture_url'], axis=1, inplace=True)
        split_x.to_csv(f"../outputs/X_{split_name}.csv", index=False)
        split_y.to_csv(f"../outputs/y_{split_name}.csv", index=False)

    print(X_test.head())
