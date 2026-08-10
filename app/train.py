from .market_data import load_prices
from .features import add_features
from .model import train_one

def main():
    raw = load_prices(refresh=True)
    df = add_features(raw)
    # 'igold'/'isilver' are trained on the INR-priced india_gold24 / india_silver999
    # series (see features.py) so the Indian forecast is a real, independent model
    # rather than the international model's output relabelled.
    for asset in ['gold', 'silver', 'igold', 'isilver']:
        for horizon in [1, 7]:
            print(train_one(df, asset, horizon))
    print('Training complete')

if __name__ == '__main__':
    main()
