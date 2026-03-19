from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from mlops_zoomcamp.utils.io import load_config
import yaml

def get_prep(cat_col,num_col):
    prep = ColumnTransformer(transformers=[
    ("num",StandardScaler(),num_col),
    ("cat",OneHotEncoder(),cat_col)
])
    return prep


def main():
    config = load_config()
    

    categorical = config['features']['categorical']
    numerical = config['features']['numerical']

    pipeline = get_prep(categorical,numerical)
    print("Preprocessing initialized!")

if __name__ == "__main__":
    main()