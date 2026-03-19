from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.pipeline import Pipeline
from mlops_zoomcamp.prep import get_prep
from mlops_zoomcamp.utils.io import load_config

def get_pipeline(cat_col,num_col):
    prep = get_prep(cat_col, num_col)
    model = BaggingClassifier(estimator=DecisionTreeClassifier(max_depth = 8),n_estimators=190)
    full_pipe = Pipeline([
    ("prep",prep),
    ("model",model)
])
    return full_pipe

def main():
    config = load_config()
    cat_cols = config['features']['categorical']
    num_cols = config['features']['numerical']
    pipeline = get_pipeline(cat_cols,num_cols)
    print("Pipeline initialized!")
    return pipeline

if __name__ == "__main__":
    main()