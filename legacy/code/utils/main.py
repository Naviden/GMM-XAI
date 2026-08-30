import pandas as pd
# from code.utils.functions import *
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import category_encoders as ce #pip install category_encoders
import importlib
import functions_old as functions
from ucimlrepo import fetch_ucirepo





plt.rcParams['figure.figsize'] = [15, 6]
random_state = 42
should_be_cats = []
classifier_name = 'RandomForestClassifier'
query_index= 4
data_name = 'breast_cancer'




temp = pd.read_csv('../../data/evaluation/breast_cancer_clean.csv')
X = temp[temp.columns[:-1]]
temp.head()
y = pd.DataFrame(temp['recurrence events'])
y = y.astype(str)
y.columns = ['target']
assert isinstance(X, pd.DataFrame) and isinstance(y, pd.DataFrame), 'both X and y should be pandas Dataframe'
feature_names = X.columns
target_names = y['target'].astype(str).unique().tolist()

target_name = y.columns[0]

def check_data_format(X, y):
    assert isinstance(X, pd.DataFrame) and isinstance(y, pd.DataFrame), 'both X and y should be pandas Dataframe'

check_data_format(X, y)


# Managing columns that should be categorical but currently are numerical
X = functions.col_2_str(X, should_be_cats)

X = functions.encode_dataset(X, encoder='onehot')


model, X_train, X_test, y_train, y_test, feature_names, target_names = functions.train_classifier(
    classifier_name,
    X, 
    y, 
    target_name
)




X_orig = X.copy()

scaler = MinMaxScaler()

X_trans = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

temp = X_trans.copy()
temp[target_name] = y
temp.to_csv(f'../../artifacts/{data_name}_input_data.csv', index=False)

pred = model.predict(X_orig)
X_trans_2 = X_trans.copy()
X_trans_2['pred'] = pred
X_trans_2['true_class'] = y[target_name].values


# adding predict proba for each class
predprob = pd.DataFrame(model.predict_proba(X))
predprob.columns = model.classes_

X_trans_2 = pd.concat([X_trans_2.reset_index(drop=True), predprob], axis=1)



gen_data = functions.new_exp_by_class(model,
                          X_trans_2,
                          X_orig,
                          X_trans,
                          target_names,
                          query_index= query_index,
                          feature_names=feature_names,
                          X_test_0=X_test,
                          y_test_0=y_test,
                          weighted=True,
                          data_name=data_name)


gen_data = functions.new_exp(model,
                          X_trans_2,
                          X_orig,
                          X_trans,
                          target_names,
                          query_index= query_index,
                          feature_names=feature_names,
                          X_test_0=X_test,
                          y_test_0=y_test,
                          weighted=True,
                          data_name=data_name)



