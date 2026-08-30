#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import warnings
from functions import *
from ucimlrepo import fetch_ucirepo
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import importlib
import functions


# ## General setting

# In[2]:


warnings.filterwarnings("ignore", category=DeprecationWarning)
plt.rcParams['figure.figsize'] = [15, 6]
random_state = 42


# ## Prepare data

# In[3]:


rice_cammeo_and_osmancik = fetch_ucirepo(id=545) 
  
# data (as pandas dataframes) 
X = rice_cammeo_and_osmancik.data.features 
y = rice_cammeo_and_osmancik.data.targets 


# In[4]:


assert isinstance(X, pd.DataFrame) and isinstance(y, pd.DataFrame), 'both X and y should be pandas Dataframe'


# In[5]:


feature_names = X.columns
target_names = y['Class'].astype(str).unique().tolist()


# ## Training and Feature Importance

# In[6]:


X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    stratify=y,
                                                    random_state=random_state)

forest = RandomForestClassifier(random_state=random_state)
forest.fit(X_train, y_train)


# In[7]:


plot_importances(forest, X_test, y_test ,feature_names,  random_state=random_state)


# In[8]:


X_orig = X.copy()

scaler = MinMaxScaler()

X_trans = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)


# In[9]:


X_trans.head()


# In[10]:


temp = X_trans.copy()
temp['target'] = y
temp.to_csv('input_data.csv', index=False)


# In[11]:


pred = forest.predict(X_orig)
X_trans_2 = X_trans.copy()
X_trans_2['pred'] = pred
X_trans_2['true_class'] = y['Class'].values
#X_trans_2['pred_correct'] = X_trans_2['true_class'] == X_trans_2['pred']

# adding predict proba for each class
predprob = pd.DataFrame(forest.predict_proba(X))
predprob.columns = forest.classes_

X_trans_2 = pd.concat([X_trans_2.reset_index(drop=True), predprob], axis=1)

X_trans_2.head()


# ## Explanations

# In[12]:


importlib.reload(functions)
gen_data = functions.new_exp_by_class(forest,
                          X_trans_2,
                          X_orig,
                          X_trans,
                          #y,
                          target_names,
                          query_index= 4,
                          feature_names=feature_names,
                          X_test_0=X_test,
                          y_test_0=y_test,
                          weighted=True)


# In[13]:


importlib.reload(functions)
gen_data = functions.new_exp(forest,
                          X_trans_2,
                          X_orig,
                          X_trans,
                          target_names,
                          query_index= 4,
                          feature_names=feature_names,
                          X_test_0=X_test,
                          y_test_0=y_test,
                          weighted=True)


# In[ ]:




