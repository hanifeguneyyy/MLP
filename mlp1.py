import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import plot_confusion_matrix,classification_report
from sklearn.neural_network import MLPClassifier

import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix
import seaborn as sns 
import warnings
import matplotlib.cbook
warnings.filterwarnings("ignore",category=matplotlib.cbook.mplDeprecation)


import time
start_time = time.time()

# Load data
data=pd.read_csv('1.csv')
data.head()
data.columns =['sequential number','x acceleration','y acceleration','z acceleration','label'] 
X, y =data.values[:,1:4], data.values[:,4]
#print(X)
#print(y)
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20, random_state=42, shuffle=True)
sc_X = StandardScaler()



class_names = ['1','2','3','4','5','6','7']

# Create model object
clf = MLPClassifier(hidden_layer_sizes=(100,),activation='relu',
                    random_state=5,max_iter=100,
                    verbose=True)
clf.fit(X_train,y_train)
# Fit data onto the model
y_pred=clf.predict(X_test)
cm = confusion_matrix(y_true=y_test, y_pred=y_pred)
ax= plt.subplot()
sns.heatmap(cm, annot=True, ax = ax, fmt = 'g'); #annot=True to annotate cells
# labels, title and ticks
ax.set_xlabel('Predicted', fontsize=20)
ax.xaxis.set_label_position('top') 
#ax.xaxis.set_ticklabels(['ham', 'spam'], fontsize = 15)
ax.xaxis.tick_top()

ax.set_ylabel('True', fontsize=20)
#ax.yaxis.set_ticklabels(['spam', 'ham'], fontsize = 15)
plt.show()




print("--- %s seconds ---" % (time.time() - start_time))