from pandas import read_csv
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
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

# Step2: Load dataset
data = read_csv('1.csv')
data.head()
data.columns =['sequential number','x acceleration','y acceleration','z acceleration','label'] 
print(data.columns)


# # Step 3: Split the data in training and testing subsets
D=data.values
X = D[:,1:4]
y = D[:,4]
#X, y =data.values[:, 1:], data.values[:, 0]
print(y[0:5])
print(X[0:5])
X_tr, X_ts, y_tr, y_ts = train_test_split(X,y,test_size=0.1, random_state=42)
class_names = data.columns

# Step 4: Classifier training using Support Vector Machine 
clf = SVC()
clf.fit(X_tr,y_tr)
y_pred=clf.predict(X_ts)

cm = confusion_matrix(y_true=y_ts, y_pred=y_pred)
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


plt.show()
print("--- %s seconds ---" % (time.time() - start_time))