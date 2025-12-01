import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

df = pd.read_csv("student_loan_train.csv")
train_set = np.array(df)
x_train , y_train = train_set[:,0] , train_set[:,1]

plt.plot(x_train,y_train,"o-")

x = np.linspace(4,13,1000)
a , b = 80,10
y = a*x + b
plt.plot(x, y, c = "black")



plt.show()