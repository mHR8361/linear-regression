import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# خواندن داده‌ها از فایل CSV (اطمینان حاصل کنید که فایل در مسیر جاری قرار دارد)
df = pd.read_csv("student_loan_train.csv")
# تبدیل دیتافریم به آرایه numpy برای پردازش عددی سریع‌تر
train_set = np.array(df)
# فرض شده ستون اول ویژگی x و ستون دوم برچسب y است
x_train , y_train = train_set[:,0] , train_set[:,1]

# رسم داده‌های آموزشی به صورت نقطه‌ای متصل ("o-" نقاط و خطوط بین آن‌ها)
plt.plot(x_train,y_train,"o-")

# تولید بازه‌ای از مقادیر x برای رسم یک خط نمونه
x = np.linspace(4,13,1000)
# پارامترهای نمونه‌ای برای خط (a شیب، b عرض از مبدا)
a , b = 80,10
y = a*x + b
# رسم خط نمونه‌ای با رنگ مشکی
plt.plot(x, y, c = "black")

# نمایش نمودار نهایی
plt.show()