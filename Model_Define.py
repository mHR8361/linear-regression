import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# خواندن داده‌ها از فایل CSV (فایل باید در همان پوشه یا با مسیر کامل در دسترس باشد)
df = pd.read_csv("student_loan_train.csv")
# تبدیل دیتافریم به آرایه numpy برای سهولت پردازش
train_set = np.array(df)
# فرض شده ستون اول ویژگی x و ستون دوم برچسب y است
x_train , y_train = train_set[:,0] , train_set[:,1]

# تابع رگرسیون خطی ساده: y_hat = w1 * x + w0
def linear_regression(x,w1,w0):
    # ورودی: x (آرایه)، w1 و w0 (اعداد اسکالر)
    # خروجی: مقادیر پیش‌بینی‌شده y
    y_hat = (w1 * x) + w0
    return y_hat

# مقداردهی تصادفی اولیه برای وزن‌ها (می‌توان برای تکرارپذیری از seed استفاده کرد)
w1 = np.random.rand()
w0 = np.random.rand()

# محاسبه پیش‌بینی‌ها با وزن‌های فعلی
y_hat = linear_regression(x_train,w1,w0)

# رسم نقاط داده‌های آموزشی و خط رگرسیون پیش‌بینی‌شده
plt.scatter(x_train,y_train)  # نقاط واقعی
plt.plot(x_train,y_hat)       # خط پیش‌بینی
plt.show()