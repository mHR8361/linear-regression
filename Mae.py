# وارد کردن کتابخانه‌های مورد نیاز
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# خواندن داده‌ها از فایل CSV (فایل باید در مسیر اجرا در دسترس باشد)
df = pd.read_csv("student_loan_train.csv")

# تبدیل دیتافریم به آرایه numpy برای پردازش عددی سریع‌تر
train_set = np.array(df)

# فرض شده ستون اول ویژگی x و ستون دوم برچسب y است
x_train , y_train = train_set[:,0] , train_set[:,1]

# تابع رگرسیون خطی ساده: y_hat = w1 * x + w0
def linear_regression(x,w1,w0):
    # ورودی: x (آرایه)، w1 و w0 (اعداد اسکالر)
    # خروجی: مقادیر پیش‌بینی‌شده y
    y_hat = (w1 * x) + w0
    return y_hat

# تابع محاسبه میانگین قدر مطلق خطا (MAE)
def mae(y_hat , y_train):
    # محاسبه میانگین قدر مطلق اختلاف بین پیش‌بینی و مقدار واقعی
    loss_error = np.mean(np.abs(y_hat - y_train))
    return loss_error

# دامنه مقادیر شیب w1 برای ارزیابی (از -100 تا 250 به صورت 1000 نمونه)
w1 = np.linspace(-100,250,1000)
# مقدار ثابت w0 برای این جستجو
w0 = 0

# محاسبه loss برای هر مقدار w1 و ذخیره در لیست
loss = []
for w1i in w1:
    y_hat = linear_regression(x_train,w1i,w0)
    loss.append(float(mae(y_hat , y_train)))


# رسم نقطه و نمودار MAE نسبت به w1:
# نقطه مشخص‌شده نشان‌دهنده مقدار w1 با کمترین MAE است
plt.scatter(w1[np.argmin(loss)] , np.min(loss))
plt.plot(w1,loss)
plt.show()

# چاپ مقدار w1 حداقل‌کننده خطا و مقدار کمینه خطا (در صورت نیاز قابل فعال‌سازی)
# print(w1[np.argmin(loss)] , np.min(loss))