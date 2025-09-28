Title: Time Series Analysis and Forecasting with ARIMA in Python

URL Source: http://medium.com/datainc/time-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa

Published Time: 2023-11-03T07:18:54Z

Markdown Content:
Time Series Analysis and Forecasting with ARIMA in Python | by Divyesh Bhatt | The ML Classroom | Medium

===============

[Sitemap](http://medium.com/sitemap/sitemap.xml)

[Open in app](https://rsci.app.link/?%24canonical_url=https%3A%2F%2Fmedium.com%2Fp%2Faa22694b3aaa&%7Efeature=LoOpenInAppButton&%7Echannel=ShowPostUnderCollection&%7Estage=mobileNavBar&source=post_page---top_nav_layout_nav-----------------------------------------)

Sign up

[Sign in](http://medium.com/m/signin?operation=login&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Ftime-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa&source=post_page---top_nav_layout_nav-----------------------global_nav------------------)

[](http://medium.com/?source=post_page---top_nav_layout_nav-----------------------------------------)

[Write](http://medium.com/m/signin?operation=register&redirect=https%3A%2F%2Fmedium.com%2Fnew-story&source=---top_nav_layout_nav-----------------------new_post_topnav------------------)

[Search](http://medium.com/search?source=post_page---top_nav_layout_nav-----------------------------------------)

Sign up

[Sign in](http://medium.com/m/signin?operation=login&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Ftime-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa&source=post_page---top_nav_layout_nav-----------------------global_nav------------------)

![Image 5](https://miro.medium.com/v2/resize:fill:64:64/1*dmbNkD5D-u45r44go_cf0g.png)

[The ML Classroom ----------------](https://medium.com/datainc?source=post_page---publication_nav-9e3def070d6e-aa22694b3aaa---------------------------------------)

·
Follow publication

[![Image 6: The ML Classroom](https://miro.medium.com/v2/resize:fill:76:76/1*ClwPFSyxDyDcOUglB0sJjA.jpeg)](https://medium.com/datainc?source=post_page---post_publication_sidebar-9e3def070d6e-aa22694b3aaa---------------------------------------)
It is a capital mistake to theorize before one has data.

Follow publication

Top highlight

Time Series Analysis and Forecasting with ARIMA in Python
=========================================================

[![Image 7: Divyesh Bhatt](https://miro.medium.com/v2/resize:fill:64:64/1*bJe8QgFqC5YhgxYkhEU9Wg.jpeg)](http://medium.com/@dbhatt245?source=post_page---byline--aa22694b3aaa---------------------------------------)

[Divyesh Bhatt](http://medium.com/@dbhatt245?source=post_page---byline--aa22694b3aaa---------------------------------------)

Follow

4 min read

·

Nov 3, 2023

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fvote%2Fdatainc%2Faa22694b3aaa&operation=register&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Ftime-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa&user=Divyesh+Bhatt&userId=d3c8bf4fe92f&source=---header_actions--aa22694b3aaa---------------------clap_footer------------------)

77

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2Faa22694b3aaa&operation=register&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Ftime-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa&source=---header_actions--aa22694b3aaa---------------------bookmark_footer------------------)

[Listen](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2Fplans%3Fdimension%3Dpost_audio_button%26postId%3Daa22694b3aaa&operation=register&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Ftime-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa&source=---header_actions--aa22694b3aaa---------------------post_audio_button------------------)

Share

Time series forecasting is a crucial area of machine learning that predicts future points in a series based on past data. It is especially common in economics, weather forecasting, and capacity planning, but it is applicable in many other fields. Today, we’ll walk through an example of time series analysis and forecasting using the ARIMA model in Python.

Understanding ARIMA
-------------------

ARIMA stands for AutoRegressive Integrated Moving Average. It is a class of models that captures a suite of different standard temporal structures in time series data. Before we apply ARIMA, we need to ensure that the series is stationary, which involves checking if its statistical properties such as mean, variance, and autocorrelation are constant over time.

The Data
--------

We are using a dataset that represents the daily total female births in California in 1959, which is commonly used as an example in time series analysis.

Preliminary Analysis
--------------------

We start by loading the data and plotting the time series:

import pandas as pd

import matplotlib.pyplot as plt

# Load the dataset

data = pd.read_csv('daily-total-female-births-CA.csv')

data['date'] = pd.to_datetime(data['date'])

data.set_index('date', inplace=True)

# Plot the time series

plt.plot(data['births'])

plt.title('Daily Total Female Births in California')

plt.xlabel('Date')

plt.ylabel('Number of births')

plt.show()
The plot helps us visualize the data and provides initial insights into its properties, like trends and seasonality.

Press enter or click to view image in full size

![Image 8](https://miro.medium.com/v2/resize:fit:700/1*mvH9pCswD7ryT0aRM6xdmA.jpeg)

The plot helps us visualize the data and provides initial insights into its properties, like trends and seasonality.

Testing for Stationarity
------------------------

Next, we use the Augmented Dickey-Fuller (ADF) test to check for stationarity:

from statsmodels.tsa.stattools import adfuller

adf_test = adfuller(data['births'])

# Output the results

print('ADF Statistic: %f' % adf_test[0])

print('p-value: %f' % adf_test[1])ADF Statistic: -4.808291

p-value: 0.000052
A p-value below 0.05 indicates stationarity, and our data meets this criterion, so we do not need to difference it.

Finding ARIMA Parameters
------------------------

We use the Autocorrelation Function (ACF) and Partial Autocorrelation Function (PACF) plots to find the ARIMA parameters.

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

plot_acf(data['births'], lags=40)

plot_pacf(data['births'], lags=40)

plt.show()

![Image 9](https://miro.medium.com/v2/resize:fit:568/1*iDpR84pxQey7JJMU8cZnyA.jpeg)

These plots suggest that an ARIMA(1, 0, 1) model may be a good starting point.

Building the ARIMA Model
------------------------

from statsmodels.tsa.arima.model import ARIMA

model = ARIMA(data['births'], order=(1, 0, 1))

model_fit = model.fit()
Training and Forecasting
------------------------

We train the model on the data and perform a forecast.

forecast = model_fit.get_forecast(steps=30)
Then we visualize the forecast alongside the historical data.

Model Evaluation
----------------

To assess the model, we perform a retrospective forecast.

from sklearn.metrics import mean_squared_error

# Split the data into train and test

train_size = int(len(data) * 0.8)

train, test = data[0:train_size], data[train_size:len(data)]

# Fit the ARIMA model on the training dataset

model_train = ARIMA(train['births'], order=(1, 0, 1))

model_train_fit = model_train.fit()

# Forecast on the test dataset

test_forecast = model_train_fit.get_forecast(steps=len(test))

test_forecast_series = pd.Series(test_forecast.predicted_mean, index=test.index)

# Calculate the mean squared error

mse = mean_squared_error(test['births'], test_forecast_series)

rmse = mse**0.5

# Create a plot to compare the forecast with the actual test data

plt.figure(figsize=(14,7))

plt.plot(train['births'], label='Training Data')

plt.plot(test['births'], label='Actual Data', color='orange')

plt.plot(test_forecast_series, label='Forecasted Data', color='green')

plt.fill_between(test.index, 

 test_forecast.conf_int().iloc[:, 0], 

 test_forecast.conf_int().iloc[:, 1], 

 color='k', alpha=.15)

plt.title('ARIMA Model Evaluation')

plt.xlabel('Date')

plt.ylabel('Number of Births')

plt.legend()

plt.show()

print('RMSE:', rmse)RMSE: 6.970853456222879

Press enter or click to view image in full size

![Image 10](https://miro.medium.com/v2/resize:fit:700/1*Sq7agaCvf78y_rslscR1YA.jpeg)

The retrospective forecast (backtest) compares the forecasted data against the actual data in the test set. The Root Mean Squared Error (RMSE) of the forecast is approximately 6.97 births.

Get Divyesh Bhatt’s stories in your inbox
-----------------------------------------

Join Medium for free to get updates from this writer.

Subscribe

Subscribe

The plot shows the training data, the actual values from the test set (in orange), and the forecasted values (in green), with the 95% confidence interval shown as the shaded area. The model appears to capture the central tendency of the series but does not capture any potential within-sample variability, which is not surprising given that ARIMA models are often more suited for data with trends or seasonality, which this series does not appear to exhibit.

The RMSE gives an indication of the forecast accuracy, with lower values indicating better fit. Whether this level of error is acceptable depends on the specific context in which the model is being used.

Conclusion
----------

ARIMA models are a powerful tool for time series forecasting. By understanding the underlying patterns in the time series data and using statistical tests and plots to determine the model parameters, we can build a model that provides accurate and reliable forecasts.

**This outline can be expanded upon with additional details and insights specific to the dataset and the results of the analysis.**

[Arima Model](http://medium.com/tag/arima-model?source=post_page-----aa22694b3aaa---------------------------------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fvote%2Fdatainc%2Faa22694b3aaa&operation=register&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Ftime-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa&user=Divyesh+Bhatt&userId=d3c8bf4fe92f&source=---footer_actions--aa22694b3aaa---------------------clap_footer------------------)

77

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fvote%2Fdatainc%2Faa22694b3aaa&operation=register&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Ftime-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa&user=Divyesh+Bhatt&userId=d3c8bf4fe92f&source=---footer_actions--aa22694b3aaa---------------------clap_footer------------------)

77

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2Faa22694b3aaa&operation=register&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Ftime-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa&source=---footer_actions--aa22694b3aaa---------------------bookmark_footer------------------)

[![Image 11: The ML Classroom](https://miro.medium.com/v2/resize:fill:96:96/1*ClwPFSyxDyDcOUglB0sJjA.jpeg)](https://medium.com/datainc?source=post_page---post_publication_info--aa22694b3aaa---------------------------------------)

[![Image 12: The ML Classroom](https://miro.medium.com/v2/resize:fill:128:128/1*ClwPFSyxDyDcOUglB0sJjA.jpeg)](https://medium.com/datainc?source=post_page---post_publication_info--aa22694b3aaa---------------------------------------)

Follow

[Published in The ML Classroom -----------------------------](https://medium.com/datainc?source=post_page---post_publication_info--aa22694b3aaa---------------------------------------)

[6 followers](http://medium.com/datainc/followers?source=post_page---post_publication_info--aa22694b3aaa---------------------------------------)

·[Last published Mar 21, 2024](http://medium.com/datainc/probability-caliberation-on-imbalanced-data-792e3add4efa?source=post_page---post_publication_info--aa22694b3aaa---------------------------------------)

It is a capital mistake to theorize before one has data.

Follow

[![Image 13: Divyesh Bhatt](https://miro.medium.com/v2/resize:fill:96:96/1*bJe8QgFqC5YhgxYkhEU9Wg.jpeg)](http://medium.com/@dbhatt245?source=post_page---post_author_info--aa22694b3aaa---------------------------------------)

[![Image 14: Divyesh Bhatt](https://miro.medium.com/v2/resize:fill:128:128/1*bJe8QgFqC5YhgxYkhEU9Wg.jpeg)](http://medium.com/@dbhatt245?source=post_page---post_author_info--aa22694b3aaa---------------------------------------)

Follow

[Written by Divyesh Bhatt ------------------------](http://medium.com/@dbhatt245?source=post_page---post_author_info--aa22694b3aaa---------------------------------------)

[109 followers](http://medium.com/@dbhatt245/followers?source=post_page---post_author_info--aa22694b3aaa---------------------------------------)

·[290 following](http://medium.com/@dbhatt245/following?source=post_page---post_author_info--aa22694b3aaa---------------------------------------)

AI/ ML Practitioner

Follow

No responses yet
----------------

[](https://policy.medium.com/medium-rules-30e5502c4eb4?source=post_page---post_responses--aa22694b3aaa---------------------------------------)

![Image 15](https://miro.medium.com/v2/resize:fill:32:32/1*dmbNkD5D-u45r44go_cf0g.png)

Write a response

[What are your thoughts?](http://medium.com/m/signin?operation=register&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Ftime-series-analysis-and-forecasting-with-arima-in-python-aa22694b3aaa&source=---post_responses--aa22694b3aaa---------------------respond_sidebar------------------)

Cancel

Respond

More from Divyesh Bhatt and The ML Classroom
--------------------------------------------

![Image 16: Understanding the Jacobian Matrix and Determinant in Machine Learning](https://miro.medium.com/v2/resize:fit:679/format:webp/0*zcrrOh3AqLvEZ2yA)

[![Image 17: Divyesh Bhatt](https://miro.medium.com/v2/resize:fill:20:20/1*bJe8QgFqC5YhgxYkhEU9Wg.jpeg)](http://medium.com/@dbhatt245?source=post_page---author_recirc--aa22694b3aaa----0---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[Divyesh Bhatt](http://medium.com/@dbhatt245?source=post_page---author_recirc--aa22694b3aaa----0---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[Understanding the Jacobian Matrix and Determinant in Machine Learning --------------------------------------------------------------------- ### The Jacobian matrix and determinant are fundamental mathematical concepts that play a crucial role in understanding the relationships…](http://medium.com/@dbhatt245/understanding-the-jacobian-matrix-and-determinant-in-machine-learning-298355ab0cb8?source=post_page---author_recirc--aa22694b3aaa----0---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

Jun 17, 2023

[](http://medium.com/@dbhatt245/understanding-the-jacobian-matrix-and-determinant-in-machine-learning-298355ab0cb8?source=post_page---author_recirc--aa22694b3aaa----0---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2F298355ab0cb8&operation=register&redirect=https%3A%2F%2Fmedium.com%2F%40dbhatt245%2Funderstanding-the-jacobian-matrix-and-determinant-in-machine-learning-298355ab0cb8&source=---author_recirc--aa22694b3aaa----0-----------------bookmark_preview----53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

![Image 18: Probability Caliberation On Imbalanced Data](https://miro.medium.com/v2/resize:fit:679/format:webp/86f133e4424c43290199ce3727b65dccd9b29f2f1e6c8257a6abb6d021f45020)

[![Image 19: The ML Classroom](https://miro.medium.com/v2/resize:fill:20:20/1*ClwPFSyxDyDcOUglB0sJjA.jpeg)](https://medium.com/datainc?source=post_page---author_recirc--aa22694b3aaa----1---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

In

[The ML Classroom](https://medium.com/datainc?source=post_page---author_recirc--aa22694b3aaa----1---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

by

[Divyesh Bhatt](http://medium.com/@dbhatt245?source=post_page---author_recirc--aa22694b3aaa----1---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[Probability Caliberation On Imbalanced Data ------------------------------------------- ### Probability calibration is a technique used in machine learning to adjust the predicted probabilities of a classification model so that…](http://medium.com/datainc/probability-caliberation-on-imbalanced-data-792e3add4efa?source=post_page---author_recirc--aa22694b3aaa----1---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

Mar 21, 2024

[](http://medium.com/datainc/probability-caliberation-on-imbalanced-data-792e3add4efa?source=post_page---author_recirc--aa22694b3aaa----1---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2F792e3add4efa&operation=register&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Fprobability-caliberation-on-imbalanced-data-792e3add4efa&source=---author_recirc--aa22694b3aaa----1-----------------bookmark_preview----53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

![Image 20: Classification : ROC vs PR Scores](https://miro.medium.com/v2/resize:fit:679/format:webp/0*SyRDh74ntVbjYgIl)

[![Image 21: The ML Classroom](https://miro.medium.com/v2/resize:fill:20:20/1*ClwPFSyxDyDcOUglB0sJjA.jpeg)](https://medium.com/datainc?source=post_page---author_recirc--aa22694b3aaa----2---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

In

[The ML Classroom](https://medium.com/datainc?source=post_page---author_recirc--aa22694b3aaa----2---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

by

[Divyesh Bhatt](http://medium.com/@dbhatt245?source=post_page---author_recirc--aa22694b3aaa----2---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[Classification: ROC vs PR Scores -------------------------------- ### As a machine learning practitioner, you may often come across the terms ROC and PR scores. These scores are used to evaluate the…](http://medium.com/datainc/classification-roc-vs-pr-scores-d4be5fbebed3?source=post_page---author_recirc--aa22694b3aaa----2---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

Mar 22, 2023

[](http://medium.com/datainc/classification-roc-vs-pr-scores-d4be5fbebed3?source=post_page---author_recirc--aa22694b3aaa----2---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2Fd4be5fbebed3&operation=register&redirect=https%3A%2F%2Fmedium.com%2Fdatainc%2Fclassification-roc-vs-pr-scores-d4be5fbebed3&source=---author_recirc--aa22694b3aaa----2-----------------bookmark_preview----53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

![Image 22: A Deep Dive into Yann LeCun’s 1998 CNN Paper — Explained Simply with Examples](https://miro.medium.com/v2/resize:fit:679/format:webp/8e14c4381c6099d3ecf0f402666d596f5a6456be8a58343bf4d85acc567ba803)

[![Image 23: Divyesh Bhatt](https://miro.medium.com/v2/resize:fill:20:20/1*bJe8QgFqC5YhgxYkhEU9Wg.jpeg)](http://medium.com/@dbhatt245?source=post_page---author_recirc--aa22694b3aaa----3---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[Divyesh Bhatt](http://medium.com/@dbhatt245?source=post_page---author_recirc--aa22694b3aaa----3---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[A Deep Dive into Yann LeCun’s 1998 CNN Paper — Explained Simply with Examples ----------------------------------------------------------------------------- ### 🔖 Paper Title:](http://medium.com/@dbhatt245/a-deep-dive-into-yann-lecuns-1998-cnn-paper-explained-simply-with-examples-ff88c26f1154?source=post_page---author_recirc--aa22694b3aaa----3---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

May 21

[](http://medium.com/@dbhatt245/a-deep-dive-into-yann-lecuns-1998-cnn-paper-explained-simply-with-examples-ff88c26f1154?source=post_page---author_recirc--aa22694b3aaa----3---------------------53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2Fff88c26f1154&operation=register&redirect=https%3A%2F%2Fmedium.com%2F%40dbhatt245%2Fa-deep-dive-into-yann-lecuns-1998-cnn-paper-explained-simply-with-examples-ff88c26f1154&source=---author_recirc--aa22694b3aaa----3-----------------bookmark_preview----53bfceb3_e4d8_41ac_b4cb_80571e4ff18d--------------)

[See all from Divyesh Bhatt](http://medium.com/@dbhatt245?source=post_page---author_recirc--aa22694b3aaa---------------------------------------)

[See all from The ML Classroom](https://medium.com/datainc?source=post_page---author_recirc--aa22694b3aaa---------------------------------------)

Recommended from Medium
-----------------------

![Image 24: Time Series Episode 8: Real-world forecasting](https://miro.medium.com/v2/resize:fit:679/format:webp/0*kXy9vSf-bZ9eKSgK)

[![Image 25: Python in Plain English](https://miro.medium.com/v2/resize:fill:20:20/1*VA3oGfprJgj5fRsTjXp6fA@2x.png)](https://medium.com/python-in-plain-english?source=post_page---read_next_recirc--aa22694b3aaa----0---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

In

[Python in Plain English](https://medium.com/python-in-plain-english?source=post_page---read_next_recirc--aa22694b3aaa----0---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

by

[Vasilis Kalyvas](http://medium.com/@kalyvas.v?source=post_page---read_next_recirc--aa22694b3aaa----0---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[Time Series Episode 8: Real-world forecasting --------------------------------------------- ### Time to face some real “battles”](http://medium.com/python-in-plain-english/time-series-episode-8-real-world-forecasting-95c273619c38?source=post_page---read_next_recirc--aa22694b3aaa----0---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

May 21

[1](http://medium.com/python-in-plain-english/time-series-episode-8-real-world-forecasting-95c273619c38?source=post_page---read_next_recirc--aa22694b3aaa----0---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2F95c273619c38&operation=register&redirect=https%3A%2F%2Fpython.plainenglish.io%2Ftime-series-episode-8-real-world-forecasting-95c273619c38&source=---read_next_recirc--aa22694b3aaa----0-----------------bookmark_preview----549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

![Image 26: Time Series Analysis and Forecasting: Must-Know Questions and Answers for Data Science Interviews](https://miro.medium.com/v2/resize:fit:679/format:webp/1*uk0-1IvFw11Iet11E9X5lw.png)

[![Image 27: Ajit](https://miro.medium.com/v2/resize:fill:20:20/1*lZp_ymhRrTPKRcWKYyNReA.jpeg)](http://medium.com/@sajit9285?source=post_page---read_next_recirc--aa22694b3aaa----1---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[Ajit](http://medium.com/@sajit9285?source=post_page---read_next_recirc--aa22694b3aaa----1---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[Time Series Analysis and Forecasting: Must-Know Questions and Answers for Data Science Interviews ------------------------------------------------------------------------------------------------- ### Table of Contents](http://medium.com/@sajit9285/time-series-analysis-and-forecasting-must-know-questions-and-answers-for-data-science-interviews-1a1e1b4a1b1c?source=post_page---read_next_recirc--aa22694b3aaa----1---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

May 2

[](http://medium.com/@sajit9285/time-series-analysis-and-forecasting-must-know-questions-and-answers-for-data-science-interviews-1a1e1b4a1b1c?source=post_page---read_next_recirc--aa22694b3aaa----1---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2F1a1e1b4a1b1c&operation=register&redirect=https%3A%2F%2Fmedium.com%2F%40sajit9285%2Ftime-series-analysis-and-forecasting-must-know-questions-and-answers-for-data-science-interviews-1a1e1b4a1b1c&source=---read_next_recirc--aa22694b3aaa----1-----------------bookmark_preview----549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

![Image 28: Evaluating Time Series Models for Real-World Forecasting: A Practical Comparison](https://miro.medium.com/v2/resize:fit:679/format:webp/1*LfqfA4ZPMVjxrqbXiNYBBA.png)

[![Image 29: Karan_bhutani](https://miro.medium.com/v2/resize:fill:20:20/1*Mq04cTzlVrfUSLN6JkTIEQ.jpeg)](http://medium.com/@karanbhutani477?source=post_page---read_next_recirc--aa22694b3aaa----0---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[Karan_bhutani](http://medium.com/@karanbhutani477?source=post_page---read_next_recirc--aa22694b3aaa----0---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[Evaluating Time Series Models for Real-World Forecasting: A Practical Comparison -------------------------------------------------------------------------------- ### Time series forecasting is both an art and a science. With a myriad of modeling approaches — from old-school statistical models to…](http://medium.com/@karanbhutani477/evaluating-time-series-models-for-real-world-forecasting-a-practical-comparison-5c9622618715?source=post_page---read_next_recirc--aa22694b3aaa----0---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

May 1

[1](http://medium.com/@karanbhutani477/evaluating-time-series-models-for-real-world-forecasting-a-practical-comparison-5c9622618715?source=post_page---read_next_recirc--aa22694b3aaa----0---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2F5c9622618715&operation=register&redirect=https%3A%2F%2Fmedium.com%2F%40karanbhutani477%2Fevaluating-time-series-models-for-real-world-forecasting-a-practical-comparison-5c9622618715&source=---read_next_recirc--aa22694b3aaa----0-----------------bookmark_preview----549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

![Image 30: Transformers for Financial Time Series Forecasting: A Practical Python Guide](https://miro.medium.com/v2/resize:fit:679/format:webp/1*g6dlsQzUT1SH3MfFGsSBqw.png)

[![Image 31: Pape](https://miro.medium.com/v2/resize:fill:20:20/1*a7kzaz5UaVuLaMZiWZyF6A.jpeg)](http://medium.com/@pape14?source=post_page---read_next_recirc--aa22694b3aaa----1---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[Pape](http://medium.com/@pape14?source=post_page---read_next_recirc--aa22694b3aaa----1---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[Transformers for Financial Time Series Forecasting: A Practical Python Guide ---------------------------------------------------------------------------- ### Financial markets are a fascinating beast: a complex, noisy, and often chaotic system where traditional forecasting models frequently hit a…](http://medium.com/@pape14/transformers-for-financial-time-series-forecasting-a-practical-python-guide-3dfca59dba61?source=post_page---read_next_recirc--aa22694b3aaa----1---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

Aug 28

[](http://medium.com/@pape14/transformers-for-financial-time-series-forecasting-a-practical-python-guide-3dfca59dba61?source=post_page---read_next_recirc--aa22694b3aaa----1---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2F3dfca59dba61&operation=register&redirect=https%3A%2F%2Fmedium.com%2F%40pape14%2Ftransformers-for-financial-time-series-forecasting-a-practical-python-guide-3dfca59dba61&source=---read_next_recirc--aa22694b3aaa----1-----------------bookmark_preview----549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

![Image 32: Why So Many Time Series Models Fail in Practice](https://miro.medium.com/v2/resize:fit:679/format:webp/1*tkGz-g_hjsRzylYRKeiZxw.png)

[![Image 33: James M.](https://miro.medium.com/v2/resize:fill:20:20/1*AOy3H_xyPwHrTxYNXkr7Mw.png)](http://medium.com/@data_science_content?source=post_page---read_next_recirc--aa22694b3aaa----2---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[James M.](http://medium.com/@data_science_content?source=post_page---read_next_recirc--aa22694b3aaa----2---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[Why So Many Time Series Models Fail in Practice ----------------------------------------------- ### Over the years, I’ve seen time series forecasting go wrong in more ways than I can count. The funny part is that the models themselves…](http://medium.com/@data_science_content/time-series-forecasting-pitfalls-of-the-layman-data-scientist-99bca7f7de41?source=post_page---read_next_recirc--aa22694b3aaa----2---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

Aug 28

[](http://medium.com/@data_science_content/time-series-forecasting-pitfalls-of-the-layman-data-scientist-99bca7f7de41?source=post_page---read_next_recirc--aa22694b3aaa----2---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2F99bca7f7de41&operation=register&redirect=https%3A%2F%2Fmedium.com%2F%40data_science_content%2Ftime-series-forecasting-pitfalls-of-the-layman-data-scientist-99bca7f7de41&source=---read_next_recirc--aa22694b3aaa----2-----------------bookmark_preview----549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

![Image 34: Automating Data Science Workflows with Python and Airflow](https://miro.medium.com/v2/resize:fit:679/format:webp/1*c-4-I0IWTDejH4B34uQmVQ.jpeg)

[![Image 35: The Pythoneers](https://miro.medium.com/v2/resize:fill:20:20/1*cwlpT_-EPnUAgQxQRVZAvQ.png)](https://medium.com/pythoneers?source=post_page---read_next_recirc--aa22694b3aaa----3---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

In

[The Pythoneers](https://medium.com/pythoneers?source=post_page---read_next_recirc--aa22694b3aaa----3---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

by

[Maximilian Oliver](http://medium.com/@maximilianoliver25?source=post_page---read_next_recirc--aa22694b3aaa----3---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[Automating Data Science Workflows with Python and Airflow --------------------------------------------------------- ### How I streamlined my entire data pipeline with automation.](http://medium.com/pythoneers/automating-data-science-workflows-with-python-and-airflow-2dc543c53d13?source=post_page---read_next_recirc--aa22694b3aaa----3---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

Sep 19

[](http://medium.com/pythoneers/automating-data-science-workflows-with-python-and-airflow-2dc543c53d13?source=post_page---read_next_recirc--aa22694b3aaa----3---------------------549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[](http://medium.com/m/signin?actionUrl=https%3A%2F%2Fmedium.com%2F_%2Fbookmark%2Fp%2F2dc543c53d13&operation=register&redirect=https%3A%2F%2Fmedium.com%2Fpythoneers%2Fautomating-data-science-workflows-with-python-and-airflow-2dc543c53d13&source=---read_next_recirc--aa22694b3aaa----3-----------------bookmark_preview----549f1c6d_5402_46d4_b1f9_09d7fa1b6b28--------------)

[See more recommendations](http://medium.com/?source=post_page---read_next_recirc--aa22694b3aaa---------------------------------------)

[Help](https://help.medium.com/hc/en-us?source=post_page-----aa22694b3aaa---------------------------------------)

[Status](https://status.medium.com/?source=post_page-----aa22694b3aaa---------------------------------------)

[About](http://medium.com/about?autoplay=1&source=post_page-----aa22694b3aaa---------------------------------------)

[Careers](http://medium.com/jobs-at-medium/work-at-medium-959d1a85284e?source=post_page-----aa22694b3aaa---------------------------------------)

[Press](mailto:pressinquiries@medium.com)

[Blog](https://blog.medium.com/?source=post_page-----aa22694b3aaa---------------------------------------)

[Privacy](https://policy.medium.com/medium-privacy-policy-f03bf92035c9?source=post_page-----aa22694b3aaa---------------------------------------)

[Rules](https://policy.medium.com/medium-rules-30e5502c4eb4?source=post_page-----aa22694b3aaa---------------------------------------)

[Terms](https://policy.medium.com/medium-terms-of-service-9db0094a1e0f?source=post_page-----aa22694b3aaa---------------------------------------)

[Text to speech](https://speechify.com/medium?source=post_page-----aa22694b3aaa---------------------------------------)
