from datasets import load_dataset
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

dataset = load_dataset("sckikit-learn/auto-mgp")
train_data = dataset['train']

data_dict = train_data.to_dict()
print(data_dict.keys())

y = data_dict['mpg']
x = data_dict['weight']

plt.figure(figsize=(7,4))
plt.scatter(x,y,alpha=0.4)
plt.title("Weight vs MPG")
plt.xlabel("weight")
plt.ylabel("MPG")
plt.tight_layout()
plt.show()

num_rows = len(y)
for i in range(num_rows):
    row = [
        data_dict['cylinders'][i],
        data_dict['displacement'][i],
        data_dict['horsepower'][i],
        data_dict['accleration'][i],
        data_dict['model year'][i]
    ]
    x.append(row)
    print(f"row {i}: {row}")

x_train, x_test, y_train, y_test = train_test_split(
    x,y,random_state=42
)

model = LinearRegression()
model.fit(X=x_train, Y = y_train)

predicted = model.predict(X=x_test)

plt.figure(figsize=(6,6))
plt.scatter(y_test, predicted, alpha=0.4)
plt.title("actual vs Predicted")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.tight_layout()
plt.show()

print('\nSample Predictions:')

for i in range(10):
    print(f" Actual: {y_test[i]:.2f}    Predicted: {predicted[i]:.2f}")


'''import pandas as pd

pd.set_option("display.precision", 4)
pd.set_option("display.max_columns", 9)
pd.set_option("display.width", None)

import matplotlib.pyplot as plt
import seaborn as sns




from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    dataset.data, dataset.target, random_state=11
)


from sklearn.linear_model import LinearRegression

lr = LinearRegression()

lr.fit(X=x_train,y=y_train)

for i, name in enumerate(c.feature_names):
    print(f'{name}: {lr.coef_[i]}')

predicted = lr.predict(x_test)
expected = y_test

df = pd.DataFrame()
df['Expected'] = pd.Series(expected)
df["Predicted"] = pd.Series(predicted)

import matplotlib.pyplot as plt2

figure = plt2.figure(figsize=(9,9))

axes = sns.scatterplot(data=df,
                       x='Expected',
                       y='Predicted',
                       hue="Predicted",
                       palette='cool',
                       legend=False)

start = min(expected.min(), predicted.min())
end = max(expected.max(), predicted.max())

axes.set_xlim(start,end)
axes.set_ylim(start, end)

line = plt2.plot([start, end], [start,end], "k--")

plt2.show()'''