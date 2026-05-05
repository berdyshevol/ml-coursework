from sklearn.datasets import load_digits

digits = load_digits()

# print(digits.DESCR)

# print(digits.data[13])
# print(digits.target[13])

import matplotlib.pyplot as plt 
figure,  axes = plt.subplots(nrows=4, ncols=6, figsize=(6, 4))

for item in zip(axes.ravel(), digits.data, digits.target):
    axes, image, target = item
    axes.imshow(image.reshape(8, 8), cmap=plt.cm.gray_r)
    axes.set_xticks([])
    axes.set_yticks([])
    axes.set_title(target, fontsize=20)

plt.tight_layout()
# plt.show()

from sklearn.model_selection import train_test_split

data_train, data_test, target_train, target_test = train_test_split(
    digits.data, digits.target, random_state=11
    )

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier()

knn.fit(X=data_train, y=target_train) # this is where the model learns from the data

predicted = knn.predict(X=data_test)

expectted = target_test
print(predicted[:20])
print(expectted[:20])

# this is a list comprehension that creates a list of tuples (p, e) where p is the predicted value and e is the expected value, but only if p is not equal to e (i.e. if the prediction was wrong)
wrong = [(p, e) for (p, e) in zip(predicted, expectted) if p != e] 
# print(wrong)

print(f"Score: {knn.score(X=data_test, y=target_test):.2%}")

from sklearn.metrics import confusion_matrix

confusion = confusion_matrix(y_true=target_test, y_pred=predicted)

print(confusion)

import pandas as pd
import seaborn as sns
confusion_df = pd.DataFrame(confusion, index=range(10), columns=range(10))
figure = plt.figure(figsize=(7, 6))
axes = sns.heatmap(confusion_df, annot=True, cmap=plt.cm.nipy_spectral_r, fmt="d")
plt.xlabel("Predicted value")
plt.ylabel("Expected value")
plt.title("Confusion matrix")
plt.show()
