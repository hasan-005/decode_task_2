# AI Project 2
# Titanic Survival Prediction using Machine Learning

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


print("AI Titanic Survival Prediction System")
print("------------------------------------")


# Loading dataset from internet

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

data = pd.read_csv(url)


print("\nDataset Loaded")
print("Total passengers:", len(data))


# selecting useful columns

data = data[
    [
        "Survived",
        "Pclass",
        "Sex",
        "Age",
        "Fare"
    ]
]


# cleaning missing values

data["Age"] = data["Age"].fillna(
    data["Age"].mean()
)


# converting gender into numbers

data["Sex"] = data["Sex"].map(
    {
        "male":0,
        "female":1
    }
)


# input and output

x = data[
    [
        "Pclass",
        "Sex",
        "Age",
        "Fare"
    ]
]


y = data["Survived"]



# splitting data

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=1
)



# creating model

model = DecisionTreeClassifier()


# training

model.fit(
    x_train,
    y_train
)


print("\nModel trained successfully")


# testing

prediction = model.predict(
    x_test
)


accuracy = accuracy_score(
    y_test,
    prediction
)


print(
    "Model Accuracy:",
    round(accuracy*100,2),
    "%"
)



# user prediction

print("\nEnter passenger details")


class_name = int(
    input("Passenger class (1/2/3): ")
)


gender = input(
    "Gender (male/female): "
).lower()


age = float(
    input("Age: ")
)


fare = float(
    input("Ticket fare: ")
)


if gender == "female":
    gender = 1
else:
    gender = 0



new_person = [[
    class_name,
    gender,
    age,
    fare
]]


result = model.predict(
    new_person
)



print("\nPrediction Result:")


if result[0] == 1:
    print("Passenger may survive ✅")

else:
    print("Passenger may not survive ❌")


