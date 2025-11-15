import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("train.csv")


def feature_engineering(df):
    df = df.copy()

    # Sex
    df['Sex'] = df['Sex'].map({'male' : 0, 'female' : 1})

    # Age
    df['Child'] = (df['Age'] < 13).astype(int)

    # Fare 
    df['FareBin'] = pd.cut(df['Fare'], bins = [-1, 10, 50, 300], labels = ['Low', 'Normal', 'High'])

    # Sex + Pclass
    df['Sex_Pclass'] = df['Sex'].astype(str) + "_" + df['Pclass'].astype(str)

    # Parch + Sibsp
    df['FamilySize'] = df['Parch'] + df['SibSp'] + 1
    
    # FamilySize
    df['FamilyGroup'] = pd.cut(df['FamilySize'], bins=[0,1,4,11], labels=['Alone','Small','Large'])

    # One hot encoding
    df = pd.get_dummies(df, columns = ['FareBin', 'FamilyGroup'], drop_first = True)

    # NaN values
    df['Age'] = df['Age'].fillna(df['Age'].median())

    return df

df = feature_engineering(df)

X = df.drop(['Survived', 'PassengerId', 'Ticket', 'Cabin', 'Name', 'Embarked'], axis = 1)
y = df['Survived']



X_train, X_temp, y_train, y_temp = train_test_split(X,y, train_size = 0.6, random_state = 1, stratify = y)
X_cv, X_test, y_cv, y_test = train_test_split(X_temp, y_temp, train_size = 0.5, random_state = 1, stratify = y_temp)

model = RandomForestClassifier(
    n_estimators = 400,
    max_depth = 5,
    min_samples_split = 10,
    min_samples_leaf = 3,
    random_state = 1,
    class_weight = 'balanced'
)


model.fit(X_train, y_train)
y_pred_cv = model.predict(X_cv)
y_pred_test = model.predict(X_test)



print("CV Accuracy:", accuracy_score(y_cv, y_pred_cv))
print("CV F1:", f1_score(y_cv, y_pred_cv))

print("Test Accuracy:", accuracy_score(y_test, y_pred_test))
print("Test F1:", f1_score(y_test, y_pred_test))
