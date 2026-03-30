# add needed libraries
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import OrdinalEncoder
from sklearn import metrics

# add the models
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier  



def split_dataset(df, test_size=0.2, random_state=42):
    """
    This function takes a Pandas dataframe as input and splits it into
    training and testing subsets.
    :param df: The Pandas dataframe to split.
    :param test_size: The proportion of the data to use for testing.
    :param random_state: The random state to use for reproducibility.
    :return: A tuple containing the training and testing subsets.
    """
    # get label y and data x
    y = df['isFraud']
    x = df.drop(['isFraud'], axis=1)

    # scale the data
    scaler = MinMaxScaler()
    x = scaler.fit_transform(x)

    # Split the data into training and testing subsets
    x_train, x_test, y_train, y_test  = train_test_split(x, y, test_size=test_size, random_state=random_state)

    # Return the training and testing subsets
    return x_train, x_test, y_train, y_test 


def main():
    # importing the dataset into the project
    dataset = pd.read_csv('PS_20174392719_1491204439457_log.csv')


    # print a description of the dataset
    print(dataset.describe())
    print() #empty line


    # print samples from the dataset
    print(dataset.head())
    print() #empty line


    # Show the dataset dimensions
    rows, columns = dataset.shape
    print(f"The dataset has {rows} records with {columns} columns")
    print() #empty line


    # Print the distribution of fraudulent records
    f_records = (dataset.isFraud == 1).sum()
    print(f"{(f_records / rows) * 100:,.2f}% of the records are fraudulent.")
    print() #empty line


    # plot the distribution 
    fraud_check = pd.value_counts(dataset['isFraud'], sort =True)
    fraud_check.plot(kind = 'bar', rot=0, color='r')
    plt.title("Legitimate and fraudulent transactions distribution")
    plt.xlabel("Transaction")
    plt.ylabel("Frequency")
    labels = ['Legit','Fraud']
    plt.xticks(range(2), labels)
    plt.show()


    # Transaction types within the dataset
    t_type = dataset['type'].value_counts()

    print(f"There are {len(t_type.index)} types of transactions")
    print(f"These are: {t_type.index}")
    print() #empty line


    # plot a chart of transactions
    plt.pie(t_type.values, labels = t_type.index, autopct='%.0f%%')
    plt.legend()
    plt.show()


    # Transform transaction types into numerical equivalents
    ordEnc = OrdinalEncoder()
    dataset["transactions"] = ordEnc.fit_transform(dataset[["type"]])
    dataset.drop(["type"], axis=1, inplace=True)
    print(dataset.head())
    print()


    # drop unnecessary columns
    dataset.drop(['nameOrig', 'nameDest', 'isFlaggedFraud'], axis=1, inplace=True)
    print(dataset.head())
    print()


    # split the dataset into training and testing
    x_train, x_test, y_train, y_test = split_dataset(dataset)


    # Logistic Regression
    lg = LogisticRegression()
    lg.fit(x_train,y_train)
    lg_prediciton = lg.predict(x_test)

    # Random Forest
    rf = RandomForestClassifier()
    rf.fit(x_train, y_train)
    rf_prediction = rf.predict(x_test)

    # Support Vector Classifier
    knn = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)
    knn.fit(x_train, y_train)
    knn_prediction = knn.predict(x_test)

    # Decision Tree
    dc = DecisionTreeClassifier()
    dc.fit(x_train, y_train)
    dc_prediction = dc.predict(x_test)

    # Evaluating the models
    # Accuracy
    lg_accuracy = metrics.accuracy_score(y_test, lg_prediciton)
    rf_accuracy = metrics.accuracy_score(y_test, rf_prediction)
    knn_accuracy = metrics.accuracy_score(y_test, knn_prediction)
    dc_accuracy = metrics.accuracy_score(y_test, dc_prediction)

    plt.bar([lg_accuracy, rf_accuracy, knn_accuracy, dc_accuracy], 1)
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    labels = ['LR','RF','KNN','DC']
    plt.xticks(range(4), labels)
    plt.show()

    
    # Recall score
    lg_recall = metrics.recall_score(y_test, lg_prediciton)
    rf_recall = metrics.recall_score(y_test, rf_prediction)
    knn_recall = metrics.recall_score(y_test, knn_prediction)
    dc_recall = metrics.recall_score(y_test, dc_prediction)

    plt.bar([lg_recall, rf_recall, knn_recall, dc_recall], 1)
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    labels = ['LR','RF','KNN','DC']
    plt.xticks(range(4), labels)
    plt.show()






# run the main function
main()

