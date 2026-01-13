import numpy
import pandas
import streamlit
import sklearn
import matplotlib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from matplotlib import pyplot

streamlit.title("Car Price Prediction")

data = pandas.read_csv("C:/Users/rgopi/Desktop/ML_project/Project_book/BMW_Car_Sales_Classification.csv")

df = pandas.DataFrame(data)
print(df)

print(df.isna().sum())

le = LabelEncoder()
df['Fuel_Type'] = le.fit_transform(df['Fuel_Type'])
df["Model"] = le.fit_transform(df["Model"])
df["Transmission"] = le.fit_transform(df["Transmission"])
df["Color"] = le.fit_transform(df["Color"])
df["Sales_Classification"] = le.fit_transform(df["Sales_Classification"])

df.drop(columns = ["Year","Region"], inplace = True)

X = df.iloc[:,:-1]
y = df.iloc[:,-1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)


cm = confusion_matrix(y_test, y_pred)

accuracy = accuracy_score(y_test, y_pred)
print(accuracy)

# Model,Year,Region,Color,Fuel_Type,Transmission,Engine_Size_L,Mileage_KM,Price_USD,Sales_Volume,Sales_Classification

streamlit.header("Enter Car Details")

def input_features():

    Model = streamlit.selectbox("Model", sorted(df["Model"].unique()))
    Fuel_Type = streamlit.selectbox("Fuel Type", sorted(df["Fuel_Type"].unique()))
    Transmission = streamlit.selectbox("Transmission", sorted(df["Transmission"].unique()))
    Engine_Size_L = streamlit.number_input("Engine Size (cc)", min_value=500, max_value=6000, value=2000)
    Mileage_KM = streamlit.number_input("Mileage (km/L)", min_value=1.0, max_value=20.0, value=15.0)
    Price_USD = streamlit.number_input("Price (USD)", min_value=0, max_value=300000, value=50000)
    Sales_Volume = streamlit.number_input("Sales Volume", min_value=0, max_value=10000, value=1000)
    Color = streamlit.selectbox("Color", sorted(df["Color"].unique()))

    data = pandas.DataFrame({
    "Model": [Model],
    "Color": [Color],
    "Fuel_Type": [Fuel_Type],
    "Transmission": [Transmission],
    "Engine_Size_L": [Engine_Size_L],
    "Mileage_KM": [Mileage_KM],
    "Price_USD": [Price_USD],
    "Sales_Volume": [Sales_Volume],
    })    

    features = pandas.DataFrame(data,index = [0])
    return features

input_df = input_features()

input_scaler = scaler.transform(input_df)

result = knn.predict(input_scaler)
# create a button to predict the price

streamlit.subheader("Predict BMW Car Price")

Model = input_df["Model"].values[0]
Transmission = input_df["Transmission"].values[0]
Engine_size = input_df["Engine_Size_L"].values[0]
Mileage = input_df["Mileage_KM"].values[0]
Price_USD = input_df["Price_USD"].values[0]
Sales_Volume = input_df["Sales_Volume"].values[0]
Color = input_df["Color"].values[0]


if streamlit.button("Predict Price"):
    predicted_price = Engine_size * 100000 + Mileage * 500
    streamlit.success(f"Predicted BMW Price: ₹ {predicted_price}")
 
streamlit.success(result)

