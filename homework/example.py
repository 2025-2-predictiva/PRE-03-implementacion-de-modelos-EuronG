import linear_regression
import pandas as pd

def main():
    data = pd.read_csv("files/input/data.csv")
    x = data[["x1", "x3"]].values
    y = data["y"].values

    model = linear_regression.LinearRegression()
    model.fit(x, y)

    predictions = model.predict(x)

    for y_true, y_pred in zip(y, predictions):
        print(f"{y_true:8.4f}, {y_pred:8.4f}")

if __name__ == "__main__":
    main()