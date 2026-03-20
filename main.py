from data_loader import load_data
from model import create_model

def main():
    (x_train, y_train), (x_test, y_test) = load_data()
    model = create_model()
    model.fit(x_train, y_train, epochs=5)
    model.evaluate(x_test, y_test, verbose=2)

if __name__ == "__main__":
    main()
