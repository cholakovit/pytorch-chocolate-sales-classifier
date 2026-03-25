import torch
import pandas as pd
import pickle

from model import SalesPerformanceClassifier, get_season

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class SalesPredictor:
    def __init__(self, model_path='./model'):
        with open(f'{model_path}/model_config.pkl', 'rb') as f:
            config = pickle.load(f)

        self.model = SalesPerformanceClassifier(config['input_size']).to(device)
        self.model.load_state_dict(torch.load(f'{model_path}/sales_model.pth', map_location=device))
        self.model.eval()

        with open(f'{model_path}/scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)

        with open(f'{model_path}/feature_columns.pkl', 'rb') as f:
            self.feature_columns = pickle.load(f)

        self.performance_map = {0: 'High', 1: 'Medium', 2: 'Low'}

    def predict(self, sales_person, country, product, date, boxes_shipped, amount=None):
        test_data = pd.DataFrame({
            'Sales Person': [sales_person],
            'Country': [country],
            'Product': [product],
            'Date': [pd.to_datetime(date, format='%d/%m/%Y')],
            'Boxes Shipped': [boxes_shipped]
        })
        
        if amount is not None:
            test_data['Price_Per_Box'] = amount / boxes_shipped
        else:
            test_data['Price_Per_Box'] = 0

        test_data['Month'] = test_data['Date'].dt.month
        test_data['Year'] = test_data['Date'].dt.year
        test_data['Season'] = test_data['Month'].apply(get_season)

        test_encoded = pd.get_dummies(test_data, columns=['Sales Person', 'Country', 'Product', 'Season'], drop_first=False)

        for col in self.feature_columns:
            if col not in test_encoded.columns:
                test_encoded[col] = 0

        x = self.scaler.transform(test_encoded[self.feature_columns].values)
        x_tensor = torch.tensor(x, dtype=torch.float32).to(device)

        with torch.no_grad():
            prediction = self.model(x_tensor)
            predicted_class = torch.argmax(prediction, dim=1).item()
            probabilities = torch.softmax(prediction, dim=1)[0].cpu().numpy()

        return self.performance_map[predicted_class], probabilities

if __name__ == '__main__':
    predictor = SalesPredictor()

    pred, probs = predictor.predict("Jehu Rudeforth", "UK", "Peanut Butter Cubes", "15/06/2023", 200, 10000)
    print(f"Prediction: {pred}")
    print(f"Probabilities: High={probs[0]*100:.1f}%, Medium={probs[1]*100:.1f}%, Low={probs[2]*100:.1f}%")