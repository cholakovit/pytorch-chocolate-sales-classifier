import torch
import pandas as pd

from predict import SalesPredictor
from model import get_season

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class SalesFilter:
    def __init__(self, model_path='./model'):
        self.predictor = SalesPredictor(model_path)

    def _preprocess_dataframe(self, df):
        df = df.copy()
        if 'Amount' in df.columns:
            if df['Amount'].dtype == 'object':
                df['Amount'] = df['Amount'].astype(str).str.replace('$', '').str.replace(',', '').astype(float)

        df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y')
        df['Month'] = df['Date'].dt.month
        df['Year'] = df['Date'].dt.year
        df['Season'] = df['Month'].apply(get_season)

        if 'Amount' in df.columns and 'Boxes Shipped' in df.columns:
            df['Price_Per_Box'] = df['Amount'] / df['Boxes Shipped']
            df['Price_Per_Box'] = df['Price_Per_Box'].fillna(0)

        return df

    def _predict_batch(self, df):
        df_processed = self._preprocess_dataframe(df)

        test_encoded = pd.get_dummies(df_processed, columns=['Sales Person', 'Country', 'Product', 'Season'], drop_first=False)

        for col in self.predictor.feature_columns:
            if col not in test_encoded.columns:
                test_encoded[col] = 0

        x = self.predictor.scaler.transform(test_encoded[self.predictor.feature_columns].values)
        x_tensor = torch.tensor(x, dtype=torch.float32).to(device)

        self.predictor.model.eval()
        with torch.no_grad():
            predictions = self.predictor.model(x_tensor)
            predicted_classes = torch.argmax(predictions, dim=1).cpu().numpy()

        df_processed['predicted_performance'] = [self.predictor.performance_map[p] for p in predicted_classes]

        return df_processed

    def filter_by_performance(self, df, level="High"):
        df_processed = self._predict_batch(df)
        return df_processed[df_processed['predicted_performance'] == level].copy()

    def filter_by_combination(self, df, **kwargs):
        filtered = df.copy()
        for key, value in kwargs.items():
            if key in filtered.columns and key != 'performance':
                filtered = filtered[filtered[key] == value]

        if len(filtered) == 0:
            return filtered

        return self._predict_batch(filtered)

    def filter_by_date_range(self, df, start, end, performance=None):
        df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y')
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)

        mask = (df['Date'] >= start_date) & (df['Date'] <= end_date)
        filtered = df[mask].copy()

        if len(filtered) == 0:
            return filtered

        df_processed = self._predict_batch(filtered)

        if performance:
            df_processed = df_processed[df_processed['predicted_performance'] == performance]

        return df_processed

if __name__ == '__main__':
    import pandas as pd

    sales_filter = SalesFilter()

    df = pd.read_csv('./Chocolate_Sales.csv')

    print("="*60)
    print("FILTER BY PERFORMANCE: High")
    print("="*60)
    high_performance = sales_filter.filter_by_performance(df, level="High")
    print(f"Found {len(high_performance)} high performance sales")
    if len(high_performance) > 0:
        print(high_performance[['Sales Person', 'Country', 'Product', 'Amount', 'predicted_performance']].head())
        
    print("\n" + "="*60)
    print("FILTER BY COMBINATION: Country=UK, Product=Peanut Butter Cubes")
    print("="*60)
    combination = sales_filter.filter_by_combination(df, Country="UK", Product="Peanut Butter Cubes")
    print(f"Found {len(combination)} matching sales")
    if len(combination) > 0:
        print(combination[['Sales Person', 'Country', 'Product', 'Amount', 'predicted_performance']].head())
        
    print("\n" + "="*60)
    print("FILTER BY DATE RANGE: 2022-01 to 2022-06, Performance=Medium")
    print("="*60)
    date_filtered = sales_filter.filter_by_date_range(df, start="2022-01-01", end="2022-06-30", performance="Medium")
    print(f"Found {len(date_filtered)} matching sales")
    if len(date_filtered) > 0:
        print(date_filtered[['Sales Person', 'Country', 'Product', 'Date', 'Amount', 'predicted_performance']].head())