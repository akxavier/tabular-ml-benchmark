from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def column_transformer(num_cols, cat_cols, scale=True):
    try:
        if num_cols is None or cat_cols is None:
            raise ValueError("num_cols and cat_cols are required.")
        
        numerical_steps = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        
        if scale:
            numerical_steps.append(
                ("scaler", StandardScaler())
            )
            
        numerical_pipeline = Pipeline(numerical_steps)
        
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        
        preprocessor = ColumnTransformer([
            ("num", numerical_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ])
        
        return preprocessor
    except Exception as e:
        raise RuntimeError(f"Error creating ColumnTransformer Pipeline: {e}")