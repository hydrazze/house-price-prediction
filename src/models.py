from sklearn.linear_model import LinearRegression

def build_model(name_model, params):
    model_dict = {
        'LinearRegression': LinearRegression
    }
    
    return model_dict[name_model](**params)