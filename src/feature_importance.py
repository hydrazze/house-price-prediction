import pandas as pd


def get_feature_importance(pipeline):
    model = pipeline.named_steps['model']

    preprocessor = pipeline.named_steps['preprocessing']
    feature_names = preprocessor.get_feature_names_out()

    importance = model.get_feature_importance(
        type='FeatureImportance'
    )

    return pd.DataFrame(
        data={'Importance': importance},
        index=pd.Index(feature_names, name='Feature')
    )


def get_mean_feature_importance(estimators):
    feature_importances = []

    for estimator in estimators:
        fi = get_feature_importance(estimator)

        # Нормализация важности внутри каждого фолда
        fi['Importance'] /= fi['Importance'].sum()

        feature_importances.append(fi)

    result = pd.concat(feature_importances)

    return (
        result.groupby(level=0)
        .mean()
        .sort_values('Importance', ascending=False)
    )