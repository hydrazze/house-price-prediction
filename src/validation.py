from sklearn.model_selection import KFold, cross_validate

def validation(cfg, pipeline, X, y):  
    cv = KFold(n_splits=cfg.validation.n_splits, shuffle=cfg.validation.shuffle, random_state=cfg.seed)
    # cv = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    results = cross_validate(
                    estimator=pipeline,
                    X=X,
                    y=y,
                    cv=cv, 
                    scoring=cfg.metric,
                    n_jobs=1,
                    error_score='raise',
                    return_estimator=True
                  )
    cross_score = results['test_score']
    
    return -cross_score.mean(), cross_score.std(), results['estimator']