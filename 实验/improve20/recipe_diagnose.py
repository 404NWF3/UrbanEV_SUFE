"""Assess stability of the external ranker's UrbanEV recommendations, before using any labels."""
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from recipe_selector import CATEGORIES, FIELDS, PROPERTIES, PROJECT


def categorize(df, template):
    df=df.copy()
    for cat in CATEGORIES:
        df[cat]=df[cat].astype(pd.CategoricalDtype(sorted(template[cat].unique())))
    return df


def first(pred, recipes):
    r=recipes.iloc[pred.argmin()]
    return f"{int(r.norm)}|{int(r.sd)}|{r.fusion}|{r.embed}|{r.ff}"


def main():
    path=PROJECT/"结果"/"improve20"/"recipe"
    recipes=pd.read_csv(path/"recommendations.csv").sort_values(FIELDS).reset_index(drop=True)
    refs=pd.read_csv(path/"meta_train.csv")
    regions=pd.read_csv(path/"profile_series.csv").query("dataset=='UrbanEV'")
    columns=PROPERTIES+FIELDS
    x=categorize(recipes[columns],recipes)
    observed=recipes.in_rank_book.eq(True)
    ranker=lgb.Booster(model_file=str(path/"lightgbm_rank.txt"))
    winners=[]
    for _,area in regions.iterrows():
        features=x.copy()
        for name in PROPERTIES[1:]:
            features[name]=area[name]
        positions=ranker.predict(features,num_threads=1)
        winners.append((first(positions,recipes),first(positions[observed],recipes[observed])))
    win=pd.DataFrame(winners,columns=["all","archive"])
    result={k:{a:int(b) for a,b in win[k].value_counts().items()} for k in win.columns}
    result["exclusion"]={}
    for name,selected in [("omit_M4",~refs.dataset.str.startswith("M4")),
                          ("omit_PEMS",~refs.dataset.str.startswith("PEMS")),
                          ("only_8_OT",~refs.dataset.str.startswith(("PEMS","M4")))]:
        source=refs[selected]; train=categorize(source[columns],recipes)
        ranker=lgb.LGBMRegressor(objective="regression",metric="rmse",boosting_type="gbdt",
                                 n_estimators=100,learning_rate=.05,n_jobs=2,verbosity=-1)
        ranker.fit(train,source["rank"],categorical_feature=CATEGORIES)
        predicted=ranker.predict(x)
        result["exclusion"][name]=dict(all=first(predicted,recipes),
                                       archive=first(predicted[observed],recipes[observed]))
    (path/"ranking_sensitivity.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
