"""TimeRecipe univariate LightGBM rank prediction, refitted from the published rank book."""
import argparse
import itertools
import json
import re
from pathlib import Path

import lightgbm as lgb
import pandas as pd

FIELDS = ["norm","sd","fusion","embed","ff"]
PROPERTIES = ["hlr","Transition","Shifting","Seasonality","Trend","Stationarity"]
CATEGORIES = ["fusion","embed","ff"]
PROJECT = Path(__file__).resolve().parents[2]
RANK = re.compile(r"_un(True|False)_ud(True|False)_fu(\w+?)_eb(\w+?)_ff(\w+?)_ft\w+\s*\|\s*Avg Rank:\s*([0-9.]+)")


def read_archive(path, profiles):
    all_rows = []
    for fn in sorted(path.glob("*_s.txt")):
        ds, horizon, _ = fn.stem.split("_")
        if ds=="M4":
            ds += horizon
            hlr = .1 if horizon in ("Hourly","Daily","Weekly") else 2/3
        else:
            hlr = int(horizon)/(36 if ds=="ili" else 96)
        for n,line in enumerate(fn.read_text().splitlines()[1:]):
            m = RANK.search(line)
            if m is None:
                raise ValueError(f"Unrecognized rank row {fn}:{n+2}")
            norm,sd,axis,embed,ff,rank=m.groups()
            all_rows.append(dict(dataset=ds, scenario=fn.stem, book_row=n+1, hlr=hlr,
                                 **profiles.loc[ds].to_dict(), norm=int(norm=="True"),sd=int(sd=="True"),
                                 fusion=axis,embed=embed,ff=ff,rank=float(rank)))
    return pd.DataFrame(all_rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_book",type=Path,help="TimeRecipeResults notebooks/rank_book directory")
    parser.add_argument("--out",type=Path,default=PROJECT/"结果"/"improve20"/"recipe")
    parser.add_argument("--spec",type=Path,default=Path(__file__).resolve().parent/"recipe_spec.json")
    args=parser.parse_args()
    profiles=pd.read_csv(args.out/"profiles.csv").set_index("dataset")
    archive=read_archive(args.rank_book,profiles)
    train=archive[archive.book_row<=30].copy()
    assert len(train)==1620 and train.scenario.nunique()==54
    # Same top-30 target and categorical GBDT as the authors' read_res_s / lightgbm_s.
    options = itertools.product([0,1],[0,1],["temporal","feature"],
                               ["token","patch","invert","freq","none"],["mlp","rnn","trans"])
    combinations=pd.DataFrame(options,columns=FIELDS)
    for prop,val in {"hlr":1/168,**profiles.loc["UrbanEV"].to_dict()}.items():
        combinations[prop]=val
    for col in CATEGORIES:
        cat=pd.CategoricalDtype(sorted(combinations[col].unique()))
        train[col]=train[col].astype(cat)
        combinations[col]=combinations[col].astype(cat)
    features=PROPERTIES+FIELDS
    predictor=lgb.LGBMRegressor(objective="regression",metric="rmse",boosting_type="gbdt",
                                n_estimators=100,learning_rate=.05,n_jobs=2,verbosity=-1)
    predictor.fit(train[features],train["rank"],categorical_feature=CATEGORIES)
    combinations["predicted_rank"]=predictor.predict(combinations[features])
    seen=archive[FIELDS].drop_duplicates().assign(in_rank_book=True)
    top_seen=train[FIELDS].drop_duplicates().assign(in_meta_train=True)
    sorted_table=(combinations.merge(seen,on=FIELDS,how="left")
                  .merge(top_seen,on=FIELDS,how="left")
                  .sort_values("predicted_rank",kind="stable"))
    sorted_table["position"]=range(1,len(sorted_table)+1)
    sorted_table.to_csv(args.out/"recommendations.csv",index=False)
    # Keep this a test of executable forecasting designs present in the rank archive.
    eligible=sorted_table[sorted_table.in_rank_book.eq(True)]
    top=eligible.iloc[0]
    same_structure=eligible[(eligible[FIELDS[2:]]==top[FIELDS[2:]]).all(axis=1)]
    opposite_norm=same_structure[(same_structure.norm!=top.norm)&(same_structure.sd==top.sd)].iloc[0]
    opposite_sd=same_structure[(same_structure.norm==top.norm)&(same_structure.sd!=top.sd)].iloc[0]
    # Among designs differing only in embedding or the FF network, run the highest-ranked.
    neighbors=eligible[(eligible.norm==top.norm)&(eligible.sd==top.sd)&(eligible.fusion==top.fusion)]
    alternate=neighbors[((neighbors.embed!=top.embed).astype(int)+(neighbors.ff!=top.ff).astype(int))==1].iloc[0]
    chosen={}
    for i,row in zip((17,18,19,20,22),(top,opposite_norm,opposite_sd,alternate,sorted_table.iloc[0])):
        chosen[str(i)]={k:(int(row[k]) if k in ("norm","sd","position") else row[k]) for k in FIELDS+["position","predicted_rank"]}
    args.spec.write_text(json.dumps(chosen,indent=2)+"\n")
    train.to_csv(args.out/"meta_train.csv",index=False)
    predictor.booster_.save_model(str(args.out/"lightgbm_rank.txt"))
    print(json.dumps(chosen,indent=2))
    print(train.groupby("dataset").size().to_string())


if __name__=="__main__":
    main()
