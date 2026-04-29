# create_pseudo_train_from_hard_examples.py
# -*- coding: utf-8 -*-
import argparse, json, os
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from features_multilingual import NUM_COLS, prepare_features

def ensure_training_columns(df):
    required=["original_text","english_keywords","combined_text","language","url","main_emotion","primary_theme","author_hash","date","weak_label","weak_risk_score","weak_label_reasons"]+NUM_COLS
    for col in NUM_COLS:
        if col not in df.columns: df[col]=0.0
        df[col]=pd.to_numeric(df[col], errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(0.0)
    for col in required:
        if col not in df.columns:
            if col=="combined_text":
                df[col]=df["original_text"].fillna("").astype(str)+" "+df["english_keywords"].fillna("").astype(str)
            elif col=="weak_risk_score":
                df[col]=np.where(df.get("weak_label",0).astype(int).values==1,0.95,0.05)
            elif col=="weak_label_reasons":
                df[col]=""
            else:
                df[col]=""
    return df[required].copy()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",default="pseudo_train_v2.parquet")
    p.add_argument("--hard_examples",default="hard_examples.csv")
    p.add_argument("--feature_stats",default="weak_feature_stats.pkl")
    p.add_argument("--output",default="pseudo_train_v3.parquet")
    p.add_argument("--repeat_false_negative",type=int,default=4)
    p.add_argument("--repeat_false_positive",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if not os.path.exists(args.base): raise FileNotFoundError(args.base)
    if not os.path.exists(args.hard_examples): raise FileNotFoundError(args.hard_examples)
    if not os.path.exists(args.feature_stats): raise FileNotFoundError(args.feature_stats)
    base_df=pd.read_parquet(args.base)
    hard=pd.read_csv(args.hard_examples)
    if len(hard)==0:
        print("hard_examples.csv boş. Yeni eğitim verisi üretmeye gerek yok.")
        return
    if "text" not in hard.columns or "label" not in hard.columns: raise ValueError("hard_examples.csv kolonları text,label içermeli.")
    pieces=[]
    for _,row in hard.iterrows():
        label=int(row["label"]); reason=str(row.get("reason","manual_hard_example"))
        repeat=args.repeat_false_negative if label==1 else args.repeat_false_positive
        for j in range(max(repeat,1)):
            pieces.append({"original_text":str(row["text"]),"english_keywords":str(row["text"]),"sentiment":0.0,"language":"tr","url":"x.com",
                           "main_emotion":"Neutral","primary_theme":str(row.get("category","HardExample")),
                           "author_hash":f"HARD_{label}_{abs(hash(str(row['text'])))%100000}_{j}",
                           "date":datetime.now(timezone.utc).isoformat(),"weak_label":label,
                           "weak_risk_score":0.95 if label==1 else 0.05,"weak_label_reasons":reason})
    hard_raw=pd.DataFrame(pieces)
    feature_stats=joblib.load(args.feature_stats)
    prepared=prepare_features(hard_raw, feature_stats=feature_stats, fit=False)
    hard_featured=prepared[0] if isinstance(prepared,tuple) else prepared
    hard_featured["weak_label"]=hard_raw["weak_label"].values
    hard_featured["weak_risk_score"]=hard_raw["weak_risk_score"].values
    hard_featured["weak_label_reasons"]=hard_raw["weak_label_reasons"].values
    base_final=ensure_training_columns(base_df)
    hard_final=ensure_training_columns(hard_featured)
    final=pd.concat([base_final,hard_final],ignore_index=True).sample(frac=1.0,random_state=args.seed).reset_index(drop=True)
    final.to_parquet(args.output,index=False)
    report={"base":args.base,"hard_examples":args.hard_examples,"output":args.output,"base_rows":int(len(base_final)),
            "hard_rows_after_repeat":int(len(hard_final)),"total_rows":int(len(final)),
            "label_counts":{str(k):int(v) for k,v in final["weak_label"].value_counts().items()}}
    with open("pseudo_train_v3_report.json","w",encoding="utf-8") as f: json.dump(report,f,ensure_ascii=False,indent=2)
    print("Tamamlandı."); print(f"Yazıldı: {args.output}"); print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
