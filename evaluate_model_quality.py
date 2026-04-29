# evaluate_model_quality.py
# -*- coding: utf-8 -*-
import argparse, json, os
import numpy as np
import pandas as pd
from inference_xlmroberta import score_dataframe

def safe_metrics(y_true, y_pred):
    y_true=np.array(y_true).astype(int); y_pred=np.array(y_pred).astype(int)
    tp=int(((y_true==1)&(y_pred==1)).sum()); tn=int(((y_true==0)&(y_pred==0)).sum())
    fp=int(((y_true==0)&(y_pred==1)).sum()); fn=int(((y_true==1)&(y_pred==0)).sum())
    acc=(tp+tn)/max(len(y_true),1); precision=tp/max(tp+fp,1); recall=tp/max(tp+fn,1)
    f1=2*precision*recall/max(precision+recall,1e-12)
    return {"accuracy":float(acc),"precision":float(precision),"recall":float(recall),"f1":float(f1),"tp":tp,"tn":tn,"fp":fp,"fn":fn}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--test_csv",default="juri_test_bank.csv")
    p.add_argument("--output_csv",default="evaluation_results.csv")
    p.add_argument("--hard_examples",default="hard_examples.csv")
    p.add_argument("--report",default="threshold_report.json")
    p.add_argument("--batch_size",type=int,default=16)
    p.add_argument("--high_thresholds",default="50,55,60,65,70,75,80")
    p.add_argument("--chosen_threshold",type=float,default=65.0)
    args=p.parse_args()
    if not os.path.exists(args.test_csv): raise FileNotFoundError(args.test_csv)
    df=pd.read_csv(args.test_csv)
    if "text" not in df.columns or "label" not in df.columns: raise ValueError("CSV kolonları text,label içermeli.")
    input_df=pd.DataFrame({
        "original_text":df["text"].fillna("").astype(str),
        "english_keywords":df["text"].fillna("").astype(str),
        "sentiment":0.0,
        "language":"tr",
        "url":"x.com",
        "main_emotion":"Neutral",
        "primary_theme":"Other",
        "author_hash":[f"TEST_AUTHOR_{i:05d}" for i in range(len(df))],
        "date":pd.Timestamp.utcnow().isoformat(),
    })
    print(f"Skorlanıyor: {len(input_df):,} örnek")
    scored=score_dataframe(input_df, include_reasons=True, inference_batch_size=args.batch_size)
    out=df.copy()
    out["risk_score_pct"]=scored["risk_score_pct"].values
    out["organic_score_pct"]=scored["organic_score_pct"].values
    out["risk_level_model"]=scored["risk_level"].values
    out["decision_model"]=scored["decision"].values
    out["risk_reasons"]=scored["risk_reasons"].values if "risk_reasons" in scored.columns else ""
    thresholds=[float(x.strip()) for x in args.high_thresholds.split(",") if x.strip()]
    threshold_rows={}
    for th in thresholds:
        pred=(out["risk_score_pct"].values>=th).astype(int)
        threshold_rows[str(th)]=safe_metrics(out["label"].values,pred)
    best=sorted(threshold_rows.items(), key=lambda kv:(kv[1]["f1"],kv[1]["recall"],kv[1]["accuracy"]), reverse=True)[0]
    chosen=float(args.chosen_threshold)
    out["pred_label"]=(out["risk_score_pct"]>=chosen).astype(int)
    out["error_type"]=""
    out.loc[(out["label"]==1)&(out["pred_label"]==0),"error_type"]="false_negative"
    out.loc[(out["label"]==0)&(out["pred_label"]==1),"error_type"]="false_positive"
    out.to_csv(args.output_csv,index=False,encoding="utf-8-sig")
    hard=out[out["error_type"]!=""].copy()
    hard_out=pd.DataFrame({
        "text":hard["text"].values,
        "label":hard["label"].values,
        "category":hard["category"].values if "category" in hard.columns else ["unknown"]*len(hard),
        "reason":hard["error_type"].values,
        "risk_score_pct":hard["risk_score_pct"].values,
    })
    hard_out.to_csv(args.hard_examples,index=False,encoding="utf-8-sig")
    report={"test_csv":args.test_csv,"n":int(len(out)),"threshold_metrics":threshold_rows,
            "best_threshold_by_f1":{"threshold":float(best[0]),"metrics":best[1]},
            "chosen_threshold":chosen,"chosen_metrics":safe_metrics(out["label"].values,out["pred_label"].values),
            "hard_examples_count":int(len(hard_out)),
            "false_negative_count":int((hard_out["reason"]=="false_negative").sum()) if len(hard_out) else 0,
            "false_positive_count":int((hard_out["reason"]=="false_positive").sum()) if len(hard_out) else 0}
    with open(args.report,"w",encoding="utf-8") as f: json.dump(report,f,ensure_ascii=False,indent=2)
    print("\nEşik metrikleri:")
    for th,m in threshold_rows.items():
        print(f"threshold={th:>5} acc={m['accuracy']:.3f} precision={m['precision']:.3f} recall={m['recall']:.3f} f1={m['f1']:.3f} fp={m['fp']} fn={m['fn']}")
    print("\nEn iyi F1 eşiği:",best[0],best[1])
    print("Seçilen eşik:",chosen,report["chosen_metrics"])
    print(f"\nYazıldı: {args.output_csv}")
    print(f"Yanlış tahminler yazıldı: {args.hard_examples}")
    print(f"Rapor: {args.report}")

if __name__=="__main__": main()
