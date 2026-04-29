# process_csv.py
# -*- coding: utf-8 -*-

import argparse

from inference_xlmroberta import (
    load_csv_dataframe,
    output_columns_for_csv,
    score_dataframe,
    standardize_input_dataframe,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="test_id,text formatindaki 500 satirlik juri CSV dosyasini skorlayip yeni bir CSV uretir."
    )
    parser.add_argument("input_csv", help="Skorlanacak CSV dosyasi")
    parser.add_argument(
        "--output_csv",
        default="scored_results.csv",
        help="Yazilacak skorlanmis CSV dosyasi",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=500,
        help="Islenecek maksimum satir sayisi. Varsayilan: 500",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Model inference batch boyutu. Varsayilan: 16",
    )
    parser.add_argument(
        "--no_reasons",
        action="store_true",
        help="Risk gerekcesi kolonunu uretme.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    raw_df = load_csv_dataframe(args.input_csv, max_rows=args.max_rows)
    if raw_df.attrs.get("truncated_to_rows"):
        print(f"CSV {args.max_rows} satirdan uzun. Ilk {args.max_rows} satir islenecek.")

    standardized_df = standardize_input_dataframe(raw_df)
    print(f"Okunan satir: {len(standardized_df)}")
    print("Model skorlama basladi...")

    scored_df = score_dataframe(
        standardized_df,
        include_reasons=not args.no_reasons,
        inference_batch_size=args.batch_size,
    )

    output_cols = output_columns_for_csv(scored_df)
    scored_df[output_cols].to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    high_risk = int((scored_df["risk_score_pct"] >= 70).sum())
    avg_risk = float(scored_df["risk_score_pct"].mean())
    print(f"Yazildi: {args.output_csv}")
    print(f"Yuksek riskli satir: {high_risk}")
    print(f"Ortalama risk: %{avg_risk:.2f}")


if __name__ == "__main__":
    main()
