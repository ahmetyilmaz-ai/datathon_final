# test_pipeline.py - Streamlit'siz tam pipeline testi
import sys
import os
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

import numpy as np
import json


def test_numpy_compat():
    print("=" * 50)
    print("TEST: numpy 2.x uyumluluk")
    print("=" * 50)
    for name in ["float", "int", "bool", "str", "object"]:
        try:
            getattr(np, name)(1)
            print(f"  np.{name}: OK")
        except (TypeError, AttributeError) as e:
            print(f"  np.{name}: KALDIRILMIS (sorun degil)")
    print()


def test_imports():
    print("=" * 50)
    print("TEST: Import kontrolu")
    print("=" * 50)
    try:
        from features_multilingual import NUM_COLS, prepare_features
        print(f"  features_multilingual: OK ({len(NUM_COLS)} kolon)")
    except Exception as e:
        print(f"  features_multilingual: HATA - {e}")
        return False

    try:
        from inference_xlmroberta_FIXED import evaluate_content
        print("  inference_xlmroberta_FIXED: OK")
    except Exception as e:
        print(f"  inference_xlmroberta_FIXED: HATA - {e}")
        return False

    try:
        import streamlit as st
        print(f"  streamlit: OK (v{st.__version__})")
    except Exception as e:
        print(f"  streamlit: HATA - {e}")
        return False

    print()
    return True


def test_evaluate(label, content_dict):
    from inference_xlmroberta_FIXED import evaluate_content

    result = evaluate_content(content_dict)
    if isinstance(result, str):
        print(f"  [{label}] HATA: {result}")
        return False
    else:
        org = result["organiklik_puani"]
        risk = result["risk_puani"]
        karar = result["karar_sonucu"]
        seviye = result["risk_seviyesi"]
        print(f"  [{label}] organiklik={org}, risk={risk}, seviye={seviye}")
        print(f"    karar: {karar}")
        nedenler = result.get("nedenler", [])
        for n in nedenler[:3]:
            if str(n).strip():
                print(f"    - {n}")
        if len(nedenler) > 3:
            print(f"    ... ve {len(nedenler)-3} neden daha")
        return True


def test_inference():
    print("=" * 50)
    print("TEST: Inference pipeline")
    print("=" * 50)

    tests = [
        (
            "Riskli TR",
            {
                "original_text": "Harika paylasim dostum! Finansal ozgurlugumu @kripto_kralicesi sayesinde kazandim. Sadece 3 gunde %500 kar sagladi. Sende kazanmak istersen profiline bak!",
                "english_keywords": "",
                "sentiment": 0.8,
                "language": "tr",
                "url": "x.com",
                "main_emotion": "Joy",
                "primary_theme": "Other",
            },
        ),
        (
            "Organik TR",
            {
                "original_text": "Bugun hava cok guzeldi, kahvemi alip biraz yuruyus yaptim. Herkese iyi aksamlar.",
                "english_keywords": "",
                "sentiment": 0.5,
                "language": "tr",
                "url": "x.com",
                "main_emotion": "Joy",
                "primary_theme": "Personal Life",
            },
        ),
        (
            "Riskli EN",
            {
                "original_text": "BREAKING!!! Visit https://example.com now!!! #win #free #bonus #cash @user1 @user2",
                "english_keywords": "",
                "sentiment": 0.2,
                "language": "en",
                "url": "x.com",
                "main_emotion": "Joy",
                "primary_theme": "Other",
            },
        ),
        (
            "Bos metin",
            {
                "original_text": "",
                "language": "tr",
            },
        ),
        (
            "Emoji metin",
            {
                "original_text": "Test with emojis haha nice one",
                "language": "en",
            },
        ),
        (
            "Uzun metin",
            {
                "original_text": "Bu bir test metnidir. " * 50,
                "language": "tr",
            },
        ),
    ]

    all_ok = True
    for label, test_dict in tests:
        ok = test_evaluate(label, test_dict)
        if not ok:
            all_ok = False
    print()
    return all_ok


def test_streamlit_api_compat():
    print("=" * 50)
    print("TEST: Streamlit API uyumluluk (import kontrolu)")
    print("=" * 50)
    import streamlit as st

    # Check key APIs used in app
    apis = [
        "set_page_config", "markdown", "divider", "tabs",
        "subheader", "text_area", "expander", "caption",
        "columns", "text_input", "selectbox", "slider",
        "button", "session_state", "info", "code",
        "warning", "spinner", "error", "success",
        "metric", "progress", "json", "image",
        "write", "text",
    ]
    for api in apis:
        if hasattr(st, api):
            print(f"  st.{api}: OK")
        else:
            print(f"  st.{api}: EKSIK!")

    print()


if __name__ == "__main__":
    test_numpy_compat()
    ok = test_imports()
    if ok:
        test_streamlit_api_compat()
        test_inference()
    print("=" * 50)
    print("TUM TESTLER TAMAMLANDI")
    print("=" * 50)
