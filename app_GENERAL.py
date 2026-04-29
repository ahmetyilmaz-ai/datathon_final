# app.py
# -*- coding: utf-8 -*-

import os

import streamlit as st

from inference_xlmroberta_GENERAL import evaluate_content


st.set_page_config(
    page_title="DataLeague: Anomali Tespit Radarı",
    page_icon="🕵️‍♂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    "<h1 style='text-align: center; color: #00FFCC;'>"
    "🤖 Sosyal Medya Manipülasyon ve Anomali Tespit Radarı"
    "</h1>",
    unsafe_allow_html=True,
)

st.markdown(
    "<p style='text-align: center; color: #aaaaaa;'>"
    "Datathon 2026 | XLM-RoBERTa + Davranışsal Risk Katmanı | Canlı Inference Demo"
    "</p>",
    unsafe_allow_html=True,
)

st.divider()


tab1, tab2 = st.tabs(
    [
        "🎯 CANLI JÜRİ TESTİ",
        "📊 MANİPÜLASYON HARİTASI",
    ]
)


with tab1:
    st.subheader("🕵️‍♂️ Yeni Bir Sosyal Medya İçeriğini Analiz Edin")

    user_text = st.text_area(
        "Sosyal Medya Gönderisi:",
        height=150,
        placeholder="Analiz edilecek tweet/gönderi metnini buraya girin...",
    )

    with st.expander("⚙️ Gelişmiş Parametre Simülasyonu"):
        st.caption(
            "Gerçek sistemde bu alanlar API/veri akışı üzerinden otomatik gelir. "
            "Jüri demosu için manuel girilebilir hale getirilmiştir."
        )

        col_m1, col_m2 = st.columns(2)

        with col_m1:
            keywords = st.text_input(
                "Anahtar Kelimeler:",
                placeholder="Opsiyonel. Boş bırakılırsa gönderi metni kullanılır.",
            )

            theme = st.selectbox(
                "Gönderi Teması:",
                [
                    "Personal Life",
                    "News",
                    "Sports",
                    "Politics",
                    "Entertainment",
                    "Education",
                    "Finance",
                    "Crypto",
                    "Other",
                ],
            )

            lang = st.selectbox(
                "Dil:",
                ["tr", "en", "es", "ja", "fr", "de", "ru", "other"],
            )

        with col_m2:
            platform = st.selectbox(
                "Platform:",
                ["x.com", "reddit.com", "bsky.app", "threads.net", "4chan.org", "other"],
            )

            emotion = st.selectbox(
                "Dominant Duygu:",
                ["Joy", "Anger", "Sadness", "Fear", "Neutral"],
            )

            sentiment = st.slider(
                "Sentiment Skoru:",
                min_value=-1.0,
                max_value=1.0,
                value=0.0,
                step=0.1,
            )

    col_btn1, col_btn2 = st.columns([2, 1])
    with col_btn1:
        analyze_clicked = st.button("🚀 ANALİZ ET", use_container_width=True)
    with col_btn2:
        example_clicked = st.button("💸 Riskli Örnek Doldur", use_container_width=True)

    if example_clicked:
        st.session_state["example_text"] = (
            "Harika paylaşım dostum! 💸 Finansal özgürlüğümü @kripto_kralicesi_ayse sayesinde kazandım. "
            "Sadece 3 günde yatırımıma %500 kar sağladı. Sende kazanmak istersen profiline bak!"
        )
        st.info("Riskli örnek metin hazırlandı. Metni kutuya yapıştırıp ANALİZ ET'e basabilirsiniz.")
        st.code(st.session_state["example_text"])

    if analyze_clicked:
        if not user_text.strip():
            st.warning("Lütfen analiz edilecek bir içerik girin.")
        else:
            with st.spinner("XLM-RoBERTa ve davranışsal risk katmanı çalıştırılıyor..."):
                test_dict = {
                    "original_text": user_text,
                    "english_keywords": keywords.strip(),
                    "sentiment": sentiment,
                    "language": lang,
                    "url": platform,
                    "main_emotion": emotion,
                    "primary_theme": theme,
                }

                sonuc = evaluate_content(test_dict)

            st.divider()
            st.markdown("### 🧠 Model Analiz Sonucu")

            if isinstance(sonuc, str):
                st.error(f"❌ Sistem Hatası: {sonuc}")
                st.info(
                    "İpucu: Önce model eğitiminin bittiğinden ve "
                    "`xlmroberta_manipulation_model` klasörünün oluştuğundan emin olun."
                )
            else:
                puan = sonuc.get("organiklik_puani", 0)
                risk_puani = sonuc.get("risk_puani", 100 - puan)
                karar = sonuc.get("karar_sonucu", "Karar Verilemedi")
                risk_seviyesi = sonuc.get("risk_seviyesi", "Bilinmiyor")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(label="Organiklik Skoru", value=f"% {puan}")

                with col2:
                    st.metric(label="Risk Skoru", value=f"% {risk_puani}")

                with col3:
                    st.metric(label="Risk Seviyesi", value=risk_seviyesi)

                if "UYARI" in karar:
                    st.error(f"🚨 {karar}")
                elif "DIKKAT" in karar:
                    st.warning(f"⚠️ {karar}")
                else:
                    st.success(f"✅ {karar}")

                st.progress(int(puan) if 0 <= puan <= 100 else 0)

                with st.expander("🔍 Kararın Gerekçesi", expanded=True):
                    nedenler = sonuc.get("nedenler", [])

                    if nedenler:
                        for neden in nedenler:
                            if str(neden).strip():
                                st.write(f"- {neden}")
                    else:
                        st.write("- Açıklanabilir risk nedeni bulunamadı.")

                with st.expander("🧪 Teknik Özellik Özeti", expanded=False):
                    teknik = sonuc.get("teknik_ozet", {})

                    if teknik:
                        st.json(teknik)
                    else:
                        st.write("Teknik detay bulunamadı.")

                with st.expander("📌 Kullanılan Sinyaller"):
                    st.write(
                        """
                        Model kararında aşağıdaki sinyaller birlikte değerlendirilir:

                        - XLM-RoBERTa çok dilli metin temsili
                        - Numeric Feature MLP ile davranışsal/sayısal özellikler
                        - Link, hashtag ve mention yoğunluğu
                        - Metin uzunluğu, kelime çeşitliliği ve sembol oranları
                        - Büyük harf, sayı ve noktalama yoğunluğu
                        - Aynı/benzer metin tekrar sayısı
                        - Author paylaşım frekansı ve hızlı tekrar sinyalleri
                        - Para/kripto/yatırım vaadi, yüzde/katlama vaadi ve CTA kalıpları
                        - Platform, dil, tema ve duygu bilgileri
                        """
                    )


with tab2:
    st.subheader("📊 Global Manipülasyon Analiz Raporu")
    st.markdown(
        "Veri setinin XLM-RoBERTa + davranışsal risk katmanı ile skorlanması sonrası oluşan "
        "platform, dil, author ve skor dağılımı özetidir."
    )

    col_img1, col_img2 = st.columns(2)

    with col_img1:
        if os.path.exists("manipulasyon_platformlari.png"):
            st.image(
                "manipulasyon_platformlari.png",
                use_container_width=True,
                caption="Yüksek Riskli İçeriklerin Platform Dağılımı",
            )
        else:
            st.warning("Platform analiz grafiği bulunamadı. `python dashboard_generator.py` çalıştırın.")

        if os.path.exists("guvenilirlik_dagilimi.png"):
            st.image(
                "guvenilirlik_dagilimi.png",
                use_container_width=True,
                caption="Organiklik Skoru Dağılımı",
            )
        else:
            st.info("Organiklik dağılım grafiği henüz oluşturulmadı.")

    with col_img2:
        if os.path.exists("manipulasyon_diller.png"):
            st.image(
                "manipulasyon_diller.png",
                use_container_width=True,
                caption="Yüksek Riskli İçeriklerin Dil Dağılımı",
            )
        else:
            st.info("Dil analiz grafiği henüz oluşturulmadı.")

        if os.path.exists("author_risk_kumeleri.png"):
            st.image(
                "author_risk_kumeleri.png",
                use_container_width=True,
                caption="Şüpheli Author / Kullanıcı Kümeleri",
            )
        else:
            st.info("Author risk kümesi grafiği henüz oluşturulmadı.")

    st.divider()

    if os.path.exists("model_report.txt"):
        with st.expander("📄 Model Değerlendirme Raporu"):
            with open("model_report.txt", "r", encoding="utf-8") as f:
                st.text(f.read())
    else:
        st.caption("Model raporu bulunamadı. Grafikler ve canlı demo yine kullanılabilir.")

    if os.path.exists("model_results_sample.csv"):
        with st.expander("📁 Örnek Skorlanmış Sonuç Dosyası"):
            st.caption("`model_results_sample.csv` üretildi. Bu dosya teslimat/inceleme için kullanılabilir.")

    st.caption(
        "Veri Kaynağı: DataLeague Datathon Final Veriseti | "
        "Yöntem: XLM-RoBERTa + Numeric Feature MLP + Davranışsal Risk Katmanı"
    )
