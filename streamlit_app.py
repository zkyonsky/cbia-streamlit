import streamlit as st
import pandas as pd
import pickle
import altair as alt
import pydeck as pdk
import numpy as np
from Orange.data import Table

st.title("Dashboard Analitik DJPb")

# Sidebar Filter
st.sidebar.header("Menu Filter")
opsi = st.sidebar.selectbox("Pilih Model:", ["Klasifikasi", "Regresi"])

data = pd.read_csv("data/02_realisasi_anggaran_klasifikasi.csv")


@st.cache_resource
def load_prediction_model():
    with open("models/Best_model.pkcls", "rb") as model_file:
        return pickle.load(model_file)


tab_prediksi, tab_visualisasi = st.tabs(["Menu Prediksi", "Visualisasi"])

with tab_prediksi:
    st.header("Prediksi Realisasi 95%")
    st.markdown("Masukkan data input berikut dan klik tombol untuk melihat hasil prediksi.")

    col1, col2 = st.columns(2)
    with col1:
        jumlah_spm = st.number_input(
            "Jumlah SPM",
            min_value=1,
            max_value=200,
            value=10,
            step=1,
            format="%d",
        )
        revisi_dipa = st.number_input(
            "Revisi DIPA",
            min_value=0,
            max_value=5,
            value=1,
            step=1,
            format="%d",
        )
        deviasi_rpd_persen = st.number_input(
            "Deviasi RPD (%)",
            min_value=0.00,
            max_value=30.00,
            value=5.50,
            format="%.2f",
        )
    with col2:
        skor_ikpa = st.number_input(
            "Skor IKPA",
            min_value=70.00,
            max_value=100.00,
            value=85.00,
            format="%.2f",
        )
        tipe_satker = st.selectbox(
            "Tipe Satker",
            ["Dekonsentrasi", "Kantor Daerah", "Kantor Pusat", "Tugas Pembantuan"],
        )

    if st.button("Jalankan Prediksi", type="primary"):
        if opsi != "Klasifikasi":
            st.error("Model regresi belum tersedia.")
        else:
            model = load_prediction_model()
            nilai_input = {
                "jumlah_spm": float(jumlah_spm),
                "revisi_dipa": float(revisi_dipa),
                "deviasi_rpd_persen": deviasi_rpd_persen,
                "skor_ikpa": skor_ikpa,
            }
            fitur_model = []
            for fitur in model.domain.attributes:
                if fitur.name in nilai_input:
                    fitur_model.append(nilai_input[fitur.name])
                elif fitur.name.startswith("tipe_satker="):
                    fitur_model.append(
                        float(tipe_satker == fitur.name.removeprefix("tipe_satker="))
                    )
                else:
                    raise ValueError(f"Fitur model tidak dikenali: {fitur.name}")

            input_model = Table.from_numpy(
                model.domain,
                X=np.array([fitur_model], dtype=float),
                Y=np.array([np.nan]),
                metas=np.array([[""]], dtype=object),
            )
            hasil_prediksi = int(model(input_model)[0])
            probabilitas = model(input_model, model.Probs)[0][hasil_prediksi]
            label_prediksi = model.domain.class_vars[0].values[hasil_prediksi]

            st.success(f"Prediksi realisasi 95%: **{label_prediksi}**")
            st.write(f"Probabilitas prediksi: **{probabilitas:.1%}**")

with tab_visualisasi:
    st.header("Visualisasi Bubble Plot")
    st.markdown(
        "Grafik bubble menunjukkan skor IKPA terhadap deviasi RPD, dengan warna berdasarkan kolom `realisasi_tercapai_95persen`."
    )

    chart = (
        alt.Chart(data)
        .mark_circle(opacity=0.7, size=100)
        .encode(
            x=alt.X(
                "skor_ikpa",
                title="Skor IKPA",
                scale=alt.Scale(domain=[70, 100]),
            ),
            y=alt.Y("deviasi_rpd_persen", title="Deviasi RPD (%)"),
            color=alt.Color(
                "realisasi_tercapai_95persen:N",
                title="Realisasi Tercapai 95%",
            ),
            tooltip=[
                "kode_satker",
                "tipe_satker",
                "skor_ikpa",
                "deviasi_rpd_persen",
                "realisasi_tercapai_95persen",
            ],
        )
        .properties(width=900, height=550)
        .interactive()
    )
    st.altair_chart(chart, width=900)

    st.subheader("Distribusi Skor IKPA")
    histogram = (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X(
                "skor_ikpa:Q",
                bin=alt.Bin(maxbins=20),
                title="Skor IKPA",
            ),
            y=alt.Y("count():Q", title="Jumlah Data"),
            tooltip=[alt.Tooltip("count():Q", title="Jumlah Data")],
        )
        .properties(width=900, height=300)
    )
    st.altair_chart(histogram, width=900)

    st.subheader("Realisasi Tercapai 95% per Provinsi")
    koordinat_provinsi = {
        "Aceh": [96.7, 4.7],
        "Bali": [115.1, -8.3],
        "DKI Jakarta": [106.8, -6.2],
        "Jawa Barat": [107.6, -6.9],
        "Jawa Tengah": [110.1, -7.2],
        "Jawa Timur": [112.6, -7.5],
        "Kalimantan Timur": [116.4, 0.5],
        "Lampung": [105.4, -4.6],
        "NTB": [117.4, -8.7],
        "NTT": [121.1, -8.7],
        "Papua": [138.5, -4.3],
        "Riau": [101.8, 0.5],
        "Sulawesi Selatan": [119.9, -3.7],
        "Sumatera Barat": [100.4, -0.7],
        "Sumatera Utara": [99.0, 2.2],
    }
    jumlah_per_provinsi = (
        data.groupby(["provinsi", "realisasi_tercapai_95persen"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Ya", "Tidak"], fill_value=0)
    )
    data_peta = jumlah_per_provinsi.reset_index()
    data_peta["longitude"] = data_peta["provinsi"].map(
        lambda provinsi: koordinat_provinsi[provinsi][0]
    )
    data_peta["latitude"] = data_peta["provinsi"].map(
        lambda provinsi: koordinat_provinsi[provinsi][1]
    )
    data_peta["jumlah"] = data_peta["Ya"] + data_peta["Tidak"]
    data_peta["kategori_dominan"] = data_peta.apply(
        lambda baris: (
            "Imbang"
            if baris["Ya"] == baris["Tidak"]
            else "Ya"
            if baris["Ya"] > baris["Tidak"]
            else "Tidak"
        ),
        axis=1,
    )
    warna_kategori = {
        "Ya": [46, 160, 67, 190],
        "Tidak": [220, 53, 69, 190],
        "Imbang": [128, 128, 128, 190],
    }
    data_peta["warna"] = data_peta["kategori_dominan"].map(warna_kategori)
    data_peta["radius"] = 8000 + data_peta["jumlah"] * 300

    peta = pdk.Deck(
        layers=[
            pdk.Layer(
                "ScatterplotLayer",
                data=data_peta,
                get_position="[longitude, latitude]",
                get_radius="radius",
                get_fill_color="warna",
                pickable=True,
                auto_highlight=True,
            )
        ],
        initial_view_state=pdk.ViewState(
            latitude=-2.5,
            longitude=118,
            zoom=3.2,
            pitch=0,
        ),
        tooltip={
            "html": (
                "<b>{provinsi}</b><br/>"
                "Dominan: {kategori_dominan}<br/>"
                "Ya: {Ya}<br/>Tidak: {Tidak}"
            )
        },
    )
    st.pydeck_chart(peta, width="stretch")
    st.caption(
        "Warna menunjukkan kategori yang dominan di tiap provinsi; "
        "ukuran titik menunjukkan jumlah data. Arahkan kursor untuk melihat hitungan Ya/Tidak."
    )