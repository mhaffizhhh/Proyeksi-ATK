import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import atk_core as core
from atk_core import lbl, rp

st.set_page_config(page_title="Proyeksi Pengeluaran ATK", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.environ.get("ATK_SAMPLE", os.path.join(HERE, "data_atk_contoh.csv"))
BIRU, ORANYE = "#2a6fdb", "#e8743b"


def jt(v):
    return f"{v/1e6:,.1f} jt"


def tabel(d, fmt_rp=True, **kw):
    """Tampilkan DataFrame dengan angka berformat ribuan; baris Subtotal/TOTAL/Lainnya ditebalkan."""
    d = d.copy()
    kol_angka = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
    f = {c: "{:,.0f}" for c in kol_angka}
    for c in kol_angka:
        if str(c).startswith(("Porsi", "% dari", "MAPE", "% baris")):
            f[c] = "{:.1f}"
        if "Jumlah Pengajuan per bulan" in str(c):
            f[c] = "{:,.1f}"
    sty = d.style.format(f, na_rep="")
    first = d.iloc[:, 0].astype(str)
    tebal = first.str.startswith(("Subtotal ", "TOTAL", "Lainnya ("))
    sty = sty.apply(lambda r: ["font-weight: bold; background-color: #eef2f8; color: #1a1a1a" if tebal.loc[r.name] else ""] * len(r), axis=1)
    proy = [c for c in d.columns if "(proyeksi)" in str(c) or str(c).startswith("Total proyeksi")]
    if proy:
        sty = sty.set_properties(subset=proy, **{"background-color": "#fdeee3", "color": "#1a1a1a"})
    st.dataframe(sty, hide_index=True, width="stretch", **kw)


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Data")
up = st.sidebar.file_uploader("Unggah file (.csv atau .xlsx)", type=["csv", "xlsx", "xls", "xlsm"])
pakai_contoh = st.sidebar.checkbox("Pakai data contoh", value=up is None and os.path.exists(SAMPLE))
sheet = 0
if up is not None and up.name.lower().endswith((".xlsx", ".xls", ".xlsm")):
    try:
        nama_sheet = pd.ExcelFile(up).sheet_names
        sheet = st.sidebar.selectbox("Sheet", nama_sheet)
        up.seek(0)
    except Exception:
        sheet = 0

st.sidebar.header("Pengaturan")
horizon = st.sidebar.slider("Berapa bulan ke depan diproyeksikan", 1, 12, 3)
model_pick = st.sidebar.selectbox("Model untuk proyeksi", ["Ensemble", "auto", *[m for m in core.NAMA_MODEL if m != "Ensemble"]],
)
n_last = st.sidebar.number_input("Analisis: N bulan terakhir", 1, 12, 3)
semua = st.sidebar.checkbox("Porsi dihitung dari semua bulan", value=False)
n_porsi = None if semua else st.sidebar.number_input("Porsi per Nama Barang / Cabang dari N bulan terakhir", 1, 24, 3, disabled=semua)
cap_outlier = st.sidebar.checkbox("Potong bulan outlier sebelum dimodelkan", value=False)
drop_partial = st.sidebar.checkbox("Buang bulan terakhir (datanya belum penuh sebulan)", value=False)

st.title("Proyeksi Pengeluaran Bulanan ATK")

if up is None and not pakai_contoh:
    st.info("Unggah file di sidebar atau centang Pakai data contoh.")
    st.stop()


@st.cache_data(show_spinner="Menghitung...")
def hitung(isi, nama, sheet, horizon, model_pick, n_last, n_porsi, cap_outlier, drop_partial):
    import io
    src = io.BytesIO(isi) if isi is not None else SAMPLE
    raw = core.baca_file(src, nama or SAMPLE, sheet)
    return core.jalankan(raw, horizon, model_pick, n_last, n_porsi, cap_outlier, drop_partial)


try:
    if up is not None:
        R = hitung(up.getvalue(), up.name, sheet, horizon, model_pick, int(n_last), n_porsi if n_porsi is None else int(n_porsi),
                   cap_outlier, drop_partial)
    else:
        R = hitung(None, None, 0, horizon, model_pick, int(n_last), n_porsi if n_porsi is None else int(n_porsi),
                   cap_outlier, drop_partial)
except Exception as e:
    st.error(f"Gagal memproses data: {e}")
    st.stop()

m, fc, lo, hi = R["monthly"], R["fc"], R["lo"], R["hi"]
t1, t2, t3, t4, t5, t6, t7, t9, t8 = st.tabs(["Ringkasan", "Kualitas data", "Eksplorasi", "Proyeksi dan backtest",
                                              "Per Nama Barang dan Cabang", "Tabel Cabang × Nama Barang",
                                              "Analisis penurunan", "Asal angka", "Unduh Excel"])

# ------------------------------------------------------------------ Ringkasan
with t1:
    c = st.columns(3)
    c[0].metric(f"Pengeluaran {m.index[-1]} (bulan terakhir di data)", rp(m['Pengeluaran'].iloc[-1]))
    c[1].metric(f"Proyeksi {R['bulan_depan'][0]}", rp(fc[0]))
    c[2].metric(f"Total proyeksi {horizon} bulan", rp(fc.sum()))
    hist = pd.DataFrame({"Bulan": [str(p) for p in m.index], "Pengeluaran": R["y_raw"], "Jenis": "Aktual"})
    proy = pd.DataFrame({"Bulan": R["bulan_depan"], "Pengeluaran": fc, "Jenis": "Proyeksi", "lo": lo, "hi": hi})
    sambung = pd.concat([hist.tail(1).assign(lo=hist["Pengeluaran"].iloc[-1], hi=hist["Pengeluaran"].iloc[-1], Jenis="Proyeksi"), proy])
    urut = list(hist["Bulan"]) + R["bulan_depan"]
    x = alt.X("Bulan:N", sort=urut, title=None)
    y = alt.Y("Pengeluaran:Q", title="Rp", axis=alt.Axis(format="~s"))
    ch = (alt.Chart(sambung).mark_area(opacity=.15, color=ORANYE).encode(x=x, y="lo:Q", y2="hi:Q")
          + alt.Chart(hist).mark_line(point=True, color=BIRU).encode(x=x, y=y, tooltip=["Bulan", alt.Tooltip("Pengeluaran:Q", format=",.0f")])
          + alt.Chart(sambung).mark_line(point=True, color=ORANYE, strokeDash=[6, 4]).encode(x=x, y=y, tooltip=["Bulan", alt.Tooltip("Pengeluaran:Q", format=",.0f")]))
    st.altair_chart(ch.properties(height=340, title="Pengeluaran bulanan ATK"), width="stretch")
    tabel(R["forecast"])
    if m["Outlier"].any():
        st.warning("Bulan yang terdeteksi outlier: " + ", ".join(str(p) for p in m.index[m["Outlier"].values]))

# ------------------------------------------------------------------ Kualitas data
with t2:
    st.subheader("Laporan kualitas data")
    st.dataframe(R["kualitas"].astype({"Nilai": str}), hide_index=True)
    st.subheader("Jumlah baris menurut sumber")
    st.dataframe(R["sumber_cnt"], hide_index=True)
    st.subheader("Nama yang disamakan penulisannya")
    st.dataframe(R["penyamaan"], hide_index=True, width="stretch")
    st.subheader("Baris BELI dengan Total kosong")
    st.dataframe(R["kosong_tbl"], hide_index=True, width="stretch")
    st.subheader("Contoh 5 baris pertama data mentah")
    st.dataframe(R["raw"].head(), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Eksplorasi
with t3:
    a, b = st.columns(2)
    dom = list(R["cnt_ecom"].columns); rng = [R["warna_ecom"][c] for c in dom]
    skala = alt.Scale(domain=dom, range=rng)
    pe = R["peng_ecom"].reset_index().astype({"Bulan": str}).melt("Bulan", var_name="E-commerce", value_name="Pengeluaran")
    a.altair_chart(alt.Chart(pe).mark_bar().encode(
        x=alt.X("Bulan:N", sort=None, title=None), y=alt.Y("Pengeluaran:Q", axis=alt.Axis(format="~s")),
        color=alt.Color("E-commerce:N", scale=skala), order=alt.Order("E-commerce:N"),
        tooltip=["Bulan", "E-commerce", alt.Tooltip("Pengeluaran:Q", format=",.0f")]).properties(
        title="Pengeluaran per bulan menurut E-commerce (baris BELI)", height=280), width="stretch")
    cn = R["cnt_ecom"].reset_index().astype({"Bulan": str}).melt("Bulan", var_name="E-commerce", value_name="Jumlah baris")
    b.altair_chart(alt.Chart(cn).mark_bar().encode(
        x=alt.X("Bulan:N", sort=None, title=None), y="Jumlah baris:Q",
        color=alt.Color("E-commerce:N", scale=skala), order=alt.Order("E-commerce:N"),
        tooltip=["Bulan", "E-commerce", "Jumlah baris"]).properties(title="Jumlah baris per bulan menurut E-commerce", height=280),
        width="stretch")
    a, b = st.columns(2)
    a.altair_chart(alt.Chart(R["top_barang"]).mark_bar(color=BIRU).encode(
        y=alt.Y("Nama Barang:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)), x=alt.X("Total:Q", axis=alt.Axis(format="~s")),
        tooltip=["Nama Barang", alt.Tooltip("Total:Q", format=",.0f")]).properties(title="Top 10 Nama Barang menurut Total (seluruh bulan)", height=300),
        width="stretch")
    b.altair_chart(alt.Chart(R["total_cabang"]).mark_bar(color=BIRU).encode(
        y=alt.Y("Cabang:N", sort="-x", title=None), x=alt.X("Total:Q", axis=alt.Axis(format="~s")),
        tooltip=["Cabang", alt.Tooltip("Total:Q", format=",.0f")]).properties(title="Total per Cabang (seluruh bulan)", height=300),
        width="stretch")
    st.subheader("Total per E-commerce")
    tabel(R["total_ecom"])
    st.subheader("Total per bulan")
    tm = m[["Pengeluaran", "Jumlah_baris", "Outlier"]].copy(); tm.index = tm.index.astype(str)
    st.dataframe(tm.reset_index().style.format({"Pengeluaran": "{:,.0f}", "Jumlah_baris": "{:,.0f}"}), hide_index=True)

# ------------------------------------------------------------------ Proyeksi dan backtest
with t4:
    ms = list(m.index)
    uji = ms[R["min_train"]:]
    st.subheader("Hasil backtest")
    st.dataframe(R["bt"].style.format({"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "MAPE %": "{:.1f}"}), hide_index=True)
    st.subheader("Hasil proyeksi")
    tabel(R["forecast"])
    st.subheader("Jumlah seluruh bulan ke depan")
    tabel(R["tot_h"])
    st.subheader("Proyeksi semua model (pembanding)")
    tabel(R["compare"])

# ------------------------------------------------------------------ Per barang dan cabang
with t5:
    st.subheader("Ringkasan Pengeluaran total bulanan")
    tabel(R["ringkas_total"].reset_index())
    st.subheader("Per Nama Barang")
    tabel(R["by_barang"].reset_index())
    st.subheader("Per Cabang")
    tabel(R["by_cabang"].reset_index())

# ------------------------------------------------------------------ Pivot
with t6:
    st.subheader("Ringkasan Pengeluaran total bulanan")
    tabel(R["ringkas_total"].reset_index())
    pt = R["pivot_tbl"]
    cabs = ["(semua)"] + [c for c in pt["Cabang"] if not str(c).startswith(("Subtotal ", "TOTAL"))]
    cabs = list(dict.fromkeys(cabs))
    pilih = st.selectbox("Filter Cabang", cabs)
    if pilih != "(semua)":
        pt = pt[pt["Cabang"].isin([pilih, f"Subtotal {pilih}"])]
    tabel(pt, height=min(38 * (len(pt) + 1), 700))

# ------------------------------------------------------------------ Analisis penurunan
with t7:
    P = R["penurunan"]
    if P is None:
        st.warning("Bulan di data tidak cukup untuk dibagi menjadi kelompok AWAL dan AKHIR. Kecilkan N bulan terakhir di sidebar.")
    else:
        for k in P["kelompok"]:
            st.write("- " + k)
        for k in P["kalimat"]:
            st.write("- " + k)
        a, b = st.columns(2)
        pn = P["penyebab"].copy()
        pn["Arah"] = np.where(pn["Rp (AKHIR − AWAL)"] < 0, "turun", "naik")
        a.altair_chart(alt.Chart(pn).mark_bar().encode(
            x=alt.X("Penyebab:N", sort=None, title=None, axis=alt.Axis(labelAngle=-20, labelLimit=160)),
            y=alt.Y("Rp (AKHIR − AWAL):Q", axis=alt.Axis(format="~s")),
            color=alt.Color("Arah:N", scale=alt.Scale(domain=["turun", "naik"], range=[ORANYE, BIRU]), legend=None),
            tooltip=["Penyebab", alt.Tooltip("Rp (AKHIR − AWAL):Q", format=",.0f")]).properties(
            title=f"Perubahan rata-rata Pengeluaran sebulan: {P['A']} → {P['Z']}", height=320), width="stretch")
        tb = P["tabel"][["Nama Barang", "Unit", "Selisih Total (AKHIR − AWAL)"]].copy()
        tb["Barang"] = tb["Nama Barang"] + " (" + tb["Unit"].astype(str) + ")"
        tb = pd.concat([tb.head(7), tb.tail(3)]).drop_duplicates("Barang")
        tb["Arah"] = np.where(tb["Selisih Total (AKHIR − AWAL)"] < 0, "turun", "naik")
        b.altair_chart(alt.Chart(tb).mark_bar().encode(
            y=alt.Y("Barang:N", sort=None, title=None),
            x=alt.X("Selisih Total (AKHIR − AWAL):Q", axis=alt.Axis(format="~s")),
            color=alt.Color("Arah:N", scale=alt.Scale(domain=["turun", "naik"], range=[ORANYE, BIRU]), legend=None),
            tooltip=["Barang", alt.Tooltip("Selisih Total (AKHIR − AWAL):Q", format=",.0f")]).properties(
            title="Nama Barang yang paling mempengaruhi selisih Total (AKHIR − AWAL)", height=320), width="stretch")
        st.subheader("Ringkasan per bulan")
        rg = P["ringkas"].reset_index()
        st.dataframe(rg.style.format({c: "{:,.0f}" for c in rg.columns[1:]}).format({"% baris STOK+RECYCLE": "{:.1f}"}), hide_index=True, width="stretch")
        st.subheader("Per Nama Barang (urut dari yang paling menurunkan Total)")
        tabel(P["tabel"])
        st.subheader("Per Cabang")
        tabel(P["by_cab"].reset_index())
        st.subheader("Per E-commerce")
        tabel(P["by_plat"].reset_index())

# ------------------------------------------------------------------ Asal angka
with t9:
    PJ = R["penjelasan"]
    st.subheader("Dari data mentah sampai angka proyeksi")
    st.table(PJ["alur"].set_index("Langkah"))
    _n, _f = PJ["rumus_bulan"].split(": ", 1)
    st.write(_n + ":"); st.code(_f, language="text", wrap_lines=True)
    st.subheader("Asal proyeksi total per bulan")
    tabel(PJ["asal"])
    st.write(PJ["catatan_asal"])
    st.subheader("Penelusuran satu angka, langkah demi langkah")
    st.write("Tiga contoh memakai angka dari datamu: baris teratas di tabel Per Nama Barang, Per Cabang, dan Cabang × Nama Barang.")
    for judul, tb, rumus in PJ["jejak"]:
        st.markdown(f"**{judul}**")
        st.table(tb.set_index("Langkah"))
        for r_ in rumus:
            if r_.startswith("Rumus Excel mengacu"):
                st.write(r_)
            else:
                nama_, isi_ = r_.split(": ", 1)
                st.write(nama_ + ":"); st.code(isi_, language="text", wrap_lines=True)
    st.subheader("Arti kolom tabel Per Nama Barang dan Per Cabang")
    st.table(PJ["kol_bc"].set_index("Kolom"))
    st.subheader("Arti kolom tabel Cabang × Nama Barang")
    st.table(PJ["kol_pv"].set_index("Kolom"))

# ------------------------------------------------------------------ Unduh
with t8:
    if "xlsx" not in st.session_state or st.session_state.get("xlsx_key") != id(R):
        st.session_state["xlsx"] = core.build_excel(R); st.session_state["xlsx_key"] = id(R)
    st.download_button("Unduh hasil_proyeksi_atk.xlsx", st.session_state["xlsx"], file_name="hasil_proyeksi_atk.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
