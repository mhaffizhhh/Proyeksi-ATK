import io
import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import atk_core as core
from atk_core import lbl, rp

st.set_page_config(page_title="Proyeksi Pengeluaran ATK", layout="wide")
if not hasattr(core, "VERSION") or not hasattr(core, "proyeksi_rupiah"):
    st.error("atk_core.py masih versi lama. Ganti atk_core.py (dan app.py) di GitHub dengan versi terbaru, lalu muat ulang halaman.")
    st.stop()
HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.environ.get("ATK_SAMPLE", os.path.join(HERE, "data_atk_contoh.csv"))
BIRU, ORANYE = "#2a6fdb", "#e8743b"


def tabel(d, desimal=(), **kw):
    """DataFrame dengan angka berformat ribuan; baris Subtotal/TOTAL/Lainnya ditebalkan, kolom proyeksi berlatar oranye muda."""
    d = d.copy()
    kol_angka = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
    f = {c: "{:,.0f}" for c in kol_angka}
    for c in kol_angka:
        if str(c).startswith(("Porsi", "% dari", "MAPE", "% baris")):
            f[c] = "{:.1f}"
        if "Jumlah Realisasi per bulan" in str(c):
            f[c] = "{:,.1f}"
    for c in kol_angka:
        n = str(c)
        if "%" in n or any(k in n for k in desimal):
            f[c] = "{:,.1f}"
    sty = d.style.format(f, na_rep="")
    first = d.iloc[:, 0].astype(str)
    tebal = first.str.startswith(("Subtotal ", "TOTAL", "Lainnya ("))
    sty = sty.apply(lambda r: ["font-weight: bold; background-color: #eef2f8; color: #1a1a1a" if tebal.loc[r.name] else ""] * len(r), axis=1)
    proy = [c for c in d.columns if "(proyeksi)" in str(c) or str(c).startswith("Total proyeksi")]
    if proy:
        sty = sty.set_properties(subset=proy, **{"background-color": "#fdeee3", "color": "#1a1a1a"})
    st.dataframe(sty, hide_index=True, width="stretch", **kw)


def baca_manual(teks):
    out = {}
    for baris in teks.splitlines():
        if "=>" in baris:
            a, b = baris.split("=>", 1)
            if a.strip() and b.strip():
                out[a.strip()] = b.strip()
    return out


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Data")
up = st.sidebar.file_uploader("Unggah file (.csv atau .xlsx)", type=["csv", "xlsx", "xls", "xlsm"])
pakai_contoh = st.sidebar.checkbox("Pakai data contoh", value=up is None and os.path.exists(SAMPLE))
sheet = 0
if up is not None and up.name.lower().endswith((".xlsx", ".xls", ".xlsm")):
    try:
        sheet = st.sidebar.selectbox("Sheet", pd.ExcelFile(up).sheet_names)
        up.seek(0)
    except Exception:
        sheet = 0
tahun = st.sidebar.number_input("Tahun untuk kolom Bulan yang hanya berisi nama bulan", 2000, 2100, 2026)

st.sidebar.header("Pengaturan")
horizon = st.sidebar.slider("Berapa bulan ke depan diproyeksikan", 1, 12, 3)
teknis = st.sidebar.checkbox("Tampilkan detail teknis (untuk analis)", value=False)
with st.sidebar.expander("Pengaturan lanjutan"):
    model_pick = st.selectbox("Model untuk proyeksi total", ["auto", *core.NAMA_MODEL],
                              help="Auto memakai backtest, aturan parsimoni, dan diagnostik tren dari atk_core.py.")
    n_last = st.number_input("Analisis penurunan: N bulan terakhir", 1, 12, 5)
    semua = st.checkbox("Porsi dihitung dari semua bulan", value=False)
    n_porsi = None if semua else st.number_input("Porsi per Nama Barang / Cabang dari N bulan terakhir", 1, 24, 5, disabled=semua)
    cap_outlier = st.checkbox("Potong bulan outlier sebelum dimodelkan", value=False)
    drop_partial = st.checkbox("Buang bulan terakhir (datanya belum penuh sebulan)", value=False)
    st.caption("Penyamaan salah ketik: satu baris, tulisan di data => tulisan baku")
    manual_txt = st.text_area("Penyamaan", "\n".join(f"{a_} => {b_}" for a_, b_ in core.PENYAMAAN_MANUAL.items()),
                              height=200, label_visibility="collapsed")

st.title("Proyeksi Pengeluaran Bulanan ATK")

if up is None and not pakai_contoh:
    st.info("Unggah file di sidebar atau centang Pakai data contoh.")
    st.stop()


@st.cache_data(show_spinner="Menghitung...")
def hitung(isi, nama, sheet, horizon, model_pick, n_last, n_porsi, cap_outlier, drop_partial, tahun, manual_txt, versi=core.VERSION):
    src = io.BytesIO(isi) if isi is not None else SAMPLE
    raw = core.baca_file(src, nama or SAMPLE, sheet)
    return core.jalankan(raw, horizon, model_pick, n_last, n_porsi, cap_outlier, drop_partial, tahun,
                         baca_manual(manual_txt), abaikan_realisasi=("Tidak Realisasi",))


try:
    arg = (horizon, model_pick, int(n_last), None if n_porsi is None else int(n_porsi), cap_outlier, drop_partial, int(tahun), manual_txt)
    R = hitung(up.getvalue(), up.name, sheet, *arg) if up is not None else hitung(None, None, 0, *arg)
except Exception as e:
    st.error(f"Gagal memproses data: {e}")
    st.stop()

for _c in R.get("catatan_tahun", []):
    st.warning(_c)

try:
    PJ = core.proyeksi_jumlah(R)
except Exception:
    PJ = None
try:
    PR = core.proyeksi_rupiah(R)
except Exception:
    PR = None
m, fc, lo, hi = R["monthly"], R["fc"], R["lo"], R["hi"]
# Satu himpunan bulan aktif dipakai untuk seluruh tampilan analitis. Jika bulan terakhir
# dibuang dari pemodelan, bulan itu juga tidak muncul di eksplorasi dan rekap.
analysis_df = R["df"][R["df"]["bulan"].isin(m.index)].copy()
cnt_ek, peng_ek, warna_ek = core.agregat_dim(analysis_df, m, "ekspedisi")
top_barang = (analysis_df.groupby("barang")["pengeluaran"].sum().sort_values(ascending=False).head(10)
              .rename("Total").rename_axis("Nama Barang").reset_index())
total_cabang = (analysis_df.groupby("cabang")["pengeluaran"].sum().sort_values(ascending=False)
                .rename("Total").rename_axis("Cabang").reset_index())
total_ekspedisi = (analysis_df.groupby("ekspedisi").agg(Total=("pengeluaran", "sum"), Jumlah_baris=("barang", "size"))
                   .rename(columns={"Jumlah_baris": "Jumlah baris"})
                   .sort_values(["Total", "Jumlah baris"], ascending=False).rename_axis("Ekspedisi").reset_index())
realisasi_tbl = (analysis_df.groupby("realisasi_ket").agg(**{"Jumlah baris": ("barang", "size"),
                 "Baris Total Price terisi": ("pengeluaran", "count"), "Total Price (Rp)": ("pengeluaran", "sum")})
                 .assign(**{"Baris Total Price kosong": lambda x: x["Jumlah baris"]-x["Baris Total Price terisi"]})
                 .sort_values("Total Price (Rp)", ascending=False).rename_axis("Jumlah Realisasi").reset_index())
nama_tab = ["Ringkasan", "Per Nama Barang dan Cabang", "Tabel Cabang × Nama Barang", "Eksplorasi", "Analisis penurunan",
            "Rekap per bulan", "Unduh Excel"] + (["Kualitas data", "Proyeksi dan backtest"] if teknis else [])
_t = st.tabs(nama_tab)
t1, t5, t6, t3, t7, t9, t8 = _t[:7]
t2, t4 = (_t[7], _t[8]) if teknis else (None, None)

# ------------------------------------------------------------------ Ringkasan
with t1:
    c = st.columns(3)
    c[0].metric(f"Pengeluaran {m.index[-1]} (bulan terakhir di data)", rp(m["Pengeluaran"].iloc[-1]))
    c[1].metric(f"Proyeksi {R['bulan_depan'][0]}", rp(fc[0]))
    c[2].metric(f"Total proyeksi {horizon} bulan", rp(fc.sum()))
    hist = pd.DataFrame({"Bulan": [str(p) for p in m.index], "Pengeluaran": R["y_raw"], "Jenis": "Aktual"})
    proy = pd.DataFrame({"Bulan": R["bulan_depan"], "Pengeluaran": fc, "Jenis": "Proyeksi", "lo": lo, "hi": hi})
    sambung = pd.concat([hist.tail(1).assign(lo=hist["Pengeluaran"].iloc[-1], hi=hist["Pengeluaran"].iloc[-1], Jenis="Proyeksi"), proy])
    urut = list(hist["Bulan"]) + R["bulan_depan"]
    x = alt.X("Bulan:N", sort=urut, title=None)
    y = alt.Y("Pengeluaran:Q", title="Rp", axis=alt.Axis(format="~s"))
    tip = ["Bulan", alt.Tooltip("Pengeluaran:Q", format=",.0f")]
    ch = (alt.Chart(sambung).mark_area(opacity=.15, color=ORANYE).encode(x=x, y="lo:Q", y2="hi:Q")
          + alt.Chart(hist).mark_line(point=True, color=BIRU).encode(x=x, y=y, tooltip=tip)
          + alt.Chart(sambung).mark_line(point=True, color=ORANYE, strokeDash=[6, 4]).encode(x=x, y=y, tooltip=tip))
    st.altair_chart(ch.properties(height=340, title="Pengeluaran bulanan ATK"), width="stretch")
    tabel(R["forecast"])
    if m["Outlier"].any():
        st.warning("Bulan yang terdeteksi outlier: " + ", ".join(str(p) for p in m.index[m["Outlier"].values]))

# ------------------------------------------------------------------ Kualitas data
if t2 is not None:
    with t2:
        st.subheader("Laporan kualitas data")
        st.dataframe(R["kualitas"].astype({"Nilai": str}), hide_index=True)
        st.subheader("Total Price menurut isi Jumlah Realisasi")
        tabel(R["realisasi_tbl"])
        st.subheader("Nama yang disamakan penulisannya")
        st.dataframe(R["penyamaan"], hide_index=True, width="stretch")
        st.subheader("Baris dengan Total Price kosong")
        st.dataframe(R["kosong_tbl"], hide_index=True, width="stretch")
        st.subheader("Contoh 5 baris pertama data mentah")
        st.dataframe(R["raw"].head(), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Eksplorasi
with t3:
    a, b = st.columns(2)
    dom = list(peng_ek.columns)
    skala = alt.Scale(domain=dom, range=[warna_ek[c_] for c_ in dom])
    pe = peng_ek.reset_index().astype({"Bulan": str}).melt("Bulan", var_name="Ekspedisi", value_name="Pengeluaran")
    a.altair_chart(alt.Chart(pe).mark_bar().encode(
        x=alt.X("Bulan:N", sort=None, title=None), y=alt.Y("Pengeluaran:Q", axis=alt.Axis(format="~s")),
        color=alt.Color("Ekspedisi:N", scale=skala), order=alt.Order("Ekspedisi:N"),
        tooltip=["Bulan", "Ekspedisi", alt.Tooltip("Pengeluaran:Q", format=",.0f")]).properties(
        title="Pengeluaran per bulan menurut Ekspedisi", height=280), width="stretch")
    cn = cnt_ek.reset_index().astype({"Bulan": str}).melt("Bulan", var_name="Ekspedisi", value_name="Jumlah baris")
    b.altair_chart(alt.Chart(cn).mark_bar().encode(
        x=alt.X("Bulan:N", sort=None, title=None), y="Jumlah baris:Q",
        color=alt.Color("Ekspedisi:N", scale=skala), order=alt.Order("Ekspedisi:N"),
        tooltip=["Bulan", "Ekspedisi", "Jumlah baris"]).properties(title="Jumlah baris per bulan menurut Ekspedisi", height=280),
        width="stretch")
    a, b = st.columns(2)
    a.altair_chart(alt.Chart(top_barang).mark_bar(color=BIRU).encode(
        y=alt.Y("Nama Barang:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
        x=alt.X("Total:Q", axis=alt.Axis(format="~s")),
        tooltip=["Nama Barang", alt.Tooltip("Total:Q", format=",.0f")]).properties(title="Top 10 Nama Barang menurut Total Price", height=300),
        width="stretch")
    b.altair_chart(alt.Chart(total_cabang).mark_bar(color=BIRU).encode(
        y=alt.Y("Cabang:N", sort="-x", title=None), x=alt.X("Total:Q", axis=alt.Axis(format="~s")),
        tooltip=["Cabang", alt.Tooltip("Total:Q", format=",.0f")]).properties(title="Total Price per Cabang", height=300),
        width="stretch")
    rt = realisasi_tbl.head(10)
    st.altair_chart(alt.Chart(rt).mark_bar(color=BIRU).encode(
        y=alt.Y("Jumlah Realisasi:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)),
        x=alt.X("Total Price (Rp):Q", axis=alt.Axis(format="~s")),
        tooltip=["Jumlah Realisasi", alt.Tooltip("Total Price (Rp):Q", format=",.0f"), "Jumlah baris"]).properties(
        title="Total Price menurut isi Jumlah Realisasi (10 terbesar)", height=300), width="stretch")
    st.subheader("Total per Ekspedisi")
    tabel(total_ekspedisi)
    if drop_partial:
        st.info(f"Bulan terakhir ({m.index[-1]}) dikeluarkan dari analisis dan pemodelan sesuai pengaturan sidebar. Laporan kualitas data tetap merujuk pada file mentah.")
    st.subheader("Total per bulan")
    tm = m[["Pengeluaran", "Jumlah_baris", "Outlier"]].copy(); tm.index = tm.index.astype(str)
    st.dataframe(tm.reset_index().style.format({"Pengeluaran": "{:,.0f}", "Jumlah_baris": "{:,.0f}"}), hide_index=True)

# ------------------------------------------------------------------ Proyeksi dan backtest
if t4 is not None:
    with t4:
        st.subheader("Diagnostik tren")
        st.dataframe(R["diagnostik"], hide_index=True, width="stretch")
        st.caption("Uji tren membantu menentukan apakah model tren boleh dipilih otomatis; hasil uji bukan bukti sebab-akibat.")
        st.subheader("Hasil backtest")
        st.dataframe(R["bt"].style.format({"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "MAPE %": "{:.1f}"}), hide_index=True)
        st.write(R["catatan_bt"])
        st.subheader("Aktual vs proyeksi (backtest)")
        st.caption("Tiap bulan diproyeksikan hanya dari bulan-bulan sebelumnya. Selisih = aktual − proyeksi "
                   "(positif = proyeksi terlalu rendah). Baris terakhir: kolom Selisih mutlak = MAE, APE % = MAPE.")
        st.markdown(f"**Pengeluaran (Rp), model {R['best_name']}**")
        tabel(R["aktual_vs_proyeksi"])
        if PJ is None:
            st.warning("Tidak ada Jumlah Realisasi berisi angka.")
        else:
            st.markdown(f"**Jumlah Realisasi total, metode {PJ['metode_nama']}**")
            tabel(PJ["aktual_vs_total"], desimal=("Aktual", "Proyeksi", "Selisih"))
            st.markdown("**Jumlah Realisasi per Nama Barang dan Unit**")
            av = PJ["aktual_vs_proyeksi"]
            tabel(av, desimal=("proyeksi", "selisih", "MAE"), height=min(38 * (len(av) + 1), 700))
        if PR is not None:
            st.markdown(f"**Pengeluaran (Rp) per pasangan, metode {PR['metode_nama']}: backtest total bulanan**")
            tabel(PR["aktual_vs_total"])
            st.markdown("**Pengeluaran (Rp) per Nama Barang dan Unit**")
            tabel(PR["aktual_vs_proyeksi"], height=min(38 * (len(PR["aktual_vs_proyeksi"]) + 1), 700))
            st.markdown("**Pemilihan metode per deret, Pengeluaran (Rp)**")
            tabel(PR["bt_item"], desimal=("MASE", "Bias"))
        for catatan in R.get("catatan_bt_tambahan", []):
            st.caption(catatan)
        st.subheader("Pemilihan model")
        st.dataframe(R["seleksi"].style.format({"MAE": "{:,.0f}"}), hide_index=True, width="stretch")
        st.info(f"Model yang digunakan: **{R['best_name']}**. Model MAE terkecil: {R['auto_best']}; pilihan aturan parsimoni: {R['auto_pilihan']}.")
        st.subheader("Hasil proyeksi")
        tabel(R["forecast"])
        st.subheader("Jumlah seluruh bulan ke depan")
        tabel(R["tot_h"])
        st.subheader("Proyeksi semua model (pembanding)")
        tabel(R["compare"])
        st.subheader("Interpretasi dan batasan rentang prediksi")
        for catatan in R.get("catatan_fc", []):
            st.write("- " + catatan)
        st.subheader("Uji sensitivitas proyeksi")
        tabel(R["kepekaan"])
        st.caption(R.get("catatan_kepekaan", ""))

# ------------------------------------------------------------------ Per barang dan cabang
PILIH = ["Pengeluaran (Rp)", "Jumlah Realisasi"]


def sumber(pilih):
    """(ringkasan, per Nama Barang, per Cabang, pivot, nama ukuran, desimal) menurut pilihan."""
    X, nama = (PR, "Pengeluaran") if pilih == PILIH[0] else (PJ, "Jumlah Realisasi")
    if X is None:
        st.warning(f"Tidak ada {nama} berisi angka.")
        return None
    return X["ringkas"].reset_index(), X["by_barang"], X["by_cabang"], X["pivot"], nama


def dengan_penyebut(d):
    """Sisipkan kolom penyebut Porsi % (angka baris TOTAL, sama di semua baris) tepat sebelum kolom Porsi %."""
    porsi = next((c for c in d.columns if str(c).startswith("Porsi % (")), None)
    if porsi is None:
        return d
    periode = str(porsi)[len("Porsi % ("):-1]
    total = d.loc[d.iloc[:, 0].astype(str) == "TOTAL", f"Total {periode}"]
    if total.empty:
        return d
    d = d.copy()
    d.insert(d.columns.get_loc(porsi), f"Total semua {periode}", total.iloc[0])
    return d


with t5:
    S = sumber(st.radio("Tampilkan", PILIH, horizontal=True, key="ukr5"))
    if S:
        st.subheader(f"Ringkasan {S[4]} total bulanan")
        tabel(S[0], desimal=("Porsi",))
        st.subheader("Per Nama Barang dan Unit")
        tabel(dengan_penyebut(S[1]), desimal=("Porsi",), height=min(38 * (len(S[1]) + 1), 700))
        st.subheader("Per Cabang")
        tabel(dengan_penyebut(S[2]), desimal=("Porsi",))

# ------------------------------------------------------------------ Pivot
with t6:
    S = sumber(st.radio("Tampilkan", PILIH, horizontal=True, key="ukr6"))
    if S:
        st.subheader(f"Ringkasan {S[4]} total bulanan")
        tabel(S[0], desimal=("Porsi",))
        pt = dengan_penyebut(S[3])  # sebelum difilter, supaya baris TOTAL masih ada
        cabs = list(dict.fromkeys(["(semua)"] + [c_ for c_ in pt["Cabang"] if not str(c_).startswith(("Subtotal ", "TOTAL"))]))
        pilih = st.selectbox("Filter Cabang", cabs)
        if pilih != "(semua)":
            pt = pt[pt["Cabang"].isin([pilih, f"Subtotal {pilih}"])]
        tabel(pt, desimal=("Porsi",), height=min(38 * (len(pt) + 1), 700))

# ------------------------------------------------------------------ Analisis penurunan
with t7:
    P = R["penurunan"]
    if P is None:
        st.warning("Bulan di data tidak cukup untuk dibagi menjadi kelompok AWAL dan AKHIR. Kecilkan N bulan terakhir di sidebar.")
    else:
        for k in P["kelompok"]:
            st.write("- " + k)
        for k in P["kalimat"]:
            if not k.startswith("Uji permutasi"):
                st.write("- " + k.replace(f" | Jumlah Realisasi bukan angka {rp(0)}", ""))
        a, b = st.columns(2)
        pn = P["penyebab"]
        pn = pn[~((pn["Penyebab"] == "Karena Jumlah Realisasi bukan angka") & (pn["Rp (AKHIR − AWAL)"].round() == 0))].copy()
        pn["Arah"] = np.where(pn["Rp (AKHIR − AWAL)"] < 0, "turun", "naik")
        a.altair_chart(alt.Chart(pn).mark_bar().encode(
            x=alt.X("Penyebab:N", sort=None, title=None, axis=alt.Axis(labelAngle=-20, labelLimit=160)),
            y=alt.Y("Rp (AKHIR − AWAL):Q", axis=alt.Axis(format="~s")),
            color=alt.Color("Arah:N", scale=alt.Scale(domain=["turun", "naik"], range=[ORANYE, BIRU]), legend=None),
            tooltip=["Penyebab", alt.Tooltip("Rp (AKHIR − AWAL):Q", format=",.0f")]).properties(
            title=f"Perubahan rata-rata Pengeluaran sebulan: {P['A']} → {P['Z']}", height=320), width="stretch")
        tb = P["tabel"][["Nama Barang", "Unit", "Selisih Total Price (AKHIR − AWAL)"]].copy()
        tb["Barang"] = tb["Nama Barang"] + " (" + tb["Unit"].astype(str) + ")"
        tb = pd.concat([tb.head(7), tb.tail(3)]).drop_duplicates("Barang")
        tb["Arah"] = np.where(tb["Selisih Total Price (AKHIR − AWAL)"] < 0, "turun", "naik")
        b.altair_chart(alt.Chart(tb).mark_bar().encode(
            y=alt.Y("Barang:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=240)),
            x=alt.X("Selisih Total Price (AKHIR − AWAL):Q", axis=alt.Axis(format="~s")),
            color=alt.Color("Arah:N", scale=alt.Scale(domain=["turun", "naik"], range=[ORANYE, BIRU]), legend=None),
            tooltip=["Barang", alt.Tooltip("Selisih Total Price (AKHIR − AWAL):Q", format=",.0f")]).properties(
            title="Nama Barang yang paling mempengaruhi selisih Total Price", height=320), width="stretch")
        st.subheader("Ringkasan per bulan")
        rg = P["ringkas"].reset_index()
        st.dataframe(rg.style.format({c_: "{:,.0f}" for c_ in rg.columns[1:]}), hide_index=True, width="stretch")
        st.subheader("Per Nama Barang dan Unit (urut dari yang paling menurunkan Total Price)")
        tabel(P["tabel"].drop(columns="Karena Jumlah Realisasi bukan angka", errors="ignore"))
        st.subheader("Per Cabang")
        tabel(P["by_cab"].reset_index())
        st.subheader("Per Ekspedisi")
        tabel(P["by_ek"].reset_index())

# ------------------------------------------------------------------ Unduh
with t9:
    d_ = analysis_df
    c1, c2 = st.columns(2)
    ukuran = c1.radio("Tampilkan", list(core.UKURAN), horizontal=True)
    sumbu = c2.selectbox("Baris tabel", ["Nama Barang + Unit", "Cabang", "Ekspedisi", "Cabang × Nama Barang + Unit"])
    f1, f2, f3 = st.columns(3)
    p_cab = f1.multiselect("Filter Cabang", sorted(d_["cabang"].unique()))
    p_brg = f2.multiselect("Filter Nama Barang", sorted(d_["barang"].unique()))
    p_ek = f3.multiselect("Filter Ekspedisi", sorted(d_["ekspedisi"].unique()))
    semua_bln = [lbl([p]) for p in pd.period_range(d_["bulan"].min(), d_["bulan"].max(), freq="M")]
    p_bln = st.multiselect("Filter Bulan", semua_bln)
    baris = {"Nama Barang + Unit": ["barang", "unit"], "Cabang": ["cabang"], "Ekspedisi": ["ekspedisi"],
             "Cabang × Nama Barang + Unit": ["cabang", "barang", "unit"]}[sumbu]
    rk = core.rekap_bulanan(d_, baris, ukuran, p_cab or None, p_brg or None, p_ek or None, p_bln or None)
    tabel(rk, height=min(38 * (len(rk) + 1), 700))
    bln = [c_ for c_ in rk.columns if c_ not in core.NAMA_KOL.values() and c_ != "Total"]
    tot = rk.iloc[-1]
    gr = pd.DataFrame({"Bulan": bln, ukuran: [float(tot[b_]) for b_ in bln]})
    st.altair_chart(alt.Chart(gr).mark_bar(color=BIRU).encode(
        x=alt.X("Bulan:N", sort=bln, title=None), y=alt.Y(f"{ukuran}:Q", title=ukuran, axis=alt.Axis(format="~s")),
        tooltip=["Bulan", alt.Tooltip(f"{ukuran}:Q", format=",.0f")]).properties(height=260), width="stretch")

with t8:
    st.caption("Ekspor mempertahankan data mentah untuk audit. Jika opsi buang bulan terakhir aktif, rekap dan data bersih dalam hasil analisis menggunakan bulan aktif; data mentah tetap disertakan sebagai sumber.")
    R_export = dict(R)
    R_export["df"] = analysis_df
    if st.session_state.get("xlsx_key") != (id(R), drop_partial):
        st.session_state["xlsx"] = core.build_excel(R_export)
        st.session_state["xlsx_key"] = (id(R), drop_partial)
    st.download_button("Unduh hasil_proyeksi_atk.xlsx", st.session_state["xlsx"], file_name="hasil_proyeksi_atk.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
