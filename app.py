import io
import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import atk_core as core
import jadwal_pengajuan as jp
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
n_last = 5  # nilai tetap yang masih diminta core.jalankan

# ------------------------------------------------------------------ sidebar data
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
OTOMATIS = "Otomatis (MASE terkecil)"
pilih_metode = st.sidebar.selectbox("Metode proyeksi", [OTOMATIS, *[n_ for n_ in core.METODE_JUMLAH if n_ != core.NOL]])
metode = None if pilih_metode == OTOMATIS else pilih_metode
with st.sidebar.expander("Pengaturan lanjutan"):
    model_pick = "auto"
    semua = st.checkbox("Porsi dihitung dari semua bulan", value=False)
    n_porsi = None if semua else st.number_input("Porsi per Nama Barang / Cabang dari N bulan terakhir", 1, 24, 5, disabled=semua)
    cap_outlier = False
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
    try:
        raw = core.baca_file(src, nama or SAMPLE, sheet)
    except ValueError as e:
        if isi is None or "Bulan" not in str(e):
            raise
        raw = jp.ke_format_bulanan(isi, nama, sheet)  # file pengajuan bertanggal (baris kuning) dipakai juga untuk proyeksi bulanan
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
    PR = core.proyeksi_simulasi(R, "pengeluaran", False, metode=metode)
except Exception as e:
    st.error(f"Proyeksi gagal dihitung: {e}")
    st.stop()
try:
    PJ = core.proyeksi_simulasi(R, "qty_pakai", True, metode=metode)
except Exception:
    PJ = None
m = R["monthly"]
# Satu himpunan bulan aktif dipakai untuk seluruh tampilan analitis. Jika bulan terakhir
# dibuang dari pemodelan, bulan itu juga tidak muncul di eksplorasi dan rekap.
analysis_df = R["df"][R["df"]["bulan"].isin(m.index)].copy()
cnt_ek, peng_ek, warna_ek = core.agregat_dim(analysis_df, m, "ekspedisi")
top_barang = (analysis_df.groupby("barang")["pengeluaran"].sum().sort_values(ascending=False).head(10)
              .rename("Total").rename_axis("Nama Barang").reset_index())
total_cabang = (analysis_df.groupby("cabang")["pengeluaran"].sum().sort_values(ascending=False)
                .rename("Total").rename_axis("Cabang").reset_index())
realisasi_tbl = (analysis_df.groupby("realisasi_ket").agg(**{"Jumlah baris": ("barang", "size"),
                 "Baris Total Price terisi": ("pengeluaran", "count"), "Total Price (Rp)": ("pengeluaran", "sum")})
                 .assign(**{"Baris Total Price kosong": lambda x: x["Jumlah baris"]-x["Baris Total Price terisi"]})
                 .sort_values("Total Price (Rp)", ascending=False).rename_axis("Jumlah Realisasi").reset_index())
nama_tab = ["Total proyeksi bulanan", "Proyeksi per Nama Barang dan Cabang", "Proyeksi Cabang × Nama Barang", "Jadwal dan proyeksi mingguan",
            "Grafik data aktual", "Rekap aktual per bulan"] + (["Kualitas data", "Adu metode proyeksi"] if teknis else [])
_t = st.tabs(nama_tab)
t1, t5, t6, tj, t3, t9 = _t[:6]
t2, t4 = (_t[6], _t[7]) if teknis else (None, None)

# ------------------------------------------------------------------ Ringkasan
with t1:
    b = PR["bulanan"]
    tot = PR["ringkas"].iloc[0]
    kol_total = next(c for c in tot.index if str(c).startswith("Total proyeksi ("))
    c = st.columns(3)
    c[0].metric(f"Pengeluaran {m.index[-1]} (bulan terakhir di data)", rp(m["Pengeluaran"].iloc[-1]))
    c[1].metric(f"Proyeksi {b['Bulan'].iloc[0]}", rp(b["Proyeksi"].iloc[0]))
    c[2].metric(f"Total proyeksi {horizon} bulan", rp(tot[kol_total]))
    hist = pd.DataFrame({"Bulan": [lbl([p]) for p in m.index], "Pengeluaran": m["Pengeluaran"].values})
    proy = b.rename(columns={"Proyeksi": "Pengeluaran", "Kisaran bawah": "lo", "Kisaran atas": "hi"})
    akhir = hist["Pengeluaran"].iloc[-1]
    sambung = pd.concat([hist.tail(1).assign(lo=akhir, hi=akhir), proy])
    x = alt.X("Bulan:N", sort=list(hist["Bulan"]) + list(b["Bulan"]), title=None)
    y = alt.Y("Pengeluaran:Q", title="Rp", axis=alt.Axis(format="~s"))
    tip = ["Bulan", alt.Tooltip("Pengeluaran:Q", format=",.0f")]
    ch = (alt.Chart(sambung).mark_area(opacity=.15, color=ORANYE).encode(x=x, y="lo:Q", y2="hi:Q")
          + alt.Chart(hist).mark_line(point=True, color=BIRU).encode(x=x, y=y, tooltip=tip)
          + alt.Chart(sambung).mark_line(point=True, color=ORANYE, strokeDash=[6, 4]).encode(x=x, y=y, tooltip=tip))
    st.altair_chart(ch.properties(height=340, title="Pengeluaran bulanan ATK"), width="stretch")
    tabel(b)
    st.caption(f"Metode: {PR['metode_nama']}")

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
    if drop_partial:
        st.info(f"Bulan terakhir ({m.index[-1]}) dikeluarkan dari analisis dan pemodelan sesuai pengaturan sidebar. Laporan kualitas data tetap merujuk pada file mentah.")

# ------------------------------------------------------------------ Proyeksi dan backtest
if t4 is not None:
    with t4:
        for judul, X in (("Pengeluaran (Rp)", PR), ("Jumlah Realisasi", PJ)):
            if X is not None:
                st.subheader(f"Adu metode: {judul}")
                tabel(X["bt_item"], desimal=("MASE", "Bias"))
                st.caption(f"Dipakai: {X['metode_nama']}. MASE makin kecil makin akurat. "
                           f"Simulasi memakai {X['n_galat']} bulan galat backtest.")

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


def kolom_tampil(d, buka):
    """Kalau tidak dibuka, hanya kolom nama (teks) dan kolom proyeksi yang ditampilkan."""
    if buka:
        return d
    return d[[c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])
              or "(proyeksi)" in str(c) or str(c).startswith("Total proyeksi")]]


LABEL_BUKA = "Tampilkan data aktual dan porsi"

with t5:
    S = sumber(st.radio("Tampilkan", PILIH, horizontal=True, key="ukr5"))
    if S:
        buka = st.toggle(LABEL_BUKA, value=False, key="buka5")
        st.subheader(f"Ringkasan {S[4]} total bulanan")
        tabel(kolom_tampil(S[0], buka), desimal=("Porsi",))
        st.subheader("Per Nama Barang dan Unit")
        tabel(kolom_tampil(dengan_penyebut(S[1]), buka), desimal=("Porsi",), height=min(38 * (len(S[1]) + 1), 700))
        st.subheader("Per Cabang")
        tabel(kolom_tampil(dengan_penyebut(S[2]), buka), desimal=("Porsi",))

# ------------------------------------------------------------------ Pivot
with t6:
    S = sumber(st.radio("Tampilkan", PILIH, horizontal=True, key="ukr6"))
    if S:
        buka = st.toggle(LABEL_BUKA, value=False, key="buka6")
        st.subheader(f"Ringkasan {S[4]} total bulanan")
        tabel(kolom_tampil(S[0], buka), desimal=("Porsi",))
        pt = dengan_penyebut(S[3])  # sebelum difilter, supaya baris TOTAL masih ada
        cabs = list(dict.fromkeys(["(semua)"] + [c_ for c_ in pt["Cabang"] if not str(c_).startswith(("Subtotal ", "TOTAL"))]))
        pilih = st.selectbox("Filter Cabang", cabs)
        if pilih != "(semua)":
            pt = pt[pt["Cabang"].isin([pilih, f"Subtotal {pilih}"])]
        tabel(kolom_tampil(pt, buka), desimal=("Porsi",), height=min(38 * (len(pt) + 1), 700))

# ------------------------------------------------------------------ Rekap per bulan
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


# ------------------------------------------------------------------ Jadwal pengajuan
@st.cache_data(show_spinner="Menghitung jadwal pengajuan...")
def _jadwal(isi, nama, sheet, periode, label_bulan, piv_jumlah, piv_rp):
    d, info = jp.baca_pengajuan(isi, nama, sheet=sheet)
    per = [pd.Period(p, freq="M") for p in periode]
    h = jp.susun_mingguan(d, per, list(label_bulan), {"Jumlah Realisasi": (piv_jumlah, True), "Pengeluaran": (piv_rp, False)})
    return d, info, h


@st.cache_data(show_spinner="Menguji model pada data lampau...")
def _uji(isi, nama, sheet):
    d, _ = jp.baca_pengajuan(isi, nama, sheet=sheet)
    return jp.backtest(d)


with tj:
    bln_proy = [lbl([p]) for p in R["future_idx"]]
    st.subheader("Jadwal dan proyeksi mingguan")
    cj1, cj2 = st.columns([3, 1])
    up_j = cj1.file_uploader("Data pengajuan", type=["xlsx", "csv"], key="up_pengajuan", label_visibility="collapsed")
    contoh = os.path.join(HERE, "data_pengajuan_contoh.xlsx")
    pakai = cj2.checkbox("Pakai data contoh", value=False, key="pakai_pengajuan", disabled=not os.path.exists(contoh))
    isi_j = nama_j = None
    if up_j is not None:
        isi_j, nama_j = up_j.getvalue(), up_j.name
    elif up is not None and not pakai:
        isi_j, nama_j = up.getvalue(), up.name  # file yang sama dengan data utama
    elif pakai:
        isi_j, nama_j = open(contoh, "rb").read(), "data_pengajuan_contoh.xlsx"
    if isi_j is None:
        st.info("Belum ada data pengajuan.")
    else:
        try:
            sh = 0
            daftar = jp.nama_sheet(isi_j, nama_j)
            if len(daftar) > 1:
                sh = st.selectbox("Sheet", daftar, key="sheet_pengajuan")
            dj, info_j, hj = _jadwal(isi_j, nama_j, sh, tuple(str(p) for p in R["future_idx"]), tuple(bln_proy),
                                     PJ["pivot"] if PJ is not None else None, PR["pivot"])
        except Exception as e:
            st.error(f"File ini bukan format data pengajuan bertanggal: {e}")
            st.stop()
        if info_j["catatan"]:
            st.warning(info_j["catatan"])
        if hj["tanpa_jadwal"]:
            st.warning("Cabang berikut tidak ada di data pengajuan, jadi proyeksinya dibagi rata per minggu: " + ", ".join(hj["tanpa_jadwal"]))

        st.markdown(f"**Rencana pengajuan per Cabang** (dihitung dari {hj['t0'].strftime('%d/%m/%Y')})")
        rj = hj["rencana"]
        st.dataframe(rj.style.map(lambda v: "background-color: #f4b084; color: #1a1a1a" if v else "", subset=["Catatan"]),
                     hide_index=True, width="stretch")

        st.markdown("**Kalender: Cabang mana mengajukan di minggu mana**")
        st.dataframe(hj["kalender"].style.map(
            lambda v: "background-color: #f4b084; color: #1a1a1a" if v == "Pengajuan" else ("background-color: #ffe699; color: #1a1a1a" if v == "Bisa juga" else ""),
            subset=hj["lab"]), hide_index=True, width="stretch")

        st.markdown("**Proyeksi per minggu**")
        w1, w2 = st.columns(2)
        ukr_j = w1.radio("Tampilkan", [k for k in PILIH if (k.split(" (")[0] in hj["mingguan"])], horizontal=True, key="ukr_j")
        sumbu_j = w2.selectbox("Baris tabel", ["Nama Barang + Unit", "Cabang", "Cabang × Nama Barang + Unit"], key="sumbu_j")
        tb = hj["mingguan"][ukr_j.split(" (")[0]]
        f_cab = st.multiselect("Filter Cabang", sorted(tb["Cabang"].unique()), key="fcab_j")
        if f_cab:
            tb = tb[tb["Cabang"].isin(f_cab)]
        ag = jp.agregat(tb, sumbu_j)
        _pv = (PJ if ukr_j.startswith("Jumlah") else PR)["pivot"]
        _pv = _pv[~_pv["Cabang"].astype(str).str.startswith(("Subtotal ", "TOTAL")) & (_pv["Nama Barang"].astype(str) != "")]
        if f_cab:
            _pv = _pv[_pv["Cabang"].isin(f_cab)]
        _bulanan = float(_pv[[f"{l} (proyeksi)" for l in bln_proy]].sum().sum())
        _mingguan = float(tb[[c for c in tb.columns if str(c).startswith("Total proyeksi (")][0]].sum())
        if _bulanan == 0:
            st.info(f"Proyeksi bulanan {ukr_j} untuk pilihan ini memang 0 di tab 'Proyeksi Cabang × Nama Barang', jadi per minggu juga 0.")
        elif abs(_bulanan - _mingguan) > 0.5 + 1e-6 * _bulanan:
            st.error(f"Total per minggu ({_mingguan:,.0f}) tidak sama dengan proyeksi bulanan ({_bulanan:,.0f}). Kirim screenshot ini.")
        kol_nama = [c for c in ag.columns if c in ("Cabang", "Nama Barang", "Unit")]
        kol_tot = next(c for c in ag.columns if str(c).startswith("Total proyeksi ("))
        ag = ag[kol_nama + [kol_tot] + [c for c in ag.columns if c not in kol_nama and c != kol_tot]]
        kol_ang = [c for c in ag.columns if c not in kol_nama]
        fmt = (lambda v: "" if (pd.isna(v) or v == 0) else (f"{v:,.0f}"))
        sty = ag.style.format({c: fmt for c in kol_ang}).apply(
            lambda r: ["font-weight: bold; background-color: #eef2f8; color: #1a1a1a" if str(r.iloc[0]).startswith("TOTAL") else ""] * len(r), axis=1)
        sty = sty.set_properties(subset=[kol_tot], **{"background-color": "#fdeee3", "color": "#1a1a1a"})
        st.dataframe(sty, hide_index=True, width="stretch", height=min(38 * (len(ag) + 1), 700))
        st.download_button("Unduh Excel", jp.excel_procurement(hj), "rencana_pengajuan_atk.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_jadwal")

        if teknis:
            st.divider()
            st.markdown("**Detail teknis (untuk analis)**")
            st.write({k: v for k, v in info_j["kolom"].items()})
            pk = jp.pemeriksaan(dj)
            st.caption(f"Nomor pengajuan dengan tanggal/Cabang ganda: {pk['nomor_ganda']}. Barang dobel dalam satu pengajuan: {pk['barang_dobel']}. "
                       f"Cabang-bulan dengan 2 pengajuan atau lebih: {pk['cabang_bulan_ganda']}.")
            st.markdown("Jumlah pengajuan per Cabang per bulan")
            st.dataframe(pk["per_bulan"], hide_index=True, width="stretch")
            st.markdown("Pasangan Cabang-barang yang baris, pengajuan, dan bulannya tidak sama")
            st.dataframe(pk["selisih"], hide_index=True, width="stretch")
            if st.button("Jalankan uji model (backtest)", key="bt_jadwal"):
                bt = _uji(isi_j, nama_j, sh)
                if bt is None:
                    st.warning("Data terlalu pendek untuk diuji.")
                elif bt["meleset_model"] is None:
                    st.warning("Belum ada Cabang dengan cukup pengajuan untuk diuji.")
                else:
                    st.caption(f"Meleset tanggal pengajuan Cabang berikutnya (median dari {bt['n_cabang_uji']} uji): model {bt['meleset_model']:.0f} hari, "
                               f"dasar (jarak median biasa) {bt['meleset_dasar']:.0f} hari. Kalau model tidak lebih kecil dari dasar, "
                               f"pembagian ke minggu tidak lebih baik dari menebak pakai jarak biasa.")
