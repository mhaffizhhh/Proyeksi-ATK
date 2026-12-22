import io
import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import atk_core as core
from atk_core import lbl, rp

st.set_page_config(page_title="Dashboard Pengadaan ATK", layout="wide")
if not hasattr(core, "VERSION") or not hasattr(core, "rekap_bulanan"):
    st.error("atk_core.py masih versi lama. Ganti atk_core.py (dan app.py) di GitHub dengan versi terbaru, lalu muat ulang halaman.")
    st.stop()
HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.environ.get("ATK_SAMPLE", os.path.join(HERE, "data_atk_contoh.csv"))
BIRU, ORANYE = "#2a6fdb", "#e8743b"


def tabel(d, fmt=None, desimal=(), warna_status=False, **kw):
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
    f.update(fmt or {})
    sty = d.style.format(f, na_rep="")
    if warna_status and "Status" in d.columns:
        wr = {"Pesan sekarang": "#f8d7da", "Tipis": "#fff3cd", "Aman": "#d4edda", "Isi stok": "#e2e3e5", "Tidak ada kebutuhan": "#e2e3e5",
              "Naik": "#f8d7da", "Turun": "#d4edda", "Naik tajam": "#f8d7da", "Turun tajam": "#fff3cd", "Barang baru": "#d6e4f7",
              "Tidak diminta ≥ 3 bulan": "#fff3cd"}
        sty = sty.map(lambda v: f"background-color: {wr[v]}; color: #1a1a1a" if v in wr else "", subset=["Status"])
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
model_pick = st.sidebar.selectbox("Model untuk proyeksi", ["Ensemble", "auto", *[m for m in core.NAMA_MODEL if m != "Ensemble"]])
n_last = st.sidebar.number_input("Analisis: N bulan terakhir", 1, 12, 5)
semua = st.sidebar.checkbox("Porsi dihitung dari semua bulan", value=False)
n_porsi = None if semua else st.sidebar.number_input("Porsi per Nama Barang / Cabang dari N bulan terakhir", 1, 24, 5, disabled=semua)
cap_outlier = st.sidebar.checkbox("Potong bulan outlier sebelum dimodelkan", value=False)
drop_partial = st.sidebar.checkbox("Buang bulan terakhir (datanya belum penuh sebulan)", value=False)
st.sidebar.header("Pengadaan")
lead_hari = st.sidebar.number_input("Lead time bawaan (hari)", 0, 365, 7)
layanan = st.sidebar.selectbox("Tingkat layanan", core.TINGKAT_LAYANAN, index=2, format_func=lambda v: f"{v*100:g}%")
tinjau = st.sidebar.number_input("Periode tinjau (bulan)", 0.5, 6.0, 1.0, 0.5)
metode_j = st.sidebar.selectbox("Metode kebutuhan", ["auto", *core.METODE_JUMLAH])
naik_pct = st.sidebar.number_input("Harga dianggap naik / turun bila berubah ≥ (%)", 1, 100, 5)
stok_file = st.sidebar.file_uploader("Isian stok dan lead time (opsional)", type=["csv", "xlsx"])
with st.sidebar.expander("Penyamaan salah ketik"):
    manual_txt = st.text_area("Satu baris: tulisan di data => tulisan baku",
                              "\n".join(f"{a} => {b}" for a, b in core.PENYAMAAN_MANUAL.items()), height=200)

st.title("Dashboard Pengadaan ATK")

if up is None and not pakai_contoh:
    st.info("Unggah file di sidebar atau centang Pakai data contoh.")
    st.stop()


@st.cache_data(show_spinner="Menghitung...")
def hitung(isi, nama, sheet, horizon, model_pick, n_last, n_porsi, cap_outlier, drop_partial, tahun, manual_txt, versi=core.VERSION):
    src = io.BytesIO(isi) if isi is not None else SAMPLE
    raw = core.baca_file(src, nama or SAMPLE, sheet)
    return core.jalankan(raw, horizon, model_pick, n_last, n_porsi, cap_outlier, drop_partial, tahun, baca_manual(manual_txt))


try:
    arg = (horizon, model_pick, int(n_last), None if n_porsi is None else int(n_porsi), cap_outlier, drop_partial, int(tahun), manual_txt)
    R = hitung(up.getvalue(), up.name, sheet, *arg) if up is not None else hitung(None, None, 0, *arg)
except Exception as e:
    st.error(f"Gagal memproses data: {e}")
    st.stop()

for _c in R.get("catatan_tahun", []):
    st.warning(_c)

m, fc, lo, hi = R["monthly"], R["fc"], R["lo"], R["hi"]
tp, tpr, tcab, thrg, t9, tang, t2, t8 = st.tabs(["Daftar belanja", "Prioritas barang", "Kebutuhan per Cabang", "Harga dan pemakaian",
                                                  "Rekap per bulan", "Anggaran (Rp)", "Kualitas data", "Unduh Excel"])
with tang:
    t1, t4, t5, t6, t7, t3 = st.tabs(["Ringkasan", "Proyeksi dan backtest", "Per Nama Barang dan Cabang",
                                      "Tabel Cabang × Nama Barang", "Analisis penurunan", "Eksplorasi"])

# ------------------------------------------------------------------ Pengadaan
d_all = R["df"]
try:
    base = core.template_stok(d_all)
    if stok_file is not None:
        base = core.gabung_stok(base, core.baca_stok(stok_file, stok_file.name))
except Exception as e:
    st.error(f"Gagal membaca isian stok: {e}")
    st.stop()

with tp:
    with st.expander("Isi stok dan lead time", expanded=bool(base["Stok sekarang"].isna().all())):
        ed = st.data_editor(base, hide_index=True, width="stretch", num_rows="fixed", disabled=["Nama Barang", "Unit"],
                            key=f"ed_stok_{stok_file.name if stok_file else 'x'}_{len(base)}",
                            column_config={"Stok sekarang": st.column_config.NumberColumn(min_value=0),
                                           "Lead time (hari)": st.column_config.NumberColumn(min_value=0),
                                           "Kelipatan order": st.column_config.NumberColumn(min_value=1)})
        st.download_button("Unduh isian ini (CSV)", ed.to_csv(index=False).encode("utf-8"), file_name="isian_stok.csv", mime="text/csv")
    try:
        H = core.daftar_belanja(d_all, ed, metode_j, float(lead_hari), float(layanan), float(tinjau))
    except Exception as e:
        st.error(str(e)); st.stop()
    tb_ = H["tabel"]
    try:
        PJ = core.proyeksi_jumlah(R, metode_j)
    except Exception:
        PJ = None
    c = st.columns(4)
    c[0].metric("Pesan sekarang", int((tb_["Status"] == "Pesan sekarang").sum()))
    c[1].metric("Tipis", int((tb_["Status"] == "Tipis").sum()))
    c[2].metric("Belum diisi stoknya", int((tb_["Status"] == "Isi stok").sum()))
    c[3].metric("Perkiraan Rp pembelian", rp(tb_["Perkiraan Rp"].sum()))
    n_t, rp_t = core.teks_tanpa_angka(d_all)
    if n_t:
        st.caption(f"{n_t} baris dengan Total Price {rp(rp_t)} punya Jumlah Realisasi bukan angka: tidak masuk hitungan jumlah barang.")
    f1, f2 = st.columns(2)
    pil_status = f1.multiselect("Filter Status", core.URUT_STATUS)
    pil_kelas = f2.multiselect("Filter Kelas", ["A", "B", "C"])
    v = tb_
    if pil_status: v = v[v["Status"].isin(pil_status)]
    if pil_kelas: v = v[v["Kelas"].isin(pil_kelas)]
    tabel(v, warna_status=True, desimal=["Kebutuhan", "Stok", "cukup", "Titik", "Target"],
          fmt={"Perlu dibeli": "{:,.0f}", "Lead time (hari)": "{:,.0f}"}, height=min(38 * (len(v) + 1), 700))
    with st.expander(f"Metode kebutuhan: {H['metode']}"):
        tabel(H["bt"], fmt={"MAE": "{:,.2f}", "RMSE": "{:,.2f}"})

with tpr:
    PR = core.prioritas(d_all)
    pk = st.multiselect("Filter Kelas", ["A", "B", "C"], key="pr_kelas")
    vp = PR[PR["Kelas"].isin(pk)] if pk else PR
    tabel(vp, desimal=["Harga"], fmt={"Harga per Unit (rata-rata)": "{:,.0f}", "Jumlah Realisasi (angka)": "{:,.0f}"}, height=min(38 * (len(vp) + 1), 700))
    top = PR.head(20).copy(); top["Barang"] = top["Nama Barang"] + " (" + top["Unit"] + ")"
    urut_b = list(top["Barang"])
    bar = alt.Chart(top).mark_bar().encode(x=alt.X("Barang:N", sort=urut_b, title=None, axis=alt.Axis(labelAngle=-45, labelLimit=160, labelOverlap=False)),
                                           y=alt.Y("Total Price:Q", axis=alt.Axis(format="~s"), title="Total Price"),
                                           color=alt.Color("Kelas:N", scale=alt.Scale(domain=["A", "B", "C"], range=[BIRU, "#d4a017", "#9aa5b1"])),
                                           tooltip=["Barang", "Kelas", alt.Tooltip("Total Price:Q", format=",.0f"), alt.Tooltip("Kumulatif %:Q", format=".1f")])
    gar = alt.Chart(top).mark_line(point=True, color=ORANYE).encode(x=alt.X("Barang:N", sort=urut_b), y=alt.Y("Kumulatif %:Q", title="Kumulatif %", scale=alt.Scale(domain=[0, 100])))
    st.altair_chart(alt.layer(bar, gar).resolve_scale(y="independent").properties(height=340), width="stretch")

with tcab:
    KC = core.kebutuhan_cabang(d_all, H["D"], int(n_porsi) if n_porsi else None)
    cabs_ = [c_ for c_ in KC.columns if c_ not in ("Nama Barang", "Unit", "Total")]
    pc = st.multiselect("Filter Cabang", cabs_, key="kc_cab")
    pb = st.multiselect("Filter Nama Barang", sorted(set(KC["Nama Barang"]) - {"TOTAL"}), key="kc_brg")
    vk = KC[KC["Nama Barang"].isin(pb + ["TOTAL"])] if pb else KC
    if pc:
        vk = vk[["Nama Barang", "Unit", *pc]].copy()
        vk["Total"] = vk[pc].sum(axis=1)
        vk = pd.concat([vk[vk["Nama Barang"] != "TOTAL"].sort_values("Total", ascending=False), vk[vk["Nama Barang"] == "TOTAL"]])
        vk.loc[vk["Nama Barang"] == "TOTAL", pc + ["Total"]] = vk[vk["Nama Barang"] != "TOTAL"][pc + ["Total"]].sum().values
    tabel(vk, desimal=cabs_ + ["Total"], height=min(38 * (len(vk) + 1), 700))

with thrg:
    st.subheader("Harga per Unit")
    HG = core.harga_per_unit(d_all, int(n_last), float(naik_pct))
    ph = st.multiselect("Filter Status harga", ["Naik", "Turun", "Stabil", "Data belum cukup"], key="hg_st")
    vh = HG[HG["Status"].isin(ph)] if ph else HG
    tabel(vh, warna_status=True, fmt={c_: "{:,.0f}" for c_ in HG.columns if c_ not in ("Nama Barang", "Unit", "Status") and "%" not in c_}, height=min(38 * (len(vh) + 1), 600))
    st.subheader("Pemakaian (Jumlah Realisasi)")
    PM = core.pemakaian(d_all, int(n_last))
    pp = st.multiselect("Filter Status pemakaian", ["Naik tajam", "Turun tajam", "Barang baru", "Tidak diminta ≥ 3 bulan", "Stabil", "Data belum cukup"], key="pm_st")
    vm = PM[PM["Status"].isin(pp)] if pp else PM
    tabel(vm, warna_status=True, desimal=["Rata-rata"], fmt={"Bulan sejak terakhir diminta": "{:,.0f}"}, height=min(38 * (len(vm) + 1), 600))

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
    dom = list(R["peng_ekspedisi"].columns)
    skala = alt.Scale(domain=dom, range=[R["warna_ekspedisi"][c_] for c_ in dom])
    pe = R["peng_ekspedisi"].reset_index().astype({"Bulan": str}).melt("Bulan", var_name="Ekspedisi", value_name="Pengeluaran")
    a.altair_chart(alt.Chart(pe).mark_bar().encode(
        x=alt.X("Bulan:N", sort=None, title=None), y=alt.Y("Pengeluaran:Q", axis=alt.Axis(format="~s")),
        color=alt.Color("Ekspedisi:N", scale=skala), order=alt.Order("Ekspedisi:N"),
        tooltip=["Bulan", "Ekspedisi", alt.Tooltip("Pengeluaran:Q", format=",.0f")]).properties(
        title="Pengeluaran per bulan menurut Ekspedisi", height=280), width="stretch")
    cn = R["cnt_ekspedisi"].reset_index().astype({"Bulan": str}).melt("Bulan", var_name="Ekspedisi", value_name="Jumlah baris")
    b.altair_chart(alt.Chart(cn).mark_bar().encode(
        x=alt.X("Bulan:N", sort=None, title=None), y="Jumlah baris:Q",
        color=alt.Color("Ekspedisi:N", scale=skala), order=alt.Order("Ekspedisi:N"),
        tooltip=["Bulan", "Ekspedisi", "Jumlah baris"]).properties(title="Jumlah baris per bulan menurut Ekspedisi", height=280),
        width="stretch")
    a, b = st.columns(2)
    a.altair_chart(alt.Chart(R["top_barang"]).mark_bar(color=BIRU).encode(
        y=alt.Y("Nama Barang:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
        x=alt.X("Total:Q", axis=alt.Axis(format="~s")),
        tooltip=["Nama Barang", alt.Tooltip("Total:Q", format=",.0f")]).properties(title="Top 10 Nama Barang menurut Total Price", height=300),
        width="stretch")
    b.altair_chart(alt.Chart(R["total_cabang"]).mark_bar(color=BIRU).encode(
        y=alt.Y("Cabang:N", sort="-x", title=None), x=alt.X("Total:Q", axis=alt.Axis(format="~s")),
        tooltip=["Cabang", alt.Tooltip("Total:Q", format=",.0f")]).properties(title="Total Price per Cabang", height=300),
        width="stretch")
    rt = R["realisasi_tbl"].head(10)
    st.altair_chart(alt.Chart(rt).mark_bar(color=BIRU).encode(
        y=alt.Y("Jumlah Realisasi:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)),
        x=alt.X("Total Price (Rp):Q", axis=alt.Axis(format="~s")),
        tooltip=["Jumlah Realisasi", alt.Tooltip("Total Price (Rp):Q", format=",.0f"), "Jumlah baris"]).properties(
        title="Total Price menurut isi Jumlah Realisasi (10 terbesar)", height=300), width="stretch")
    st.subheader("Total per Ekspedisi")
    tabel(R["total_ekspedisi"])
    st.subheader("Total per bulan")
    tm = m[["Pengeluaran", "Jumlah_baris", "Outlier"]].copy(); tm.index = tm.index.astype(str)
    st.dataframe(tm.reset_index().style.format({"Pengeluaran": "{:,.0f}", "Jumlah_baris": "{:,.0f}"}), hide_index=True)

# ------------------------------------------------------------------ Proyeksi dan backtest
with t4:
    st.subheader("Hasil backtest")
    st.dataframe(R["bt"].style.format({"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "MAPE %": "{:.1f}"}), hide_index=True)
    st.write(R["catatan_bt"])
    st.subheader("Hasil proyeksi")
    tabel(R["forecast"])
    st.subheader("Jumlah seluruh bulan ke depan")
    tabel(R["tot_h"])
    st.subheader("Proyeksi semua model (pembanding)")
    tabel(R["compare"])

# ------------------------------------------------------------------ Per barang dan cabang
with t5:
    ukr5 = st.radio("Tampilkan", ["Pengeluaran (Rp)", "Jumlah Realisasi"], horizontal=True, key="ukr5")
    if ukr5 == "Pengeluaran (Rp)":
        st.subheader("Ringkasan Pengeluaran total bulanan")
        tabel(R["ringkas_total"].reset_index())
        st.subheader("Per Nama Barang")
        tabel(R["by_barang"].reset_index())
        st.subheader("Per Cabang")
        tabel(R["by_cabang"].reset_index())
    elif PJ is None:
        st.warning("Tidak ada Jumlah Realisasi berisi angka.")
    else:
        st.subheader("Ringkasan Jumlah Realisasi total bulanan")
        tabel(PJ["ringkas"].reset_index(), desimal=("",))
        st.subheader("Per Nama Barang")
        tabel(PJ["by_barang"], desimal=("",), height=min(38 * (len(PJ["by_barang"]) + 1), 700))
        st.subheader("Per Cabang")
        tabel(PJ["by_cabang"], desimal=("",))

# ------------------------------------------------------------------ Pivot
with t6:
    ukr6 = st.radio("Tampilkan", ["Pengeluaran (Rp)", "Jumlah Realisasi"], horizontal=True, key="ukr6")
    if ukr6 == "Jumlah Realisasi" and PJ is None:
        st.warning("Tidak ada Jumlah Realisasi berisi angka.")
    st.subheader("Ringkasan Pengeluaran total bulanan" if ukr6 == "Pengeluaran (Rp)" else "Ringkasan Jumlah Realisasi total bulanan")
    tabel(R["ringkas_total"].reset_index() if ukr6 == "Pengeluaran (Rp)" or PJ is None else PJ["ringkas"].reset_index(),
          desimal=() if ukr6 == "Pengeluaran (Rp)" else ("",))
    pt = R["pivot_tbl"] if ukr6 == "Pengeluaran (Rp)" or PJ is None else PJ["pivot"]
    cabs = list(dict.fromkeys(["(semua)"] + [c_ for c_ in pt["Cabang"] if not str(c_).startswith(("Subtotal ", "TOTAL"))]))
    pilih = st.selectbox("Filter Cabang", cabs)
    if pilih != "(semua)":
        pt = pt[pt["Cabang"].isin([pilih, f"Subtotal {pilih}"])]
    tabel(pt, desimal=() if ukr6 == "Pengeluaran (Rp)" or PJ is None else ("",), height=min(38 * (len(pt) + 1), 700))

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
        tabel(P["tabel"])
        st.subheader("Per Cabang")
        tabel(P["by_cab"].reset_index())
        st.subheader("Per Ekspedisi")
        tabel(P["by_ek"].reset_index())

# ------------------------------------------------------------------ Unduh
with t9:
    d_ = R["df"]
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
    kunci_x = (id(R), float(pd.util.hash_pandas_object(ed, index=True).sum()), metode_j, lead_hari, layanan, tinjau, naik_pct)
    if st.session_state.get("xlsx_key") != kunci_x:
        ekstra = core.susun_pengadaan_items(d_all, H, KC, PR, HG, PM, PJ)
        st.session_state["xlsx"] = core.build_excel(R, extra=ekstra); st.session_state["xlsx_key"] = kunci_x
    st.download_button("Unduh hasil_pengadaan_atk.xlsx", st.session_state["xlsx"], file_name="hasil_pengadaan_atk.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
