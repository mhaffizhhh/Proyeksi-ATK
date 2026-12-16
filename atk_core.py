"""Logika hitung proyeksi Pengeluaran ATK (sama dengan notebook proyeksi_pengeluaran_atk.ipynb).
Tidak bergantung pada streamlit."""
import io
import re
import numpy as np
import pandas as pd

STOK_RECYCLE = {"STOK", "RECYCLE"}
COL = {"Tanggal Pengajuan": "tgl", "Nama Barang": "barang", "Jumlah Pengajuan": "qty",
       "Unit": "unit", "Cabang": "cabang", "E-commerce": "ecom", "Total": "total"}
BLN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
NAMA_MODEL = ["Naive", "Rata-rata", "MA-3", "Tren linear", "SES", "Ensemble"]


def rp(v):
    return "Rp " + f"{int(round(v)):,}".replace(",", ".")


def lbl(ms):
    """Label rentang bulan, mis. 'Jul–Agu 2026'."""
    a, z = ms[0], ms[-1]
    if a == z:
        return f"{BLN[a.month-1]} {a.year}"
    if a.year == z.year:
        return f"{BLN[a.month-1]}–{BLN[z.month-1]} {z.year}"
    return f"{BLN[a.month-1]} {a.year}–{BLN[z.month-1]} {z.year}"


# ------------------------------------------------------------------ baca & bersihkan
def baca_file(file, nama=None, sheet=0):
    """file: path atau file-like. nama: nama file (untuk deteksi csv/xlsx)."""
    nama = (nama or str(file)).lower()
    if nama.endswith((".xlsx", ".xlsm", ".xls")):
        raw = pd.read_excel(file, sheet_name=sheet)
    else:
        raw = pd.read_csv(file)
    raw.columns = raw.columns.astype(str).str.strip()
    raw = raw.rename(columns={"Cabang Gudang": "Cabang"})
    hilang = [c for c in COL if c not in raw.columns]
    if hilang:
        raise ValueError(f"Kolom tidak ditemukan: {hilang}. Kolom yang ada: {list(raw.columns)}")
    return raw


def samakan(s, nama_kolom):
    """Samakan penulisan teks: spasi ganda / spasi tak terlihat dirapikan, huruf besar-kecil disamakan
    ke penulisan yang paling sering muncul. Mengembalikan (teks bersih, tabel varian yang disamakan)."""
    asli = s.astype("string")
    rapi = asli.str.replace("[\\s\u00a0\u200b]+", " ", regex=True).str.strip()
    kunci = rapi.str.casefold()
    kanon = rapi.groupby(kunci).agg(lambda x: x.value_counts().idxmax())
    bersih = kunci.map(kanon).astype("string")
    beda = asli.notna() & (asli != bersih)
    tb = (pd.DataFrame({"Kolom": nama_kolom, "Ditulis di data": asli[beda].map(repr), "Disamakan menjadi": bersih[beda]})
            .groupby(["Kolom", "Ditulis di data", "Disamakan menjadi"]).size().rename("Jumlah baris").reset_index())
    return bersih, tb


def agregat_ecom(df, monthly):
    """Jumlah baris dan Pengeluaran per bulan menurut isi kolom E-commerce (mis. Shopee, ATK Murah, RECYCLE, STOK).
    Mengembalikan (jumlah baris, Pengeluaran, warna per E-commerce)."""
    d = df.copy()
    d["ec"] = d["ecom"].fillna("").astype(str).str.strip().replace("", "(kosong)")
    cnt = (d.pivot_table(index="bulan", columns="ec", values="barang", aggfunc="count", fill_value=0)
             .reindex(monthly.index, fill_value=0))
    peng = (d[d["sumber"] == "BELI"].pivot_table(index="bulan", columns="ec", values="total_num", aggfunc="sum", fill_value=0)
              .reindex(monthly.index, fill_value=0))
    urut = list(peng.sum().sort_values(ascending=False).index) + [c for c in cnt.columns if c not in peng.columns]
    cnt = cnt[urut]
    peng = peng[[c for c in urut if c in peng.columns]]
    palet = ["#2a6fdb", "#e8743b", "#8e6bd8", "#d4a017", "#2aa6a6", "#c2548a"]
    warna, k = {}, 0
    for c in urut:
        if str(c).upper() == "STOK": warna[c] = "#9aa5b1"
        elif str(c).upper() == "RECYCLE": warna[c] = "#4caf7d"
        else: warna[c] = palet[k % len(palet)]; k += 1
    cnt.columns.name = None; peng.columns.name = None
    cnt.index.name = peng.index.name = "Bulan"
    return cnt, peng, warna


def parse_total(x):
    if pd.isna(x):
        return np.nan, None
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x), None
    s = str(x).strip()
    if s.upper() in STOK_RECYCLE:
        return np.nan, s.upper()
    s = re.sub(r"(?i)rp\.?|\s", "", s)
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    try:
        return float(s), None
    except ValueError:
        return np.nan, None


def bersihkan(raw):
    df = raw[list(COL)].rename(columns=COL).copy()
    if not pd.api.types.is_datetime64_any_dtype(df["tgl"]):
        s_tgl = df["tgl"].astype("string").str.strip()
        is_iso = s_tgl.str.match(r"^\d{4}-\d{2}-\d{2}").fillna(False).astype(bool)
        tgl = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        tgl[is_iso] = pd.to_datetime(s_tgl[is_iso], errors="coerce")
        tgl[~is_iso] = pd.to_datetime(s_tgl[~is_iso], errors="coerce", dayfirst=True)
        df["tgl"] = tgl
    peny = []
    for c, nm in [("barang", "Nama Barang"), ("unit", "Unit"), ("cabang", "Cabang"), ("ecom", "E-commerce")]:
        df[c], pm = samakan(df[c], nm); peny.append(pm)
    penyamaan = pd.concat(peny, ignore_index=True)
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce")
    parsed = df["total"].apply(parse_total)
    df["total_num"] = parsed.str[0]
    df["tag_total"] = parsed.str[1]
    ec_up = df["ecom"].fillna("").str.upper()
    df["sumber"] = "BELI"
    m_tag = df["tag_total"].notna()
    df.loc[m_tag, "sumber"] = df.loc[m_tag, "tag_total"]
    m_ec = ec_up.isin(STOK_RECYCLE)
    df.loc[m_ec, "sumber"] = ec_up[m_ec]
    df["pengeluaran"] = np.where(df["sumber"] == "BELI", df["total_num"], 0.0)
    df["bulan"] = df["tgl"].dt.to_period("M")
    if df["tgl"].notna().sum() == 0:
        raise ValueError("Tanggal Pengajuan tidak ada yang terbaca.")
    return df, penyamaan


# ------------------------------------------------------------------ model
def f_naive(y, h):  return np.repeat(y[-1], h)
def f_mean(y, h):   return np.repeat(y.mean(), h)
def f_ma3(y, h):    return np.repeat(y[-3:].mean(), h)


def f_linear(y, h):
    t = np.arange(len(y)); b, a = np.polyfit(t, y, 1)
    return np.maximum(a + b * np.arange(len(y), len(y) + h), 0)


def f_ses(y, h):
    best = None
    for al in np.linspace(0.1, 0.9, 17):
        lvl, sse = y[0], 0.0
        for v in y[1:]:
            sse += (v - lvl) ** 2; lvl = al * v + (1 - al) * lvl
        if best is None or sse < best[0]:
            best = (sse, lvl)
    return np.repeat(best[1], h)


def f_ens(y, h):
    return np.mean([f_ma3(y, h), f_linear(y, h), f_ses(y, h), f_mean(y, h)], axis=0)


MODELS = {"Naive": f_naive, "Rata-rata": f_mean, "MA-3": f_ma3,
          "Tren linear": f_linear, "SES": f_ses, "Ensemble": f_ens}


def backtest(fn, y, min_train):
    act, pred = [], []
    for i in range(min_train, len(y)):
        pred.append(fn(y[:i], 1)[0]); act.append(y[i])
    return np.array(act), np.array(pred)


# ------------------------------------------------------------------ pipeline utama
def jalankan(raw, horizon=3, model_pick="Ensemble", n_last=3, n_porsi=3,
             cap_outlier=False, drop_partial_last_month=False):
    R = {"pengaturan": dict(horizon=horizon, model_pick=model_pick, n_last=n_last, n_porsi=n_porsi,
                            cap_outlier=cap_outlier, drop_partial_last_month=drop_partial_last_month)}
    df, penyamaan = bersihkan(raw)
    R["df"] = df
    R["penyamaan"] = penyamaan
    R["raw"] = raw

    # --- kualitas data
    beli_kosong = (df["sumber"] == "BELI") & df["total_num"].isna()
    R["kualitas"] = pd.DataFrame({
        "Keterangan": ["Jumlah baris", "Tanggal Pengajuan tidak terbaca", "Jumlah Pengajuan kosong", "Baris kembar persis",
                       "Baris BELI dengan Total kosong", "Tanggal Pengajuan paling awal", "Tanggal Pengajuan paling akhir"],
        "Nilai": [len(df), int(df["tgl"].isna().sum()), int(df["qty"].isna().sum()),
                  int(df.duplicated(subset=["tgl", "barang", "qty", "unit", "cabang", "ecom", "total"]).sum()),
                  int(beli_kosong.sum()), str(df["tgl"].min().date()), str(df["tgl"].max().date())]})
    R["sumber_cnt"] = df["sumber"].value_counts().rename("Jumlah baris").rename_axis("sumber").reset_index()
    R["kosong_tbl"] = (df.loc[beli_kosong, ["tgl", "barang", "qty", "unit", "cabang", "ecom", "total"]]
                         .rename(columns={v: k for k, v in COL.items()}))

    # --- total per bulan
    idx = pd.period_range(df["bulan"].min(), df["bulan"].max(), freq="M")
    monthly = (df.groupby("bulan").agg(Pengeluaran=("pengeluaran", "sum"), Jumlah_baris=("barang", "size"))
                 .reindex(idx, fill_value=0))
    monthly.index.name = "Bulan"
    if drop_partial_last_month:
        monthly = monthly.iloc[:-1]
    y = monthly["Pengeluaran"]
    med = y.median(); mad = (y - med).abs().median()
    monthly["z_robust"] = 0.6745 * (y - med) / mad if mad > 0 else 0.0
    monthly["Outlier"] = monthly["z_robust"].abs() > 3.5
    R["monthly"] = monthly
    R["catatan_bulan"] = (f"Tanggal Pengajuan terakhir di data: {df['tgl'].max().date()}. "
                          f"Pastikan bulan {monthly.index[-1]} sudah lengkap; kalau belum, aktifkan 'Buang bulan terakhir'.")
    if len(monthly) < 3:
        raise ValueError("Data kurang dari 3 bulan, belum bisa diproyeksikan.")

    # --- eksplorasi
    cnt, peng_ec, warna_ec = agregat_ecom(df, monthly)
    R["cnt_ecom"], R["peng_ecom"], R["warna_ecom"] = cnt, peng_ec, warna_ec
    R["top_barang"] = df.groupby("barang")["pengeluaran"].sum().sort_values(ascending=False).head(10) \
                        .rename("Total").rename_axis("Nama Barang").reset_index()
    R["total_cabang"] = df.groupby("cabang")["pengeluaran"].sum().sort_values(ascending=False) \
                          .rename("Total").rename_axis("Cabang").reset_index()
    R["total_ecom"] = (df.assign(ec=df["ecom"].fillna("").astype(str).str.strip().replace("", "(kosong)"))
                         .groupby("ec").agg(Total=("pengeluaran", "sum"), Jumlah_baris=("barang", "size"))
                         .rename(columns={"Jumlah_baris": "Jumlah baris"})
                         .sort_values(["Total", "Jumlah baris"], ascending=False).rename_axis("E-commerce").reset_index())

    # --- backtest + proyeksi
    y_raw = monthly["Pengeluaran"].astype(float).values
    y_model = y_raw.copy()
    cap = None
    if cap_outlier and mad > 0:
        cap = med + 3.5 * mad / 0.6745
        y_model = np.minimum(y_model, cap)
    R["cap"] = cap
    min_train = 3 if len(y_model) >= 6 else 2
    if len(y_model) <= min_train:
        raise ValueError("Data terlalu pendek untuk backtest.")
    R["min_train"] = min_train
    rows = []
    for name, fn in MODELS.items():
        a, p = backtest(fn, y_model, min_train)
        e = a - p
        rows.append({"Model": name, "MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
                     "MAPE %": np.mean(np.abs(e) / np.where(a == 0, np.nan, a)) * 100})
    bt = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    auto_best = bt.loc[0, "Model"]
    best_name = auto_best if model_pick == "auto" else model_pick
    R["bt"], R["auto_best"], R["best_name"] = bt, auto_best, best_name
    R["catatan_bt"] = (f"Titik uji backtest: {len(y_model) - min_train} bulan (train minimal {min_train} bulan) | "
                       f"terbaik menurut MAE: {auto_best} | dipakai: {best_name}")

    fc = MODELS[best_name](y_model, horizon)
    rmse = bt.loc[bt["Model"] == best_name, "RMSE"].iloc[0]
    steps = np.arange(1, horizon + 1)
    lo = np.maximum(fc - 1.28 * rmse * np.sqrt(steps), 0)
    hi = fc + 1.28 * rmse * np.sqrt(steps)
    future_idx = pd.period_range(monthly.index[-1] + 1, periods=horizon, freq="M")
    bulan_depan = [str(p) for p in future_idx]
    R.update(y_raw=y_raw, y_model=y_model, fc=fc, lo=lo, hi=hi, future_idx=future_idx, bulan_depan=bulan_depan)
    R["forecast"] = pd.DataFrame({"Bulan": bulan_depan, "Model": best_name, "Proyeksi": np.round(fc),
                                  "Batas bawah (80%)": np.round(lo), "Batas atas (80%)": np.round(hi)})
    compare = pd.DataFrame({n: np.round(f(y_model, horizon)) for n, f in MODELS.items()})
    compare.insert(0, "Bulan", bulan_depan)
    R["compare"] = compare
    R["tot_h"] = pd.DataFrame({"Keterangan": [f"Total {horizon} bulan ({bulan_depan[0]} s/d {bulan_depan[-1]})"],
                               "Batas bawah (80%)": [lo.sum()], "Proyeksi": [fc.sum()], "Batas atas (80%)": [hi.sum()]})
    R["catatan_fc"] = [f"Model dipakai: {best_name} (terbaik menurut backtest: {auto_best})",
                       "Batas bawah / batas atas: perkiraan kasar, kira-kira 80% peluang angka sebenarnya ada di antara keduanya "
                       "(dihitung dari RMSE backtest, yang hanya berdasar sedikit bulan)."]

    # --- per Nama Barang dan per Cabang
    n_recent = len(monthly) if n_porsi is None else min(n_porsi, len(monthly))
    R["n_recent"] = n_recent
    R["porsi_label"] = f"Porsi % ({lbl(list(monthly.index[-n_recent:]))})"
    R["ringkas_total"] = _ringkas_total(R)
    R["by_barang"] = _project_by(df, monthly, "barang", "Nama Barang", R)
    R["by_cabang"] = _project_by(df, monthly, "cabang", "Cabang", R)

    _pivot(R)
    _penurunan(R)
    R["penjelasan"] = penjelasan(R)
    return R


def _project_by(df, monthly, dim, nama, R, top=10):
    bd = list(monthly.index[-R["n_recent"]:])
    recent = df.loc[df["bulan"].isin(bd), [dim, "bulan", "pengeluaran"]].copy()
    recent[dim] = recent[dim].fillna("").astype(str).str.strip().replace("", "(kosong)")
    akt = (recent.pivot_table(index=dim, columns="bulan", values="pengeluaran", aggfunc="sum", fill_value=0)
                 .reindex(columns=bd, fill_value=0))
    kol_a = [lbl([p]) for p in bd]
    akt.columns = kol_a
    tot_dasar = akt.sum(axis=1)
    share = tot_dasar / tot_dasar.sum()
    kol_p = [f"{lbl([p])} (proyeksi)" for p in R["future_idx"]]
    kol_tot = f"Total proyeksi ({lbl(list(R['future_idx']))})"
    kol_dasar = f"Total {lbl(bd)}"
    out = akt.copy()
    out[kol_dasar] = tot_dasar
    out[R["porsi_label"]] = share * 100
    for k, v in zip(kol_p, R["fc"]):
        out[k] = share * v
    out[kol_tot] = out[kol_p].sum(axis=1)
    out = out.sort_values(kol_tot, ascending=False)
    total = out.sum()
    if len(out) > top:
        sisa = out.iloc[top:]
        out = pd.concat([out.head(top), pd.DataFrame([sisa.sum()], index=[f"Lainnya ({len(sisa)} {nama})"])])
    out = pd.concat([out, pd.DataFrame([total], index=["TOTAL"])])
    out.index.name = nama
    R["kol_dasar"] = kol_dasar
    return out


def _ringkas_total(R):
    """Tabel ringkasan Pengeluaran total (semua Cabang dan Nama Barang): aktual tiap bulan, total bulan dasar porsi, proyeksi."""
    m, fc = R["monthly"], R["fc"]
    bd = list(m.index[-R["n_recent"]:])
    d = {lbl([p]): [m.loc[p, "Pengeluaran"]] for p in m.index}
    d[f"Total {lbl(bd)} (penyebut porsi)"] = [m.loc[bd, "Pengeluaran"].sum()]
    for p, v in zip(R["future_idx"], fc):
        d[f"{lbl([p])} (proyeksi)"] = [v]
    d[f"Total proyeksi ({lbl(list(R['future_idx']))})"] = [float(np.sum(fc))]
    out = pd.DataFrame(d, index=["Pengeluaran total (semua Cabang dan Nama Barang)"])
    out.index.name = "Keterangan"
    return out


def _pivot(R):
    df, monthly, fc = R["df"], R["monthly"], R["fc"]
    pv = df[(df["sumber"] == "BELI") & df["total_num"].notna()].copy()
    for c in ["cabang", "barang"]:
        pv[c] = pv[c].fillna("").astype(str).str.strip().replace("", "(kosong)")
    aktual = (pv.pivot_table(index=["cabang", "barang"], columns="bulan", values="total_num", aggfunc="sum", fill_value=0)
                .reindex(columns=list(monthly.index), fill_value=0))
    kol_hist = [lbl([p]) for p in aktual.columns]
    aktual.columns = kol_hist
    bulan_dasar = list(monthly.index[-R["n_recent"]:])
    dasar = pv[pv["bulan"].isin(bulan_dasar)].groupby(["cabang", "barang"])["total_num"].sum()
    porsi_pv = (dasar / dasar.sum()) if dasar.sum() else dasar * 0
    porsi_pv = porsi_pv.reindex(aktual.index, fill_value=0)
    kol_proy = [f"{lbl([p])} (proyeksi)" for p in R["future_idx"]]
    proy = pd.DataFrame({k: porsi_pv * v for k, v in zip(kol_proy, fc)})
    lbl_aktual = f"Total aktual ({lbl(list(monthly.index))})"
    lbl_proy = f"Total proyeksi ({lbl(list(R['future_idx']))})"
    lbl_dasar = f"Total {lbl(bulan_dasar)}"
    lbl_porsi = f"Porsi % ({lbl(bulan_dasar)})"
    full = aktual.copy()
    full[lbl_aktual] = aktual.sum(axis=1)
    full[lbl_dasar] = aktual[[lbl([p]) for p in bulan_dasar]].sum(axis=1)
    full[lbl_porsi] = porsi_pv * 100
    for k in kol_proy:
        full[k] = proy[k]
    full[lbl_proy] = proy.sum(axis=1)
    urut_cab = full.groupby(level=0)[lbl_aktual].sum().sort_values(ascending=False).index
    baris = []
    for cab in urut_cab:
        sub = full.loc[cab].sort_values(lbl_aktual, ascending=False)
        for brg, r in sub.iterrows():
            baris.append([cab, brg, *r.values])
        baris.append([f"Subtotal {cab}", "", *sub.sum().values])
    baris.append(["TOTAL", "", *full.sum().values])
    R["pivot_tbl"] = pd.DataFrame(baris, columns=["Cabang", "Nama Barang", *full.columns])
    R["pv_kol_hist"], R["pv_kol_proy"] = kol_hist, kol_proy
    R["pv_lbl_dasar"], R["pv_lbl_porsi"] = lbl_dasar, lbl_porsi
    R["pv_lbl_aktual"], R["pv_lbl_proy"] = lbl_aktual, lbl_proy
    sel_aktual = np.abs(aktual.sum().values - monthly["Pengeluaran"].values).max()
    sel_proy = abs(proy.sum().sum() - fc.sum())
    n0 = int((porsi_pv == 0).sum())
    R["pv_cek"] = [
        f"{len(aktual)} pasangan Cabang–Nama Barang. Berproyeksi 0 (tidak ada Total di {lbl(bulan_dasar)}): {n0}",
        "Cek total aktual per bulan vs Pengeluaran per bulan: " + ("cocok" if sel_aktual < 1 else f"TIDAK cocok, selisih terbesar {rp(sel_aktual)}"),
        "Cek total proyeksi vs proyeksi model: " + ("cocok" if sel_proy < 1 else f"TIDAK cocok, selisih {rp(sel_proy)}"),
    ]
    R["catatan_pv"] = [
        "Isi sel = jumlah kolom Total (Rp) baris BELI. Baris STOK/RECYCLE tidak punya nominal sehingga tidak muncul; Total kosong dilewati seperti SUM di Excel.",
        f"Kolom (proyeksi) = total proyeksi bulan itu (model: {R['best_name']}) × porsi pasangan Cabang–Nama Barang dalam Total {lbl(bulan_dasar)}. Ini pembagian proporsional, bukan model terpisah per pasangan.",
        f"Pasangan Cabang–Nama Barang yang tidak punya Total di {lbl(bulan_dasar)} berproyeksi 0 walau pernah muncul di bulan lain (jumlahnya: {n0} dari {len(aktual)} pasangan).",
        "Cabang atau Nama Barang yang kosong di data diberi label (kosong) supaya total tabel cocok dengan Pengeluaran per bulan.",
    ]


def _penurunan(R):
    df, monthly = R["df"], R["monthly"]
    n_last = R["pengaturan"]["n_last"]
    months = list(monthly.index)
    last_m, base_m = months[-n_last:], months[:-n_last]
    if len(base_m) < 1:
        R["penurunan"] = None
        return
    nl, nb0 = len(last_m), len(base_m)
    A, Z = lbl(base_m), lbl(last_m)
    beli = df[df["sumber"] == "BELI"]
    kelompok = [f"Kelompok AWAL  = bulan {A} ({nb0} bulan)", f"Kelompok AKHIR = bulan {Z} ({nl} bulan)"]

    ringkas = pd.DataFrame({
        "Pengeluaran": beli.groupby("bulan")["total_num"].sum(),
        "Baris BELI": beli.groupby("bulan").size(),
        "Baris BELI dengan Total kosong": beli[beli["total_num"].isna()].groupby("bulan").size(),
        "Baris STOK": df[df["sumber"] == "STOK"].groupby("bulan").size(),
        "Baris RECYCLE": df[df["sumber"] == "RECYCLE"].groupby("bulan").size(),
    }).reindex(months).fillna(0)
    terisi = (ringkas["Baris BELI"] - ringkas["Baris BELI dengan Total kosong"]).replace(0, np.nan)
    ringkas["Rata-rata Total per baris BELI"] = ringkas["Pengeluaran"] / terisi
    ringkas["% baris STOK+RECYCLE"] = (ringkas["Baris STOK"] + ringkas["Baris RECYCLE"]) / \
        ringkas[["Baris BELI", "Baris STOK", "Baris RECYCLE"]].sum(axis=1) * 100
    ringkas.index = ringkas.index.astype(str); ringkas.index.name = "Bulan"

    avg_base = ringkas.loc[[str(p) for p in base_m], "Pengeluaran"].mean()
    avg_last = ringkas.loc[[str(p) for p in last_m], "Pengeluaran"].mean()
    delta = avg_last - avg_base

    b = beli[beli["total_num"].notna() & (beli["qty"] > 0)]

    def rata2(ms):
        st = b[b["bulan"].isin(ms)].groupby(["barang", "unit"]).agg(qty=("qty", "sum"), total=("total_num", "sum"))
        return st / len(ms)

    s0, s1 = rata2(base_m), rata2(last_m)
    t = s0.join(s1, how="outer", lsuffix="_0", rsuffix="_1").fillna(0)
    t["P0"] = t["total_0"] / t["qty_0"].replace(0, np.nan)
    t["P1"] = t["total_1"] / t["qty_1"].replace(0, np.nan)
    ada_dua = (t["qty_0"] > 0) & (t["qty_1"] > 0)
    t["sebab_jumlah"] = 0.0; t["sebab_harga"] = 0.0; t["sebab_baru_hilang"] = 0.0
    t.loc[ada_dua, "sebab_jumlah"] = (t["qty_1"] - t["qty_0"]) * t["P0"]
    t.loc[ada_dua, "sebab_harga"] = (t["P1"] - t["P0"]) * t["qty_1"]
    t.loc[~ada_dua, "sebab_baru_hilang"] = t["total_1"] - t["total_0"]
    t["selisih"] = t["total_1"] - t["total_0"]
    ef = t[["sebab_jumlah", "sebab_harga", "sebab_baru_hilang"]].sum()

    def selisih_by(dim, nama):
        x0 = beli[beli["bulan"].isin(base_m)].groupby(dim)["total_num"].sum() / nb0
        x1 = beli[beli["bulan"].isin(last_m)].groupby(dim)["total_num"].sum() / nl
        o = pd.concat([x0.rename(f"Rata-rata Total per bulan ({A})"), x1.rename(f"Rata-rata Total per bulan ({Z})")], axis=1).fillna(0)
        o["Selisih Total (AKHIR − AWAL)"] = o.iloc[:, 1] - o.iloc[:, 0]
        o["% dari seluruh selisih"] = o["Selisih Total (AKHIR − AWAL)"] / delta * 100 if delta else np.nan
        o.index.name = nama
        return o.sort_values("Selisih Total (AKHIR − AWAL)")

    by_cab, by_plat = selisih_by("cabang", "Cabang"), selisih_by("ecom", "E-commerce")
    arah = "turun" if delta < 0 else "naik"
    nm = lambda ix: f"{ix[0]} ({ix[1]})"
    urut = t.sort_values("selisih")
    kalimat = [
        f"Rata-rata Pengeluaran sebulan {arah} {abs(delta)/avg_base*100:.0f}%: dari {rp(avg_base)} (rata-rata sebulan kelompok AWAL, {A}) menjadi {rp(avg_last)} (rata-rata sebulan kelompok AKHIR, {Z}). Selisih kelompok AKHIR − AWAL: {rp(delta)}.",
        f"Penyebab selisih (AKHIR − AWAL): Jumlah Pengajuan berubah {rp(ef['sebab_jumlah'])} | Harga per Unit berubah {rp(ef['sebab_harga'])} | barang baru / tidak diajukan lagi {rp(ef['sebab_baru_hilang'])}",
        "Nama Barang yang paling menurunkan Total : " + "; ".join(f"{nm(i)} {rp(r.selisih)}" for i, r in urut.head(3).iterrows()),
        "Nama Barang yang paling menaikkan Total  : " + "; ".join(f"{nm(i)} {rp(r.selisih)}" for i, r in urut.tail(3)[::-1].iterrows()),
        f"Cabang dengan selisih terbesar: {by_cab.index[0]} ({rp(by_cab.iloc[0, 2])}); "
        f"E-commerce: {by_plat.index[0]} ({rp(by_plat.iloc[0, 2])})",
    ]
    tabel = t.sort_values("selisih").reset_index().rename(columns={
        "barang": "Nama Barang", "unit": "Unit",
        "qty_0": f"Rata-rata Jumlah Pengajuan per bulan ({A})", "qty_1": f"Rata-rata Jumlah Pengajuan per bulan ({Z})",
        "P0": f"Harga per Unit ({A})", "P1": f"Harga per Unit ({Z})",
        "total_0": f"Rata-rata Total per bulan ({A})", "total_1": f"Rata-rata Total per bulan ({Z})",
        "selisih": "Selisih Total (AKHIR − AWAL)",
        "sebab_jumlah": "Karena Jumlah Pengajuan berubah",
        "sebab_harga": "Karena Harga per Unit berubah",
        "sebab_baru_hilang": "Karena barang baru / tidak diajukan lagi"})
    penyebab = pd.DataFrame({
        "Penyebab": ["Selisih seluruhnya", "Karena Jumlah Pengajuan berubah", "Karena Harga per Unit berubah", "Karena barang baru / tidak diajukan lagi"],
        "Rp (AKHIR − AWAL)": [delta, ef["sebab_jumlah"], ef["sebab_harga"], ef["sebab_baru_hilang"]]})
    R["penurunan"] = dict(A=A, Z=Z, kelompok=kelompok, ringkas=ringkas, kalimat=kalimat, tabel=tabel, penyebab=penyebab,
                          by_cab=by_cab, by_plat=by_plat, delta=delta, avg_base=avg_base, avg_last=avg_last,
                          cek=abs(ef.sum() - t["selisih"].sum()) < 1)


def penjelasan(R):
    """Penjelasan asal angka: alur, asal proyeksi total, penelusuran satu angka, arti kolom. Mengembalikan dict."""
    df, m, fc = R["df"], R["monthly"], R["fc"]
    n = R["n_recent"]
    bd = list(m.index[-n:]); LB = lbl(bd)
    fut = list(R["future_idx"]); LF = lbl(fut)
    best = R["best_name"]
    N = len(df) + 2                      # baris terakhir sheet "Data bersih" di Excel (judul baris 1, header baris 2)
    rng = lambda c: f"'Data bersih'!${c}$3:${c}${N}"

    def sumifs(cab=None, brg=None, a=None, z=None):
        z1 = z + 1
        s = f'=SUMIFS({rng("I")},{rng("H")},"BELI"'
        if cab: s += f',{rng("E")},"{cab}"'
        if brg: s += f',{rng("B")},"{brg}"'
        s += f',{rng("A")},">="&DATE({a.year},{a.month},1),{rng("A")},"<"&DATE({z1.year},{z1.month},1))'
        return s

    # ---------- 1. alur dari data mentah sampai angka proyeksi
    alur = pd.DataFrame([
        ("1", "Baca data", "Tiap baris file = satu pengajuan. Kolom yang dipakai: Tanggal Pengajuan, Nama Barang, Jumlah Pengajuan, Unit, Cabang, E-commerce, Total."),
        ("2", "Total dijadikan angka", "Kolom Total dibaca sebagai angka (tulisan seperti Rp 1.250.000 ikut dikonversi). Di Excel hasil ekspor, ini kolom 'Total (angka)' di sheet 'Data bersih'."),
        ("3", "BELI / STOK / RECYCLE", "Baris yang kolom E-commerce atau Total-nya berisi STOK atau RECYCLE diberi sumber STOK atau RECYCLE. Baris lainnya = BELI. Di Excel: kolom 'sumber'."),
        ("4", "Pengeluaran per baris", "Baris BELI: nilai kolom Total. Baris STOK dan RECYCLE: 0. Baris BELI yang Total-nya kosong dilewati, seperti SUM di Excel (tidak diisi tebakan)."),
        ("5", "Pengeluaran per bulan", f"Semua Pengeluaran dalam satu bulan dijumlahkan. Contoh {lbl([m.index[0]])} = {rp(m['Pengeluaran'].iloc[0])}. Hasilnya tabel 'Total per bulan'. Rumus Excel yang sama ada di bawah tabel ini."),
        ("6", "Proyeksi total per bulan", f"Dari Pengeluaran per bulan ({lbl(list(m.index))}), model {best} menghitung total {LF}. Rinciannya ada di tabel 'Asal proyeksi total' di bawah."),
        ("7", "Porsi", f"Porsi sebuah baris (Cabang, Nama Barang, atau pasangan keduanya) = Total baris itu di {LB} ÷ Total seluruh Pengeluaran di {LB}."),
        ("8", "Proyeksi per baris", "Proyeksi baris itu untuk satu bulan = proyeksi total bulan itu (langkah 6) × porsinya (langkah 7). Jumlah semua baris selalu sama dengan proyeksi total."),
    ], columns=["Langkah", "Apa yang dilakukan", "Penjelasan"])

    # ---------- 2. asal proyeksi total
    h = len(fut)
    komp = {"MA-3": f_ma3(R["y_model"], h), "Tren linear": f_linear(R["y_model"], h),
            "SES": f_ses(R["y_model"], h), "Rata-rata": f_mean(R["y_model"], h)}
    asal = pd.DataFrame({"Bulan": [lbl([p]) for p in fut], **{k: np.round(v) for k, v in komp.items()}})
    asal["Rata-rata keempatnya (= Ensemble)"] = np.round(np.mean(list(komp.values()), axis=0))
    asal[f"Proyeksi total yang dipakai (model {best})"] = np.round(fc)
    catatan_asal = ("Ensemble = rata-rata MA-3, Tren linear, SES, dan Rata-rata. " if best == "Ensemble" else
                    f"Model yang dipakai adalah {best}; kolom lain hanya pembanding. ") + \
                   f"MA-3 = rata-rata 3 bulan terakhir ({lbl(list(m.index[-3:]))}); Rata-rata = rata-rata semua bulan ({lbl(list(m.index))}); " \
                   "Tren linear = garis lurus terhadap waktu; SES = rata-rata dengan bobot lebih besar ke bulan terbaru."

    # ---------- 3. penelusuran satu angka
    pv = df[(df["sumber"] == "BELI") & df["total_num"].notna()].copy()
    for c in ["cabang", "barang"]:
        pv[c] = pv[c].fillna("").astype(str).str.strip().replace("", "(kosong)")
    tot_bulan = m["Pengeluaran"]
    kol_p = [f"{lbl([p])} (proyeksi)" for p in fut]

    def trace(judul, mask, nilai_tabel, porsi_tabel, cab=None, brg=None):
        sub = pv[mask(pv)]
        per = sub.groupby("bulan")["total_num"].sum().reindex(bd, fill_value=0)
        a, b = per.sum(), tot_bulan.loc[bd].sum()
        if b == 0:
            return None
        porsi = a / b
        r = []
        for p in bd:
            r.append((f"Total {judul}, {lbl([p])}", rp(per[p]), "jumlah kolom Total baris BELI untuk baris ini di bulan itu"))
        r.append((f"A = jumlah Total {judul}, {LB}", rp(a), "penjumlahan baris di atas"))
        for p in bd:
            r.append((f"Total seluruh Pengeluaran, {lbl([p])}", rp(tot_bulan[p]), "angka di tabel 'Total per bulan'"))
        r.append((f"B = jumlah Total seluruh Pengeluaran, {LB}", rp(b), "penjumlahan baris di atas"))
        r.append(("Porsi = A ÷ B", f"{porsi*100:.2f}%", f"{rp(a)} ÷ {rp(b)}" + ("" if porsi_tabel is None else f". Di tabel tampil {porsi_tabel*100:.1f}% (dibulatkan satu desimal)")))
        for i, p in enumerate(fut):
            hasil = fc[i] * porsi
            r.append((f"Proyeksi total {lbl([p])} (model {best})", rp(fc[i]), "dari tabel 'Asal proyeksi total'"))
            cocok = "cocok dengan tabel" if abs(hasil - nilai_tabel[i]) < 1 else f"TIDAK cocok, tabel: {rp(nilai_tabel[i])}"
            r.append((f"Proyeksi {judul}, {lbl([p])}", rp(hasil), f"{rp(fc[i])} × {porsi*100:.2f}% ({cocok})"))
        rumus = [f"Rumus Excel untuk A (tempel di sel kosong): {sumifs(cab, brg, bd[0], bd[-1])}",
                 f"Rumus Excel untuk B: {sumifs(None, None, bd[0], bd[-1])}",
                 "Rumus Excel mengacu ke sheet 'Data bersih' di file Excel hasil ekspor ini. Porsi = A ÷ B."]
        return judul, pd.DataFrame(r, columns=["Langkah", "Angka", "Cara mendapatkannya"]), rumus

    bersih = lambda idx: [i for i in idx if i != "(kosong)" and not str(i).startswith(("Lainnya (", "TOTAL"))]
    jejak = []
    bb, bc = R["by_barang"], R["by_cabang"]
    nb = bersih(bb.index)
    if nb:
        nm = nb[0]
        jejak.append(trace(f"Nama Barang {nm}", lambda d: d["barang"] == nm, [bb.loc[nm, k] for k in kol_p], bb.loc[nm, R["porsi_label"]] / 100, brg=nm))
    nc = bersih(bc.index)
    if nc:
        nm = nc[0]
        jejak.append(trace(f"Cabang {nm}", lambda d: d["cabang"] == nm, [bc.loc[nm, k] for k in kol_p], bc.loc[nm, R["porsi_label"]] / 100, cab=nm))
    pt = R["pivot_tbl"]
    pt = pt[~pt["Cabang"].astype(str).str.startswith(("Subtotal ", "TOTAL")) & (pt["Cabang"] != "(kosong)") & (pt["Nama Barang"] != "(kosong)")]
    if len(pt):
        row = pt.sort_values(R["pv_lbl_proy"], ascending=False).iloc[0]
        c0, b0 = row["Cabang"], row["Nama Barang"]
        jejak.append(trace(f"Cabang {c0} × Nama Barang {b0}", lambda d: (d["cabang"] == c0) & (d["barang"] == b0),
                           [row[k] for k in kol_p], None, cab=c0, brg=b0))
    jejak = [j for j in jejak if j]

    # ---------- 4. arti kolom
    pl = R["porsi_label"]; kt = f"Total proyeksi ({LF})"
    bd0 = lbl([bd[0]])
    kol_bc = pd.DataFrame([
        ("Nama Barang / Cabang", "Kolom Nama Barang atau Cabang di data. Yang kosong di data diberi label (kosong). Di tabel Nama Barang, barang di luar 10 terbesar dijumlahkan di baris Lainnya."),
        (f"{bd0}, dst. (kolom aktual)", "Jumlah kolom Total baris BELI untuk baris itu pada bulan itu. Satu kolom per bulan yang dipakai untuk porsi."),
        (f"Total {LB}", "Jumlah kolom-kolom bulan aktual di sebelah kiri. Ini angka A pada penelusuran di atas."),
        (pl, f"Total {LB} baris itu ÷ Total {LB} seluruh Pengeluaran (baris TOTAL), dikali 100. Semua baris (termasuk Lainnya) dijumlahkan = 100."),
        (f"{lbl([fut[0]])} (proyeksi), dst.", f"Proyeksi total bulan itu (model {best}) × Porsi baris itu ÷ 100. Satu kolom per bulan proyeksi."),
        (kt, "Jumlah kolom-kolom (proyeksi) di sebelah kirinya, yaitu total semua bulan proyeksi untuk baris itu."),
        ("Baris Lainnya", "Penjumlahan baris di luar 10 terbesar, kolom demi kolom."),
        ("Baris TOTAL", f"Penjumlahan semua baris, kolom demi kolom. Kolom aktual sama dengan Pengeluaran per bulan di tabel ringkasan; Total {LB} = angka B; kolom (proyeksi) sama dengan proyeksi total bulan itu; Porsi = 100."),
    ], columns=["Kolom", "Asal angkanya"])
    kol_pv = pd.DataFrame([
        ("Cabang, Nama Barang", "Pasangan Cabang dan Nama Barang di data. Yang kosong diberi label (kosong)."),
        (f"{lbl([m.index[0]])}, dst. (aktual)", "Jumlah kolom Total baris BELI untuk pasangan itu pada bulan itu. Kosong di data = 0; baris STOK/RECYCLE tidak punya nominal sehingga tidak ikut."),
        (f"Total aktual ({lbl(list(m.index))})", "Jumlah semua kolom bulan aktual di sebelah kirinya."),
        (f"Total {LB}", f"Jumlah kolom Total pasangan itu hanya untuk {LB}. Ini angka A pada penelusuran di atas."),
        (R["pv_lbl_porsi"], f"Total {LB} pasangan itu ÷ Total {LB} seluruh Pengeluaran (baris TOTAL), dikali 100."),
        (f"{lbl([fut[0]])} (proyeksi), dst.", f"Proyeksi total bulan itu (model {best}) × Porsi pasangan itu ÷ 100."),
        (R["pv_lbl_proy"], "Jumlah kolom (proyeksi) di sebelah kirinya."),
        ("Subtotal <Cabang>", "Penjumlahan semua Nama Barang di Cabang itu, kolom demi kolom."),
        ("TOTAL", "Penjumlahan semua pasangan. Kolom aktual sama dengan tabel ringkasan Pengeluaran total bulanan; kolom (proyeksi) sama dengan proyeksi total."),
        ("Pasangan yang berproyeksi 0", f"Pasangan yang tidak punya Total di {LB} porsinya 0, jadi proyeksinya 0 walau pernah muncul di bulan lain."),
    ], columns=["Kolom", "Asal angkanya"])
    rumus_bulan = f"Rumus Excel untuk Pengeluaran {lbl([m.index[0]])} (langkah 5): " + sumifs(None, None, m.index[0], m.index[0])
    return dict(rumus_bulan=rumus_bulan, alur=alur, asal=asal, catatan_asal=catatan_asal, jejak=jejak, kol_bc=kol_bc, kol_pv=kol_pv)


# ------------------------------------------------------------------ Excel
def susun_excel_items(R):
    """Daftar (sheet, judul, objek) yang sama isinya dengan Excel dari notebook (tanpa gambar grafik)."""
    EX = {}
    def ex(sheet, title, obj):
        EX.setdefault(sheet, []).append((title, obj))
    df = R["df"]
    ex("1 Kualitas data", "Contoh 5 baris pertama data mentah", R["raw"].head())
    ex("1 Kualitas data", "Laporan kualitas data", R["kualitas"])
    ex("1 Kualitas data", "Jumlah baris menurut sumber", R["sumber_cnt"])
    ex("1 Kualitas data", "Nama yang disamakan penulisannya (spasi ganda, spasi tak terlihat, huruf besar-kecil)", R["penyamaan"])
    ex("1 Kualitas data", "Baris BELI dengan Total kosong (dilewati saat menjumlahkan, seperti SUM di Excel)", R["kosong_tbl"])
    m = R["monthly"]
    tampil = m[["Pengeluaran", "Jumlah_baris", "Outlier"]].copy(); tampil.index = tampil.index.astype(str)
    ex("2 Total per bulan", "Total per bulan (Pengeluaran = jumlah kolom Total, baris BELI)", tampil.reset_index())
    ex("2 Total per bulan", "Catatan", [R["catatan_bulan"]])
    pb = m["Pengeluaran"].copy(); pb.index = pb.index.astype(str)
    pe = R["peng_ecom"].copy(); pe["Total"] = pe.sum(axis=1)
    ex("3 Eksplorasi", "Pengeluaran per bulan menurut E-commerce (baris BELI)", pe.reset_index().astype({"Bulan": str}))
    ex("3 Eksplorasi", "Jumlah baris per bulan menurut E-commerce", R["cnt_ecom"].reset_index().astype({"Bulan": str}))
    ex("3 Eksplorasi", "Top 10 Nama Barang menurut Total (seluruh bulan)", R["top_barang"])
    ex("3 Eksplorasi", "Total per Cabang (seluruh bulan)", R["total_cabang"])
    ex("3 Eksplorasi", "Total per E-commerce (STOK dan RECYCLE tidak punya nominal)", R["total_ecom"])
    ex("4 Backtest", "Hasil backtest (diurutkan dari MAE terkecil)", R["bt"])
    ex("4 Backtest", "Catatan", [R["catatan_bt"]])
    ex("5 Proyeksi", "Proyeksi", R["forecast"])
    ex("5 Proyeksi", "Catatan", R["catatan_fc"])
    ex("5 Proyeksi", "Jumlah seluruh bulan ke depan (batas bulanan dijumlahkan begitu saja, rentangnya sedikit lebih lebar dari seharusnya)", R["tot_h"])
    ex("5 Proyeksi", "Proyeksi semua model (pembanding)", R["compare"])
    ex("6 Per barang dan cabang", "Ringkasan Pengeluaran total bulanan (penyebut porsi dan proyeksi total)", R["ringkas_total"].reset_index())
    ex("6 Per barang dan cabang", "Per Nama Barang (10 terbesar, sisanya di baris Lainnya, baris TOTAL = proyeksi total per bulan)", R["by_barang"].reset_index())
    ex("6 Per barang dan cabang", "Per Cabang (baris TOTAL = proyeksi total per bulan)", R["by_cabang"].reset_index())
    ex("7 Pivot cabang x barang", "Ringkasan Pengeluaran total bulanan (penyebut porsi dan proyeksi total)", R["ringkas_total"].reset_index())
    ex("7 Pivot cabang x barang", "Tabel ringkasan per Cabang dan Nama Barang: aktual dan proyeksi (Rp)", R["pivot_tbl"])
    ex("7 Pivot cabang x barang", "Catatan", R["catatan_pv"])
    p = R["penurunan"]
    if p:
        ex("8 Analisis penurunan", "Kelompok bulan yang dibandingkan", p["kelompok"])
        ex("8 Analisis penurunan", "Ringkasan per bulan", p["ringkas"].reset_index())
        ex("8 Analisis penurunan", "Ringkasan kalimat", p["kalimat"])
        ex("8 Analisis penurunan", "Data grafik kiri: selisih dan penyebabnya (Rp, AKHIR − AWAL)", p["penyebab"])
        ex("8 Analisis penurunan", "Per Nama Barang, urut dari yang paling menurunkan Total (semua barang)", p["tabel"])
        ex("8 Analisis penurunan", "Per Cabang", p["by_cab"].reset_index())
        ex("8 Analisis penurunan", "Per E-commerce", p["by_plat"].reset_index())
    pj = R["penjelasan"]
    ex("9 Asal angka", "Dari data mentah sampai angka proyeksi", pj["alur"])
    ex("9 Asal angka", "Rumus Excel untuk memeriksa langkah 5", [pj["rumus_bulan"]])
    ex("9 Asal angka", "Asal proyeksi total per bulan", pj["asal"])
    ex("9 Asal angka", "Catatan", [pj["catatan_asal"]])
    for judul, tb, rumus in pj["jejak"]:
        ex("9 Asal angka", f"Penelusuran angka: {judul}", tb)
        ex("9 Asal angka", "Rumus Excel untuk memeriksa", rumus)
    ex("9 Asal angka", "Arti kolom tabel Per Nama Barang dan Per Cabang", pj["kol_bc"])
    ex("9 Asal angka", "Arti kolom tabel Cabang x Nama Barang", pj["kol_pv"])
    data_bersih = df[list(COL.values())].rename(columns={v: k for k, v in COL.items()}).copy()
    data_bersih["sumber"] = df["sumber"]
    data_bersih["Total (angka)"] = df["total_num"]
    ex("Data bersih", "Data bersih (kolom asli + sumber + Total sebagai angka)", data_bersih)
    return EX


def build_excel(R):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    EX = susun_excel_items(R)

    def fmt_kolom(nama):
        n = str(nama)
        if n.startswith(("Porsi", "% dari", "MAPE", "% baris")): return "0.0"
        if "Jumlah Pengajuan per bulan" in n: return "#,##0.0"
        return "#,##0"

    def nilai_excel(v):
        if v is None or v is pd.NaT or v is pd.NA: return None, None
        if isinstance(v, pd.Period): return str(v), None
        if isinstance(v, pd.Timestamp): return v.to_pydatetime(), "yyyy-mm-dd"
        if isinstance(v, (bool, np.bool_)): return bool(v), None
        if isinstance(v, (int, np.integer)): return int(v), "num"
        if isinstance(v, (float, np.floating)): return (None, None) if np.isnan(v) else (float(v), "num")
        return str(v), None

    wb = Workbook(); wb.remove(wb.active)
    fill_head = PatternFill("solid", fgColor="DDE6F5")
    fill_sub = PatternFill("solid", fgColor="EEF2F8")
    fill_proy = PatternFill("solid", fgColor="FBE3D3")
    daftar = []
    for sheet, items in EX.items():
        ws = wb.create_sheet(sheet[:31]); r = 1; lebar = {}
        for title, obj in items:
            daftar.append((sheet, title))
            ws.cell(r, 1, title).font = Font(bold=True, size=12); r += 1
            if isinstance(obj, pd.DataFrame):
                for j, c in enumerate(obj.columns, 1):
                    cell = ws.cell(r, j, str(c)); cell.font = Font(bold=True); cell.fill = fill_head
                    if "(proyeksi)" in str(c) or str(c).startswith("Total proyeksi"):
                        cell.fill = fill_proy
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                    lebar[j] = max(lebar.get(j, 0), min(len(str(c)), 24))
                r += 1
                fm = [fmt_kolom(c) for c in obj.columns]
                for row in obj.itertuples(index=False):
                    is_sub = isinstance(row[0], str) and row[0].startswith(("Subtotal ", "TOTAL", "Lainnya ("))
                    for j, v in enumerate(row, 1):
                        val, kind = nilai_excel(v)
                        cell = ws.cell(r, j, val)
                        if is_sub: cell.font = Font(bold=True); cell.fill = fill_sub
                        if kind == "num": cell.number_format = fm[j - 1]
                        elif kind: cell.number_format = kind
                        if val is not None: lebar[j] = max(lebar.get(j, 0), min(len(str(val)), 40))
                    r += 1
                r += 2
            elif isinstance(obj, (list, tuple)):
                for line in obj:
                    ws.cell(r, 1, str(line)); r += 1
                r += 2
        for j, w in lebar.items():
            ws.column_dimensions[get_column_letter(j)].width = max(w + 2, 10)
    ws0 = wb.create_sheet("Daftar isi", 0)
    ws0.cell(1, 1, "Sheet").font = Font(bold=True); ws0.cell(1, 2, "Isi").font = Font(bold=True)
    for i, (sh, ti) in enumerate(daftar, 2):
        ws0.cell(i, 1, sh); ws0.cell(i, 2, ti)
    ws0.column_dimensions["A"].width = 28; ws0.column_dimensions["B"].width = 110
    buf = io.BytesIO(); wb.save(buf)
    return buf.getvalue()
