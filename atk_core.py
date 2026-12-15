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
    for c in ["barang", "unit", "cabang", "ecom"]:
        df[c] = df[c].astype("string").str.strip()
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
    return df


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
    df = bersihkan(raw)
    R["df"] = df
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
    cnt = (df.pivot_table(index="bulan", columns="sumber", values="barang", aggfunc="count", fill_value=0)
             .reindex(monthly.index, fill_value=0))
    cnt.columns.name = None; cnt.index.name = "Bulan"
    R["cnt_sumber"] = cnt
    R["top_barang"] = df.groupby("barang")["pengeluaran"].sum().sort_values(ascending=False).head(10) \
                        .rename("Total").rename_axis("Nama Barang").reset_index()
    R["total_cabang"] = df.groupby("cabang")["pengeluaran"].sum().sort_values(ascending=False) \
                          .rename("Total").rename_axis("Cabang").reset_index()
    R["total_ecom"] = (df[df["sumber"] == "BELI"].groupby("ecom")["pengeluaran"].agg(["sum", "count"])
                         .rename(columns={"sum": "Total", "count": "Jumlah baris"})
                         .sort_values("Total", ascending=False).rename_axis("E-commerce").reset_index())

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
    R["by_barang"] = _project_by(df, monthly, "barang", "Nama Barang", R)
    R["by_cabang"] = _project_by(df, monthly, "cabang", "Cabang", R)

    _pivot(R)
    _penurunan(R)
    return R


def _project_by(df, monthly, dim, nama, R, top=10):
    recent = df.loc[df["bulan"].isin(monthly.index[-R["n_recent"]:]), [dim, "pengeluaran"]].copy()
    recent[dim] = recent[dim].fillna("").astype(str).str.strip().replace("", "(kosong)")
    share = recent.groupby(dim)["pengeluaran"].sum()
    share = share / share.sum()
    kol_p = [f"{lbl([p])} (proyeksi)" for p in R["future_idx"]]
    kol_tot = f"Total proyeksi ({lbl(list(R['future_idx']))})"
    out = pd.DataFrame({k: share * v for k, v in zip(kol_p, R["fc"])})
    out[R["porsi_label"]] = share * 100
    out[kol_tot] = out[kol_p].sum(axis=1)
    out = out.sort_values(kol_tot, ascending=False)
    total = out.sum()
    if len(out) > top:
        sisa = out.iloc[top:]
        out = pd.concat([out.head(top), pd.DataFrame([sisa.sum()], index=[f"Lainnya ({len(sisa)} {nama})"])])
    out = pd.concat([out, pd.DataFrame([total], index=["TOTAL"])])
    out.index.name = nama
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
    full = aktual.join(proy)
    full[lbl_aktual] = aktual.sum(axis=1)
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
    ex("1 Kualitas data", "Baris BELI dengan Total kosong (dilewati saat menjumlahkan, seperti SUM di Excel)", R["kosong_tbl"])
    m = R["monthly"]
    tampil = m[["Pengeluaran", "Jumlah_baris", "Outlier"]].copy(); tampil.index = tampil.index.astype(str)
    ex("2 Total per bulan", "Total per bulan (Pengeluaran = jumlah kolom Total, baris BELI)", tampil.reset_index())
    ex("2 Total per bulan", "Catatan", [R["catatan_bulan"]])
    pb = m["Pengeluaran"].copy(); pb.index = pb.index.astype(str)
    cnt = R["cnt_sumber"].copy()
    ex("3 Eksplorasi", "Pengeluaran per bulan", pb.rename("Pengeluaran").rename_axis("Bulan").reset_index())
    ex("3 Eksplorasi", "Jumlah baris per bulan menurut sumber", cnt.reset_index().astype({"Bulan": str}))
    ex("3 Eksplorasi", "Top 10 Nama Barang menurut Total (seluruh bulan)", R["top_barang"])
    ex("3 Eksplorasi", "Total per Cabang (seluruh bulan)", R["total_cabang"])
    ex("3 Eksplorasi", "Total per E-commerce (baris BELI)", R["total_ecom"])
    ex("4 Backtest", "Hasil backtest (diurutkan dari MAE terkecil)", R["bt"])
    ex("4 Backtest", "Catatan", [R["catatan_bt"]])
    ex("5 Proyeksi", "Proyeksi", R["forecast"])
    ex("5 Proyeksi", "Catatan", R["catatan_fc"])
    ex("5 Proyeksi", "Jumlah seluruh bulan ke depan (batas bulanan dijumlahkan begitu saja, rentangnya sedikit lebih lebar dari seharusnya)", R["tot_h"])
    ex("5 Proyeksi", "Proyeksi semua model (pembanding)", R["compare"])
    ex("6 Per barang dan cabang", "Per Nama Barang (10 terbesar, sisanya di baris Lainnya, baris TOTAL = proyeksi total per bulan)", R["by_barang"].reset_index())
    ex("6 Per barang dan cabang", "Per Cabang (baris TOTAL = proyeksi total per bulan)", R["by_cabang"].reset_index())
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
