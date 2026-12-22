"""Logika hitung proyeksi Pengeluaran ATK.
Kolom data: Bulan, Nama Barang, Unit, Jumlah Realisasi, Ekspedisi, Cabang, Total Price.
Tidak bergantung pada streamlit."""
import io
import re
import numpy as np
import pandas as pd

VERSION = "2026-12-22-d"

# nama kolom di data  ->  nama internal
COL = {"Bulan": "bulan_raw", "Nama Barang": "barang", "Unit": "unit", "Jumlah Realisasi": "qty_raw",
       "Ekspedisi": "ekspedisi", "Cabang": "cabang", "Total Price": "total"}
# ejaan lain untuk nama kolom (dicocokkan tanpa huruf besar-kecil dan tanpa spasi)
ALIAS_KOLOM = {"ekpesidi": "Ekspedisi", "ekpedisi": "Ekspedisi", "expedisi": "Ekspedisi", "ekspedisi": "Ekspedisi",
               "cabanggudang": "Cabang", "cabang": "Cabang", "totalprice": "Total Price", "total": "Total Price",
               "jumlahrealisasi": "Jumlah Realisasi", "bulan": "Bulan", "namabarang": "Nama Barang", "unit": "Unit"}
# penyamaan manual untuk salah ketik (tulisan di data -> tulisan baku). Silakan ubah / tambah.
PENYAMAAN_MANUAL = {
    "Relisasi Gabungan": "Realisasi Gabungan", "Realisasi Gabunga": "Realisasi Gabungan", "Realiasi Gabungan": "Realisasi Gabungan",
    "Tdak Ralisasi": "Tidak Realisasi",
    "Antaraja": "Anteraja", "INTERALAN": "INTERNALAN", "WALK": "WALKIN",
}
BULAN_ID = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "mei": 5, "may": 5, "jun": 6, "jul": 7, "agu": 8, "ags": 8, "agt": 8,
            "aug": 8, "sep": 9, "okt": 10, "oct": 10, "nov": 11, "des": 12, "dec": 12}
BLN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
NAMA_MODEL = ["Naive", "Rata-rata", "MA-3", "Tren linear", "SES", "Ensemble", "Ensemble lama"]
KOSONG = "(kosong)"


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


# ------------------------------------------------------------------ baca file
def baca_file(file, nama=None, sheet=0):
    """file: path atau file-like. nama: nama file (untuk deteksi csv/xlsx)."""
    nama = (nama or str(file)).lower()
    if nama.endswith((".xlsx", ".xlsm", ".xls")):
        raw = pd.read_excel(file, sheet_name=sheet)
    else:
        raw = pd.read_csv(file)
    ganti = {}
    for c in raw.columns:
        k = re.sub(r"\s+", "", str(c)).casefold()
        if k in ALIAS_KOLOM:
            ganti[c] = ALIAS_KOLOM[k]
    raw = raw.rename(columns=ganti)
    wajib = [c for c in COL if c != "Cabang"]
    hilang = [c for c in wajib if c not in raw.columns]
    if hilang:
        raise ValueError(f"Kolom tidak ditemukan: {hilang}. Kolom yang ada: {list(raw.columns)}")
    if "Cabang" not in raw.columns:
        raw["Cabang"] = np.nan
    return raw


# ------------------------------------------------------------------ penyamaan teks
def samakan(s, nama_kolom, manual=None):
    """Samakan penulisan teks. Yang disamakan: spasi ganda / spasi tak terlihat / karakter tak tampak, huruf besar-kecil,
    bentuk karakter yang mirip (mis. x dan ×, huruf Cyrillic yang sama bentuknya dengan huruf Latin), tanda baca dan spasi
    di antara kata, serta salah ketik yang ada di daftar `manual` (tulisan di data -> tulisan baku).
    Penulisan yang dipakai = yang paling sering muncul di data (atau tulisan baku dari `manual`).
    Mengembalikan (teks bersih, tabel varian yang disamakan beserta kode karakter non-ASCII-nya)."""
    import unicodedata
    asli = s.astype("string")

    def rapi(t):
        t = unicodedata.normalize("NFKC", t)
        t = "".join(" " if (ch.isspace() or unicodedata.category(ch) in ("Zs", "Zl", "Zp", "Cc")) else ch
                    for ch in t if unicodedata.category(ch) != "Cf")
        return " ".join(t.split())

    def kunci0(t):
        t = rapi(t).casefold().replace("×", "x").replace("\u0445", "x")
        for a, b in (("\u0430", "a"), ("\u0435", "e"), ("\u043e", "o"), ("\u0440", "p"), ("\u0441", "c"), ("\u0443", "y")):
            t = t.replace(a, b)
        return "".join(ch for ch in t if unicodedata.category(ch)[0] in "LN")

    peta_manual = {kunci0(k): v for k, v in (manual or {}).items()}
    baku = {rapi(v) for v in (manual or {}).values()}

    def kunci(t):
        k = kunci0(t)
        return kunci0(peta_manual[k]) if k in peta_manual else k

    hitung = asli.value_counts()
    info = pd.DataFrame({"asli": [str(x) for x in hitung.index], "n": hitung.values})
    info["rapi"] = info["asli"].map(rapi)
    info["kunci"] = info["asli"].map(kunci)
    info["bobot"] = info["n"] + np.where(info["rapi"].isin(baku), 10 ** 9, 0)
    fr = info.groupby(["kunci", "rapi"])["bobot"].sum().reset_index().sort_values(["kunci", "bobot"], ascending=[True, False])
    kanon = fr.drop_duplicates("kunci").set_index("kunci")["rapi"]
    for v in (manual or {}).values():
        if kunci(v) in kanon.index:
            kanon[kunci(v)] = rapi(v)             # tulisan baku dari `manual` selalu menang
    info["jadi"] = info["kunci"].map(kanon)
    peta = dict(zip(info["asli"], info["jadi"]))
    bersih = asli.map(lambda x: peta.get(str(x), x) if pd.notna(x) else x).astype("string")
    beda = info[info["asli"] != info["jadi"]]
    tb = pd.DataFrame({
        "Kolom": nama_kolom,
        "Ditulis di data": beda["asli"].map(repr),
        "Disamakan menjadi": beda["jadi"],
        "Kode karakter non-ASCII": beda["asli"].map(lambda t: ", ".join(f"U+{ord(ch):04X}" for ch in t if ord(ch) > 127)),
        "Jumlah baris": beda["n"]}).reset_index(drop=True)
    return bersih, tb


# ------------------------------------------------------------------ parsing
def parse_total(x):
    """Total Price -> angka. Teks yang bukan angka dan sel kosong -> NaN (dilewati, seperti SUM di Excel)."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = re.sub(r"(?i)rp\.?|\s", "", str(x).strip())
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_qty(x):
    """Jumlah Realisasi -> (angka atau NaN, teks atau None). Isi sel yang seluruhnya angka dianggap angka; selain itu teks."""
    if pd.isna(x):
        return np.nan, None
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x), None
    s = str(x).strip()
    if s == "":
        return np.nan, None
    if re.fullmatch(r"-?\d+([.,]\d+)?", s):
        return float(s.replace(",", ".")), None
    return np.nan, s


PESAN_TAHUN = []   # catatan deteksi tahun dari pemanggilan parse_bulan terakhir


def parse_bulan(serie, tahun, deteksi=True):
    """Kolom Bulan -> Period bulanan. Menerima nama bulan (Januari, Jan, Agu/Agt/Ags, ...), boleh dengan tahun
    ('Januari 2026'), tanggal, atau angka 1-12. Bulan tanpa tahun: dimulai dari `tahun`, lalu tahun naik satu
    setiap kali urutan baris melompat mundur dari bulan akhir tahun ke awal tahun (mis. Des -> Jan)."""
    def satu(x):
        """-> (Period, tanpa_tahun)"""
        if pd.isna(x):
            return pd.NaT, False
        if isinstance(x, (pd.Timestamp, np.datetime64)) or hasattr(x, "year") and hasattr(x, "month") and not isinstance(x, str):
            return pd.Period(f"{x.year}-{x.month:02d}", freq="M"), False
        if isinstance(x, (int, float, np.integer, np.floating)):
            return (pd.Period(f"{tahun}-{int(x):02d}", freq="M"), True) if 1 <= int(x) <= 12 else (pd.NaT, False)
        t = str(x).strip()
        if re.fullmatch(r"\d{1,2}", t):
            return (pd.Period(f"{tahun}-{int(t):02d}", freq="M"), True) if 1 <= int(t) <= 12 else (pd.NaT, False)
        m = re.match(r"^(\d{4})-(\d{1,2})", t)
        if m:
            return pd.Period(f"{m.group(1)}-{int(m.group(2)):02d}", freq="M"), False
        m = re.match(r"^\d{1,2}[/-](\d{1,2})[/-](\d{4})", t)
        if m:
            return pd.Period(f"{m.group(2)}-{int(m.group(1)):02d}", freq="M"), False
        huruf = re.sub(r"[^a-z]", "", t.casefold())[:3]
        if huruf in BULAN_ID:
            th = re.search(r"(\d{4})", t)
            return pd.Period(f"{int(th.group(1)) if th else tahun}-{BULAN_ID[huruf]:02d}", freq="M"), th is None
        return pd.NaT, False
    hasil = [satu(v) for v in serie]
    per = [h[0] for h in hasil]; tanpa = [h[1] for h in hasil]
    PESAN_TAHUN.clear()
    idx = [i for i, t in enumerate(tanpa) if t]
    if deteksi and idx:
        bln = [per[i].month for i in idx]
        lompat = [k for k in range(1, len(bln)) if bln[k - 1] - bln[k] >= 6]
        if 1 <= len(lompat) <= 4:
            th, k = 0, 0
            for j, i in enumerate(idx):
                if k < len(lompat) and j == lompat[k]:
                    th += 1; k += 1
                per[i] = pd.Period(f"{per[i].year + th}-{per[i].month:02d}", freq="M")
            PESAN_TAHUN.append(f"Kolom Bulan tanpa tahun: tahun ditebak dari urutan baris (mulai {tahun}, naik satu tiap kali urutan "
                               f"kembali dari akhir tahun ke awal tahun; {len(lompat)} kali). Hasil: {min(p for p in per if pd.notna(p))} s/d {max(p for p in per if pd.notna(p))}. "
                               "Salah kalau baris tidak urut menurut waktu; isi tahun di kolom Bulan supaya pasti.")
        elif len(lompat) > 4:
            PESAN_TAHUN.append(f"Kolom Bulan tanpa tahun dan urutan baris tidak runtut ({len(lompat)} lompatan mundur), jadi semua dianggap tahun {tahun}. "
                               "Isi tahun di kolom Bulan (mis. Januari 2027) kalau datanya lebih dari setahun.")
    return pd.Series(per, index=serie.index)


def bersihkan(raw, tahun=2026, manual=None, abaikan_realisasi=()):
    df = raw[list(COL)].rename(columns=COL).copy()
    manual = PENYAMAAN_MANUAL if manual is None else manual
    df["bulan"] = parse_bulan(df["bulan_raw"], tahun)
    pq = df["qty_raw"].apply(parse_qty)
    df["qty_num"] = pq.str[0].astype(float)
    df["qty_teks"] = pq.str[1]
    df["total_num"] = df["total"].apply(parse_total).astype(float)
    kosong_awal = {c: int(df[c].isna().sum() + (df[c].astype("string").str.strip() == "").sum()) for c in ["barang", "unit", "cabang", "ekspedisi"]}
    peny = []
    for c, nm in [("barang", "Nama Barang"), ("unit", "Unit"), ("cabang", "Cabang"), ("ekspedisi", "Ekspedisi"), ("qty_teks", "Jumlah Realisasi (teks)")]:
        df[c], pm = samakan(df[c], nm, manual)
        peny.append(pm)
    penyamaan = pd.concat(peny, ignore_index=True)
    for c in ["barang", "unit", "cabang", "ekspedisi"]:
        df[c] = df[c].fillna(KOSONG).astype(str).replace("", KOSONG)
    df["realisasi_ket"] = np.where(df["qty_teks"].notna(), df["qty_teks"].astype(object),
                                   np.where(df["qty_num"].notna(), "(angka)", KOSONG))
    ab = {str(x).strip().casefold() for x in abaikan_realisasi}
    dipakai = ~df["realisasi_ket"].astype(str).str.strip().str.casefold().isin(ab)
    df["pengeluaran"] = np.where(dipakai, df["total_num"], np.nan)
    df["qty_pakai"] = np.where(dipakai, df["qty_num"], np.nan)   # Jumlah Realisasi angka (baris yang diabaikan tidak dihitung)
    if df["bulan"].notna().sum() == 0:
        raise ValueError("Kolom Bulan tidak ada yang terbaca. Isi yang dikenali: nama bulan (Januari, Jan, ...), tanggal, atau angka 1-12.")
    return df, penyamaan, kosong_awal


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


def f_ens(y, h):   # tanpa Tren linear
    return np.mean([f_ma3(y, h), f_ses(y, h), f_mean(y, h)], axis=0)


def f_ens_lama(y, h):   # versi lama (dengan Tren linear), pembanding
    return np.mean([f_ma3(y, h), f_linear(y, h), f_ses(y, h), f_mean(y, h)], axis=0)


MODELS = {"Naive": f_naive, "Rata-rata": f_mean, "MA-3": f_ma3,
          "Tren linear": f_linear, "SES": f_ses, "Ensemble": f_ens, "Ensemble lama": f_ens_lama}


def backtest(fn, y, min_train):
    act, pred = [], []
    for i in range(min_train, len(y)):
        pred.append(fn(y[:i], 1)[0]); act.append(y[i])
    return np.array(act), np.array(pred)


# ------------------------------------------------------------------ agregat per kolom
def agregat_dim(df, monthly, kol, top=6):
    """Jumlah baris dan Pengeluaran per bulan menurut isi sebuah kolom (mis. Ekspedisi).
    Untuk grafik, nilai di luar `top` terbesar digabung menjadi 'Lainnya'.
    Mengembalikan (jumlah baris, Pengeluaran, warna)."""
    peng = (df[df["pengeluaran"].notna()].pivot_table(index="bulan", columns=kol, values="pengeluaran", aggfunc="sum", fill_value=0)
              .reindex(monthly.index, fill_value=0))
    cnt = df.pivot_table(index="bulan", columns=kol, values="barang", aggfunc="count", fill_value=0).reindex(monthly.index, fill_value=0)
    besar = list(peng.sum().sort_values(ascending=False).index[:top])

    def gabung(t):
        t = t.copy()
        lain = [c for c in t.columns if c not in besar]
        if lain:
            t["Lainnya"] = t[lain].sum(axis=1)
        return t[[c for c in besar if c in t.columns] + (["Lainnya"] if lain else [])]
    peng, cnt = gabung(peng), gabung(cnt)
    palet = ["#2a6fdb", "#e8743b", "#8e6bd8", "#d4a017", "#2aa6a6", "#c2548a"]
    warna = {}
    for i, c in enumerate(peng.columns):
        warna[c] = "#9aa5b1" if c in ("Lainnya", KOSONG) else palet[i % len(palet)]
    cnt.columns.name = None; peng.columns.name = None
    cnt.index.name = peng.index.name = "Bulan"
    return cnt, peng, warna


# ------------------------------------------------------------------ pipeline utama
def jalankan(raw, horizon=3, model_pick="Ensemble", n_last=3, n_porsi=3,
             cap_outlier=False, drop_partial_last_month=False, tahun=2026, manual=None, abaikan_realisasi=()):
    R = {"pengaturan": dict(horizon=horizon, model_pick=model_pick, n_last=n_last, n_porsi=n_porsi, cap_outlier=cap_outlier,
                            drop_partial_last_month=drop_partial_last_month, tahun=tahun, abaikan_realisasi=list(abaikan_realisasi))}
    df, penyamaan, kosong_awal = bersihkan(raw, tahun, manual, abaikan_realisasi)
    R["df"], R["raw"], R["penyamaan"] = df, raw, penyamaan

    # --- kualitas data
    pe = df["pengeluaran"]
    n_ang, n_teks = int(df["qty_num"].notna().sum()), int(df["qty_teks"].notna().sum())
    idx = pd.period_range(df["bulan"].min(), df["bulan"].max(), freq="M")
    ada = set(df["bulan"].dropna())
    tanpa_baris = [lbl([p]) for p in idx if p not in ada]
    dup_kol = ["bulan_raw", "barang", "unit", "qty_raw", "ekspedisi", "cabang", "total"]
    R["kualitas"] = pd.DataFrame({
        "Keterangan": ["Jumlah baris", "Bulan tidak terbaca", "Bulan paling awal", "Bulan paling akhir",
                       "Bulan tanpa baris di antara keduanya", "Total Price kosong", "Jumlah Realisasi kosong",
                       "Jumlah Realisasi berisi angka", "Jumlah Realisasi berisi teks", "Nama Barang kosong", "Cabang kosong",
                       "Ekspedisi kosong", "Baris kembar persis"],
        "Nilai": [len(df), int(df["bulan"].isna().sum()), lbl([idx[0]]), lbl([idx[-1]]),
                  ", ".join(tanpa_baris) if tanpa_baris else "tidak ada", int(df["total_num"].isna().sum()),
                  int(df["qty_raw"].isna().sum()), n_ang, n_teks, kosong_awal["barang"], kosong_awal["cabang"],
                  kosong_awal["ekspedisi"], int(raw.duplicated().sum())]})
    rt = df.groupby("realisasi_ket").agg(**{"Jumlah baris": ("barang", "size"), "Baris Total Price terisi": ("pengeluaran", "count"),
                                            "Total Price (Rp)": ("pengeluaran", "sum")})
    rt["Baris Total Price kosong"] = rt["Jumlah baris"] - rt["Baris Total Price terisi"]
    R["realisasi_tbl"] = rt.sort_values("Total Price (Rp)", ascending=False).rename_axis("Jumlah Realisasi").reset_index()
    kos = df[df["total_num"].isna()][["bulan_raw", "barang", "unit", "qty_raw", "ekspedisi", "cabang", "total"]]
    R["kosong_tbl"] = kos.rename(columns={v: k for k, v in COL.items()}).reset_index(drop=True)

    # --- total per bulan
    monthly = (df.dropna(subset=["bulan"]).groupby("bulan").agg(Pengeluaran=("pengeluaran", "sum"), Jumlah_baris=("barang", "size"))
                 .reindex(idx, fill_value=0))
    monthly.index.name = "Bulan"
    if drop_partial_last_month:
        monthly = monthly.iloc[:-1]
    y = monthly["Pengeluaran"]
    med = y.median(); mad = (y - med).abs().median()
    monthly["z_robust"] = 0.6745 * (y - med) / mad if mad > 0 else 0.0
    monthly["Outlier"] = monthly["z_robust"].abs() > 3.5
    R["monthly"] = monthly
    R["catatan_tahun"] = list(PESAN_TAHUN)
    R["catatan_bulan"] = (f"Bulan paling akhir di data: {lbl([idx[-1]])}. Kalau datanya belum penuh sebulan, "
                          "aktifkan 'Buang bulan terakhir'.")
    if len(monthly) < 3:
        raise ValueError("Data kurang dari 3 bulan, belum bisa diproyeksikan.")

    # --- eksplorasi
    cnt, peng_ek, warna_ek = agregat_dim(df, monthly, "ekspedisi")
    R["cnt_ekspedisi"], R["peng_ekspedisi"], R["warna_ekspedisi"] = cnt, peng_ek, warna_ek
    R["top_barang"] = df.groupby("barang")["pengeluaran"].sum().sort_values(ascending=False).head(10) \
                        .rename("Total").rename_axis("Nama Barang").reset_index()
    R["total_cabang"] = df.groupby("cabang")["pengeluaran"].sum().sort_values(ascending=False) \
                          .rename("Total").rename_axis("Cabang").reset_index()
    R["total_ekspedisi"] = (df.groupby("ekspedisi").agg(Total=("pengeluaran", "sum"), Jumlah_baris=("barang", "size"))
                              .rename(columns={"Jumlah_baris": "Jumlah baris"})
                              .sort_values(["Total", "Jumlah baris"], ascending=False).rename_axis("Ekspedisi").reset_index())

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
    R["bulan_uji"] = list(monthly.index[min_train:])
    R["catatan_bt"] = (f"Bulan yang diuji: {lbl(R['bulan_uji'])} ({len(R['bulan_uji'])} bulan; tiap bulan ditebak hanya dari bulan-bulan sebelumnya, "
                       f"minimal {min_train} bulan) | terbaik menurut MAE: {auto_best} | dipakai: {best_name}")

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
                       "(dihitung dari RMSE backtest)."]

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
    akt = (recent.pivot_table(index=dim, columns="bulan", values="pengeluaran", aggfunc="sum", fill_value=0)
                 .reindex(columns=bd, fill_value=0))
    akt.columns = [lbl([p]) for p in bd]
    tot_dasar = akt.sum(axis=1)
    share = tot_dasar / tot_dasar.sum()
    kol_p = [f"{lbl([p])} (proyeksi)" for p in R["future_idx"]]
    kol_tot = f"Total proyeksi ({lbl(list(R['future_idx']))})"
    out = akt.copy()
    out[f"Total {lbl(bd)}"] = tot_dasar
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
    return out


def _ringkas_total(R):
    """Pengeluaran total: aktual tiap bulan, total bulan dasar porsi (penyebut), proyeksi."""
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
    pv = df[df["pengeluaran"].notna()].copy()
    aktual = (pv.pivot_table(index=["cabang", "barang"], columns="bulan", values="pengeluaran", aggfunc="sum", fill_value=0)
                .reindex(columns=list(monthly.index), fill_value=0))
    kol_hist = [lbl([p]) for p in aktual.columns]
    aktual.columns = kol_hist
    bulan_dasar = list(monthly.index[-R["n_recent"]:])
    dasar = pv[pv["bulan"].isin(bulan_dasar)].groupby(["cabang", "barang"])["pengeluaran"].sum()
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
        f"{len(aktual)} pasangan Cabang–Nama Barang. Berproyeksi 0 (tidak ada Total Price di {lbl(bulan_dasar)}): {n0}",
        "Cek total aktual per bulan vs Pengeluaran per bulan: " + ("cocok" if sel_aktual < 1 else f"TIDAK cocok, selisih terbesar {rp(sel_aktual)}"),
        "Cek total proyeksi vs proyeksi model: " + ("cocok" if sel_proy < 1 else f"TIDAK cocok, selisih {rp(sel_proy)}"),
    ]
    R["catatan_pv"] = [
        "Isi sel = jumlah kolom Total Price. Total Price yang kosong dilewati seperti SUM di Excel.",
        f"Kolom (proyeksi) = total proyeksi bulan itu (model: {R['best_name']}) × porsi pasangan Cabang–Nama Barang dalam Total Price {lbl(bulan_dasar)}. Ini pembagian proporsional, bukan model terpisah per pasangan.",
        f"Pasangan Cabang–Nama Barang yang tidak punya Total Price di {lbl(bulan_dasar)} berproyeksi 0 walau pernah muncul di bulan lain (jumlahnya: {n0} dari {len(aktual)} pasangan).",
        f"Cabang atau Nama Barang yang kosong di data diberi label {KOSONG} supaya total tabel cocok dengan Pengeluaran per bulan.",
    ]


def sba(y, h, alpha=0.2):
    """Croston-SBA untuk barang yang dipesan putus-putus. Jumlah per kali pesan dihaluskan (alpha), jarak antar pesanan
    = jumlah bulan / banyak bulan yang ada pesanannya, lalu dikoreksi (1 - alpha/2). Hasil = kebutuhan rata-rata per bulan (datar)."""
    y = np.asarray(y, float); nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.zeros(h)
    z = y[nz[0]]
    for t in nz[1:]:
        z += alpha * (y[t] - z)
    return np.repeat((1 - alpha / 2) * z * len(nz) / len(y), h)


def proyeksi_jumlah(R, metode=None):
    """Proyeksi Jumlah Realisasi (angka saja) per bulan. Tiap pasangan Cabang × Nama Barang diproyeksikan dari riwayat
    Jumlah Realisasi-nya sendiri (Croston-SBA, cocok untuk barang yang tidak dipesan tiap bulan). Per Nama Barang dan per Cabang
    adalah penjumlahan dari pasangan itu, jadi semua tabel cocok. Proyeksi dibulatkan ke bilangan bulat (sisa terbesar)."""
    df, monthly = R["df"], R["monthly"]
    ms = list(monthly.index); Hn = len(R["future_idx"])
    d = df[df["bulan"].notna() & df["qty_pakai"].notna()]
    A = d.pivot_table(index=["cabang", "barang"], columns="bulan", values="qty_pakai", aggfunc="sum", fill_value=0).reindex(columns=ms, fill_value=0.0)
    A = A[A.sum(axis=1) > 0]
    if len(A) == 0:
        raise ValueError("Tidak ada Jumlah Realisasi berisi angka.")
    Y = A.values.astype(float)
    F = np.array([sba(y, Hn) for y in Y])                       # pasangan × bulan proyeksi
    tgt = [int(round(float(F[:, j].sum()))) for j in range(Hn)]
    Fi = np.floor(F).astype(int)
    for j in range(Hn):
        sisa = tgt[j] - Fi[:, j].sum()
        if sisa > 0: Fi[np.argsort(-(F[:, j] - Fi[:, j]), kind="stable")[:sisa], j] += 1
        elif sisa < 0: Fi[np.argsort((F[:, j] - Fi[:, j]), kind="stable")[:-sisa], j] -= 1
    bd = list(ms[-R["n_recent"]:])
    kol_p = [f"{lbl([p])} (proyeksi)" for p in R["future_idx"]]
    kol_tot = f"Total proyeksi ({lbl(list(R['future_idx']))})"
    lab_dasar, lab_porsi = f"Total {lbl(bd)}", f"Porsi % ({lbl(bd)})"
    lab_akt = f"Total aktual ({lbl(ms)})"
    TOT = "TOTAL"
    P = pd.DataFrame(Fi, index=A.index, columns=kol_p)
    Pb = A[bd].sum(axis=1)
    def _tabel(aktual, proy, kunci, pakai_aktual_total=False):
        t = pd.DataFrame(index=aktual.index)
        for p in (ms if pakai_aktual_total else bd): t[lbl([p])] = aktual[p]
        if pakai_aktual_total: t[lab_akt] = aktual[ms].sum(axis=1)
        t[lab_dasar] = aktual[bd].sum(axis=1)
        t[lab_porsi] = t[lab_dasar] / Pb.sum() * 100 if Pb.sum() else 0.0
        for k in kol_p: t[k] = proy[k]
        t[kol_tot] = proy[kol_p].sum(axis=1)
        return t
    # per Nama Barang
    tb = _tabel(A.groupby(level="barang").sum(), P.groupby(level="barang").sum(), "barang")
    tb = tb.sort_values(kol_tot, ascending=False)
    tb = pd.concat([tb, pd.DataFrame([tb.sum()], index=[TOT])]).rename_axis("Nama Barang").reset_index()
    # per Cabang
    tc = _tabel(A.groupby(level="cabang").sum(), P.groupby(level="cabang").sum(), "cabang").sort_values(kol_tot, ascending=False)
    tc = pd.concat([tc, pd.DataFrame([tc.sum()], index=[TOT])]).rename_axis("Cabang").reset_index()
    # Cabang × Nama Barang (dengan Subtotal)
    full = _tabel(A, P, None, True)
    urut = full.groupby(level="cabang")[lab_akt].sum().sort_values(ascending=False).index
    baris = []
    for cab in urut:
        sub = full.loc[cab].sort_values(lab_akt, ascending=False)
        for brg, r in sub.iterrows(): baris.append([cab, brg, *r.values])
        baris.append([f"Subtotal {cab}", "", *sub.sum().values])
    baris.append([TOT, "", *full.sum().values])
    pv = pd.DataFrame(baris, columns=["Cabang", "Nama Barang", *full.columns])
    # ringkasan
    rg = {lbl([p]): [float(A[p].sum())] for p in ms}
    rg[lab_dasar] = [float(Pb.sum())]
    for k in kol_p: rg[k] = [int(P[k].sum())]
    rg[kol_tot] = [int(P.values.sum())]
    ringkas = pd.DataFrame(rg, index=["Jumlah Realisasi total (semua Cabang dan Nama Barang, Unit dijumlah apa adanya)"])
    # backtest 1 langkah pada total bulanan: jumlah proyeksi per pasangan (SBA) vs model total
    tot = Y.sum(axis=0); mt = R.get("min_train", 3 if len(tot) >= 6 else 2)
    rows = []
    def _bt(nama, fn):
        e = [tot[t] - fn(t) for t in range(mt, len(tot))]; ap = [tot[t] for t in range(mt, len(tot))]
        e = np.array(e); ap = np.array(ap)
        rows.append({"Model": nama, "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
                     "MAPE %": float((np.abs(e[ap > 0]) / ap[ap > 0]).mean() * 100) if (ap > 0).any() else np.nan})
    _bt("SBA per Cabang × Nama Barang (dijumlah)", lambda t: float(sum(sba(y[:t], 1)[0] for y in Y)))
    for nm, fn in MODELS.items():
        _bt(f"{nm} (langsung pada total)", lambda t, fn=fn: float(fn(tot[:t], 1)[0]))
    bt = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    cek = bool(tb[kol_tot].iloc[-1] == tc[kol_tot].iloc[-1] == pv[kol_tot].iloc[-1] == ringkas[kol_tot].iloc[0])
    return {"ringkas": ringkas, "by_barang": tb, "by_cabang": tc, "pivot": pv, "metode": "SBA per Cabang × Nama Barang", "bt": bt, "cek": cek}


NAMA_KOL = {"cabang": "Cabang", "barang": "Nama Barang", "unit": "Unit", "ekspedisi": "Ekspedisi"}
UKURAN = {"Total Price (Rp)": "pengeluaran", "Jumlah Realisasi": "qty_pakai"}


def rekap_bulanan(df, baris, ukuran="Total Price (Rp)", cabang=None, barang=None, ekspedisi=None, bulan=None):
    """Jumlah Total Price (Rp) atau Jumlah Realisasi (hanya yang berisi angka) per bulan.
    baris: daftar kolom untuk baris tabel, dari 'cabang', 'barang', 'unit', 'ekspedisi'.
    cabang / barang / ekspedisi: daftar nilai yang dipertahankan (None = semua).
    bulan: daftar label bulan yang ditampilkan, mis. ["Jan 2026", "Mar 2026"] (None = semua); Total hanya menjumlahkan bulan itu.
    Sel kosong dilewati seperti SUM di Excel. Baris TOTAL = jumlah semua baris tabel."""
    d = df[df["bulan"].notna()]
    for kol, pil in (("cabang", cabang), ("barang", barang), ("ekspedisi", ekspedisi)):
        if pil is not None:
            d = d[d[kol].isin(list(pil))]
    idx = pd.period_range(df["bulan"].min(), df["bulan"].max(), freq="M")
    if bulan is not None:
        idx = [p for p in idx if lbl([p]) in set(bulan)]
    nilai = UKURAN[ukuran]
    d = d[d[nilai].notna()]
    nama = [NAMA_KOL[b] for b in baris]
    if len(d):
        pv = d.pivot_table(index=baris, columns="bulan", values=nilai, aggfunc="sum", fill_value=0)
    else:
        pv = pd.DataFrame(index=pd.MultiIndex.from_arrays([[] for _ in baris], names=baris))
    pv = pv.reindex(columns=idx, fill_value=0)
    pv.columns = [lbl([p]) for p in idx]
    pv["Total"] = pv.sum(axis=1)
    pv = pv.sort_values("Total", ascending=False).reset_index()
    pv.columns = nama + list(pv.columns[len(baris):])
    tot = {c: pv[c].sum() for c in pv.columns[len(baris):]}
    tot.update({nama[0]: "TOTAL", **{n: "" for n in nama[1:]}})
    return pd.concat([pv, pd.DataFrame([tot])], ignore_index=True)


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
    kelompok = [f"Kelompok AWAL  = bulan {A} ({nb0} bulan)", f"Kelompok AKHIR = bulan {Z} ({nl} bulan)"]
    d = df[df["pengeluaran"].notna()]

    g = df.dropna(subset=["bulan"]).groupby("bulan")
    ringkas = pd.DataFrame({
        "Pengeluaran": g["pengeluaran"].sum(),
        "Jumlah baris": g.size(),
        "Baris Total Price kosong": g["pengeluaran"].apply(lambda x: x.isna().sum()),
        "Baris Jumlah Realisasi berisi angka": g["qty_num"].count(),
        "Baris Jumlah Realisasi berisi teks": g["qty_teks"].count(),
    }).reindex(months).fillna(0)
    terisi = (ringkas["Jumlah baris"] - ringkas["Baris Total Price kosong"]).replace(0, np.nan)
    ringkas["Rata-rata Total Price per baris terisi"] = ringkas["Pengeluaran"] / terisi
    ringkas.index = ringkas.index.astype(str); ringkas.index.name = "Bulan"

    avg_base = ringkas.loc[[str(p) for p in base_m], "Pengeluaran"].mean()
    avg_last = ringkas.loc[[str(p) for p in last_m], "Pengeluaran"].mean()
    delta = avg_last - avg_base

    ok = d["qty_num"].notna() & (d["qty_num"] > 0)
    num, oth = d[ok], d[~ok]

    def rata(sub, ms, kol):
        return sub[sub["bulan"].isin(ms)].groupby(["barang", "unit"])[kol].sum() / len(ms)

    t = pd.concat({"qty_0": rata(num, base_m, "qty_num"), "qty_1": rata(num, last_m, "qty_num"),
                   "tot_0": rata(num, base_m, "pengeluaran"), "tot_1": rata(num, last_m, "pengeluaran"),
                   "oth_0": rata(oth, base_m, "pengeluaran"), "oth_1": rata(oth, last_m, "pengeluaran")}, axis=1).fillna(0)
    t["P0"] = t["tot_0"] / t["qty_0"].replace(0, np.nan)
    t["P1"] = t["tot_1"] / t["qty_1"].replace(0, np.nan)
    ada_dua = (t["qty_0"] > 0) & (t["qty_1"] > 0)
    t["sebab_jumlah"] = 0.0; t["sebab_harga"] = 0.0; t["sebab_baru_hilang"] = 0.0
    t.loc[ada_dua, "sebab_jumlah"] = (t["qty_1"] - t["qty_0"]) * t["P0"]
    t.loc[ada_dua, "sebab_harga"] = (t["P1"] - t["P0"]) * t["qty_1"]
    t.loc[~ada_dua, "sebab_baru_hilang"] = t["tot_1"] - t["tot_0"]
    t["sebab_bukan_angka"] = t["oth_1"] - t["oth_0"]
    t["total_0"] = t["tot_0"] + t["oth_0"]; t["total_1"] = t["tot_1"] + t["oth_1"]
    t["selisih"] = t["total_1"] - t["total_0"]
    ef = t[["sebab_jumlah", "sebab_harga", "sebab_baru_hilang", "sebab_bukan_angka"]].sum()

    def selisih_by(dim, nama):
        x0 = d[d["bulan"].isin(base_m)].groupby(dim)["pengeluaran"].sum() / nb0
        x1 = d[d["bulan"].isin(last_m)].groupby(dim)["pengeluaran"].sum() / nl
        o = pd.concat([x0.rename(f"Rata-rata Total Price per bulan ({A})"), x1.rename(f"Rata-rata Total Price per bulan ({Z})")], axis=1).fillna(0)
        o["Selisih Total Price (AKHIR − AWAL)"] = o.iloc[:, 1] - o.iloc[:, 0]
        o["% dari seluruh selisih"] = o["Selisih Total Price (AKHIR − AWAL)"] / delta * 100 if delta else np.nan
        o.index.name = nama
        return o.sort_values("Selisih Total Price (AKHIR − AWAL)")

    by_cab, by_ek = selisih_by("cabang", "Cabang"), selisih_by("ekspedisi", "Ekspedisi")
    arah = "turun" if delta < 0 else "naik"
    nm = lambda ix: f"{ix[0]} ({ix[1]})"
    urut = t.sort_values("selisih")
    kalimat = [
        f"Rata-rata Pengeluaran sebulan {arah} {abs(delta)/avg_base*100:.0f}%: dari {rp(avg_base)} (rata-rata sebulan kelompok AWAL, {A}) menjadi {rp(avg_last)} (rata-rata sebulan kelompok AKHIR, {Z}). Selisih kelompok AKHIR − AWAL: {rp(delta)}.",
        f"Penyebab selisih (AKHIR − AWAL): Jumlah Realisasi berubah {rp(ef['sebab_jumlah'])} | Harga per Unit berubah {rp(ef['sebab_harga'])} | barang baru / tidak muncul lagi {rp(ef['sebab_baru_hilang'])} | Jumlah Realisasi bukan angka {rp(ef['sebab_bukan_angka'])}",
        "Nama Barang yang paling menurunkan Total Price : " + "; ".join(f"{nm(i)} {rp(r.selisih)}" for i, r in urut.head(3).iterrows()),
        "Nama Barang yang paling menaikkan Total Price  : " + "; ".join(f"{nm(i)} {rp(r.selisih)}" for i, r in urut.tail(3)[::-1].iterrows()),
        f"Cabang dengan selisih terbesar: {by_cab.index[0]} ({rp(by_cab.iloc[0, 2])}); Ekspedisi: {by_ek.index[0]} ({rp(by_ek.iloc[0, 2])})",
    ]
    tabel = t.sort_values("selisih").reset_index().rename(columns={
        "barang": "Nama Barang", "unit": "Unit",
        "qty_0": f"Rata-rata Jumlah Realisasi per bulan ({A})", "qty_1": f"Rata-rata Jumlah Realisasi per bulan ({Z})",
        "P0": f"Harga per Unit ({A})", "P1": f"Harga per Unit ({Z})",
        "total_0": f"Rata-rata Total Price per bulan ({A})", "total_1": f"Rata-rata Total Price per bulan ({Z})",
        "selisih": "Selisih Total Price (AKHIR − AWAL)",
        "sebab_jumlah": "Karena Jumlah Realisasi berubah", "sebab_harga": "Karena Harga per Unit berubah",
        "sebab_baru_hilang": "Karena barang baru / tidak muncul lagi", "sebab_bukan_angka": "Karena Jumlah Realisasi bukan angka"})
    tabel = tabel.drop(columns=["tot_0", "tot_1", "oth_0", "oth_1"])
    penyebab = pd.DataFrame({
        "Penyebab": ["Selisih seluruhnya", "Karena Jumlah Realisasi berubah", "Karena Harga per Unit berubah",
                     "Karena barang baru / tidak muncul lagi", "Karena Jumlah Realisasi bukan angka"],
        "Rp (AKHIR − AWAL)": [delta, ef["sebab_jumlah"], ef["sebab_harga"], ef["sebab_baru_hilang"], ef["sebab_bukan_angka"]]})
    R["penurunan"] = dict(A=A, Z=Z, kelompok=kelompok, ringkas=ringkas, kalimat=kalimat, tabel=tabel, penyebab=penyebab,
                          by_cab=by_cab, by_ek=by_ek, delta=delta, avg_base=avg_base, avg_last=avg_last,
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
        s = f'=SUMIFS({rng("H")}'
        if cab: s += f',{rng("F")},"{cab}"'
        if brg: s += f',{rng("B")},"{brg}"'
        s += f',{rng("A")},">="&DATE({a.year},{a.month},1),{rng("A")},"<"&DATE({z1.year},{z1.month},1))'
        return s

    alur = pd.DataFrame([
        ("1", "Baca data", "Tiap baris file = satu baris data. Kolom yang dipakai: Bulan, Nama Barang, Unit, Jumlah Realisasi, Ekspedisi, Cabang, Total Price."),
        ("2", "Bulan dibaca", "Isi kolom Bulan (mis. Januari) dibaca sebagai bulan di tahun yang diatur di Pengaturan. Di Excel hasil ekspor, ini kolom Bulan di sheet 'Data bersih' (tanggal 1 tiap bulan)."),
        ("3", "Total Price dijadikan angka", "Total Price dibaca sebagai angka (tulisan seperti Rp 1.250.000 ikut dikonversi). Yang kosong dilewati, seperti SUM di Excel, tidak diisi tebakan. Di Excel: kolom 'Total Price (angka)'."),
        ("4", "Jumlah Realisasi", "Isi Jumlah Realisasi yang seluruhnya angka dibaca sebagai angka. Isi yang berupa teks (mis. Stok Lama, Recycle) dibiarkan sebagai teks dan tidak diberi arti; barisnya tetap dihitung selama Total Price terisi."),
        ("5", "Pengeluaran per bulan", f"Semua Total Price dalam satu bulan dijumlahkan. Contoh {lbl([m.index[0]])} = {rp(m['Pengeluaran'].iloc[0])}. Hasilnya tabel 'Total per bulan'. Rumus Excel yang sama ada di bawah tabel ini."),
        ("6", "Proyeksi total per bulan", f"Dari Pengeluaran per bulan ({lbl(list(m.index))}), model {best} menghitung total {LF}. Rinciannya ada di tabel 'Asal proyeksi total' di bawah."),
        ("7", "Porsi", f"Porsi sebuah baris (Cabang, Nama Barang, atau pasangan keduanya) = Total Price baris itu di {LB} ÷ Total seluruh Pengeluaran di {LB}."),
        ("8", "Proyeksi per baris", "Proyeksi baris itu untuk satu bulan = proyeksi total bulan itu (langkah 6) × porsinya (langkah 7). Jumlah semua baris selalu sama dengan proyeksi total."),
    ], columns=["Langkah", "Apa yang dilakukan", "Penjelasan"])
    rumus_bulan = f"Rumus Excel untuk Pengeluaran {lbl([m.index[0]])} (langkah 5): " + sumifs(None, None, m.index[0], m.index[0])

    h = len(fut)
    komp = {"MA-3": f_ma3(R["y_model"], h),
            "SES": f_ses(R["y_model"], h), "Rata-rata": f_mean(R["y_model"], h)}
    asal = pd.DataFrame({"Bulan": [lbl([p]) for p in fut], **{k: np.round(v) for k, v in komp.items()}})
    asal["Rata-rata ketiganya (= Ensemble)"] = np.round(np.mean(list(komp.values()), axis=0))
    asal[f"Proyeksi total yang dipakai (model {best})"] = np.round(fc)
    catatan_asal = ("Ensemble = rata-rata MA-3, SES, dan Rata-rata. " if best == "Ensemble" else
                    f"Model yang dipakai adalah {best}; kolom lain hanya pembanding. ") + \
                   f"MA-3 = rata-rata 3 bulan terakhir ({lbl(list(m.index[-3:]))}); Rata-rata = rata-rata semua bulan ({lbl(list(m.index))}); " \
                   "SES = rata-rata dengan bobot lebih besar ke bulan terbaru."

    pv = df[df["pengeluaran"].notna()].copy()
    tot_bulan = m["Pengeluaran"]
    kol_p = [f"{lbl([p])} (proyeksi)" for p in fut]

    def trace(judul, mask, nilai_tabel, porsi_tabel, cab=None, brg=None):
        sub = pv[mask(pv)]
        per = sub.groupby("bulan")["pengeluaran"].sum().reindex(bd, fill_value=0)
        a, b = per.sum(), tot_bulan.loc[bd].sum()
        if b == 0:
            return None
        porsi = a / b
        r = []
        for p in bd:
            r.append((f"Total Price {judul}, {lbl([p])}", rp(per[p]), "jumlah kolom Total Price untuk baris ini di bulan itu"))
        r.append((f"A = jumlah Total Price {judul}, {LB}", rp(a), "penjumlahan baris di atas"))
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

    bersih = lambda idx: [i for i in idx if i != KOSONG and not str(i).startswith(("Lainnya (", "TOTAL"))]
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
    pt = pt[~pt["Cabang"].astype(str).str.startswith(("Subtotal ", "TOTAL")) & (pt["Cabang"] != KOSONG) & (pt["Nama Barang"] != KOSONG)]
    if len(pt):
        row = pt.sort_values(R["pv_lbl_proy"], ascending=False).iloc[0]
        c0, b0 = row["Cabang"], row["Nama Barang"]
        jejak.append(trace(f"Cabang {c0} × Nama Barang {b0}", lambda d: (d["cabang"] == c0) & (d["barang"] == b0),
                           [row[k] for k in kol_p], None, cab=c0, brg=b0))
    jejak = [j for j in jejak if j]

    pl = R["porsi_label"]; kt = f"Total proyeksi ({LF})"; bd0 = lbl([bd[0]])
    kol_bc = pd.DataFrame([
        ("Nama Barang / Cabang", f"Kolom Nama Barang atau Cabang di data. Yang kosong di data diberi label {KOSONG}. Di tabel Nama Barang, barang di luar 10 terbesar dijumlahkan di baris Lainnya."),
        (f"{bd0}, dst. (kolom aktual)", "Jumlah kolom Total Price untuk baris itu pada bulan itu. Satu kolom per bulan yang dipakai untuk porsi."),
        (f"Total {LB}", "Jumlah kolom-kolom bulan aktual di sebelah kiri. Ini angka A pada penelusuran di atas."),
        (pl, f"Total {LB} baris itu ÷ Total {LB} seluruh Pengeluaran (baris TOTAL), dikali 100. Semua baris (termasuk Lainnya) dijumlahkan = 100."),
        (f"{lbl([fut[0]])} (proyeksi), dst.", f"Proyeksi total bulan itu (model {best}) × Porsi baris itu ÷ 100. Satu kolom per bulan proyeksi."),
        (kt, "Jumlah kolom-kolom (proyeksi) di sebelah kirinya, yaitu total semua bulan proyeksi untuk baris itu."),
        ("Baris Lainnya", "Penjumlahan baris di luar 10 terbesar, kolom demi kolom."),
        ("Baris TOTAL", f"Penjumlahan semua baris, kolom demi kolom. Kolom aktual sama dengan Pengeluaran per bulan di tabel ringkasan; Total {LB} = angka B; kolom (proyeksi) sama dengan proyeksi total bulan itu; Porsi = 100."),
    ], columns=["Kolom", "Asal angkanya"])
    kol_pv = pd.DataFrame([
        ("Cabang, Nama Barang", f"Pasangan Cabang dan Nama Barang di data. Yang kosong diberi label {KOSONG}."),
        (f"{lbl([m.index[0]])}, dst. (aktual)", "Jumlah kolom Total Price untuk pasangan itu pada bulan itu. Kosong di data = 0."),
        (f"Total aktual ({lbl(list(m.index))})", "Jumlah semua kolom bulan aktual di sebelah kirinya."),
        (f"Total {LB}", f"Jumlah Total Price pasangan itu hanya untuk {LB}. Ini angka A pada penelusuran di atas."),
        (R["pv_lbl_porsi"], f"Total {LB} pasangan itu ÷ Total {LB} seluruh Pengeluaran (baris TOTAL), dikali 100."),
        (f"{lbl([fut[0]])} (proyeksi), dst.", f"Proyeksi total bulan itu (model {best}) × Porsi pasangan itu ÷ 100."),
        (R["pv_lbl_proy"], "Jumlah kolom (proyeksi) di sebelah kirinya."),
        ("Subtotal <Cabang>", "Penjumlahan semua Nama Barang di Cabang itu, kolom demi kolom."),
        ("TOTAL", "Penjumlahan semua pasangan. Kolom aktual sama dengan tabel ringkasan Pengeluaran total bulanan; kolom (proyeksi) sama dengan proyeksi total."),
        ("Pasangan yang berproyeksi 0", f"Pasangan yang tidak punya Total Price di {LB} porsinya 0, jadi proyeksinya 0 walau pernah muncul di bulan lain."),
    ], columns=["Kolom", "Asal angkanya"])
    return dict(rumus_bulan=rumus_bulan, alur=alur, asal=asal, catatan_asal=catatan_asal, jejak=jejak, kol_bc=kol_bc, kol_pv=kol_pv)


# ------------------------------------------------------------------ Excel
def data_bersih_tabel(R):
    df = R["df"]
    t = pd.DataFrame({
        "Bulan": df["bulan"].map(lambda p: pd.Timestamp(p.year, p.month, 1) if pd.notna(p) else pd.NaT),
        "Nama Barang": df["barang"], "Unit": df["unit"], "Jumlah Realisasi": df["qty_raw"],
        "Ekspedisi": df["ekspedisi"], "Cabang": df["cabang"], "Total Price": df["total"], "Total Price (angka)": df["total_num"]})
    return t


def susun_excel_items(R):
    """Daftar (sheet, judul, objek): isi Excel sama dengan tabel di notebook / app."""
    EX = {}
    def ex(sheet, title, obj):
        EX.setdefault(sheet, []).append((title, obj))
    ex("1 Kualitas data", "Contoh 5 baris pertama data mentah", R["raw"].head())
    ex("1 Kualitas data", "Laporan kualitas data", R["kualitas"])
    ex("1 Kualitas data", "Total Price menurut isi Jumlah Realisasi (teks tidak diberi arti; semua baris dengan Total Price terisi tetap dijumlahkan)", R["realisasi_tbl"])
    ex("1 Kualitas data", "Nama yang disamakan penulisannya (spasi, huruf besar-kecil, karakter mirip, dan salah ketik di PENYAMAAN_MANUAL)", R["penyamaan"])
    ko = R["kosong_tbl"]
    ex("1 Kualitas data", f"Baris dengan Total Price kosong (dilewati saat menjumlahkan, seperti SUM di Excel){'; 300 baris pertama dari ' + str(len(ko)) if len(ko) > 300 else ''}", ko.head(300))
    m = R["monthly"]
    tampil = m[["Pengeluaran", "Jumlah_baris", "Outlier"]].copy(); tampil.index = tampil.index.astype(str)
    ex("2 Total per bulan", "Total per bulan (Pengeluaran = jumlah kolom Total Price)", tampil.reset_index())
    ex("2 Total per bulan", "Catatan", [R["catatan_bulan"]] + R.get("catatan_tahun", []))
    pe = R["peng_ekspedisi"].copy(); pe["Total"] = pe.sum(axis=1)
    ex("3 Eksplorasi", "Pengeluaran per bulan menurut Ekspedisi (enam terbesar, sisanya Lainnya)", pe.reset_index().astype({"Bulan": str}))
    ex("3 Eksplorasi", "Jumlah baris per bulan menurut Ekspedisi", R["cnt_ekspedisi"].reset_index().astype({"Bulan": str}))
    ex("3 Eksplorasi", "Top 10 Nama Barang menurut Total Price (seluruh bulan)", R["top_barang"])
    ex("3 Eksplorasi", "Total per Cabang (seluruh bulan)", R["total_cabang"])
    ex("3 Eksplorasi", "Total per Ekspedisi (seluruh bulan)", R["total_ekspedisi"])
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
    ex("7 Pivot cabang x barang", "Pengecekan", R["pv_cek"])
    ex("7 Pivot cabang x barang", "Catatan", R["catatan_pv"])
    p = R["penurunan"]
    if p:
        ex("8 Analisis penurunan", "Kelompok bulan yang dibandingkan", p["kelompok"])
        ex("8 Analisis penurunan", "Ringkasan per bulan", p["ringkas"].reset_index())
        ex("8 Analisis penurunan", "Ringkasan kalimat", p["kalimat"])
        ex("8 Analisis penurunan", "Selisih dan penyebabnya (Rp, AKHIR − AWAL)", p["penyebab"])
        ex("8 Analisis penurunan", "Per Nama Barang dan Unit, urut dari yang paling menurunkan Total Price (semua barang)", p["tabel"])
        ex("8 Analisis penurunan", "Per Cabang", p["by_cab"].reset_index())
        ex("8 Analisis penurunan", "Per Ekspedisi", p["by_ek"].reset_index())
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
    for ukr in UKURAN:
        for baris, jud in ((["barang", "unit"], "per Nama Barang dan Unit"), (["cabang"], "per Cabang"), (["ekspedisi"], "per Ekspedisi"),
                           (["cabang", "barang", "unit"], "per Cabang × Nama Barang dan Unit")):
            ex("10 Rekap bulanan", f"{ukr} {jud}, per bulan (kosong dilewati; Jumlah Realisasi hanya yang berisi angka, Unit berbeda dijumlahkan apa adanya)",
               rekap_bulanan(R["df"], baris, ukr))
    try:
        pj_ = proyeksi_jumlah(R)
        ex("11 Proyeksi jumlah", f"Ringkasan Jumlah Realisasi total bulanan (model: {pj_['metode']})", pj_["ringkas"].reset_index().rename(columns={"index": "Keterangan"}))
        ex("11 Proyeksi jumlah", "Jumlah Realisasi per Nama Barang: aktual bulan dasar dan proyeksi (proyeksi total × porsi)", pj_["by_barang"])
        ex("11 Proyeksi jumlah", "Jumlah Realisasi per Cabang: aktual bulan dasar dan proyeksi (proyeksi total × porsi)", pj_["by_cabang"])
        ex("11 Proyeksi jumlah", "Jumlah Realisasi per Cabang × Nama Barang: aktual dan proyeksi (proyeksi total × porsi)", pj_["pivot"])
        ex("11 Proyeksi jumlah", "Backtest 1 langkah pada total Jumlah Realisasi bulanan", pj_["bt"])
        ex("11 Proyeksi jumlah", "Cara baca", ["Tiap pasangan Cabang × Nama Barang diproyeksikan dari riwayat Jumlah Realisasi-nya sendiri dengan Croston-SBA (cocok untuk barang yang tidak dipesan tiap bulan): jumlah per kali pesan dikali frekuensi bulan yang ada pesanannya, dikoreksi bias. Hasilnya datar per bulan. Barang yang hanya sekali dipesan dalam seluruh riwayat hanya dapat jumlah pesanan ÷ jumlah bulan.",
                                                 "Per Nama Barang dan per Cabang adalah penjumlahan dari pasangan itu, jadi semua tabel cocok. Proyeksi dibulatkan ke bilangan bulat per bulan (metode sisa terbesar). Kolom Porsi % hanya gambaran sebaran Jumlah Realisasi di bulan dasar, bukan dasar proyeksi.",
                                                 "Unit yang berbeda dijumlahkan apa adanya (Rim + Pcs + Roll), jadi angka TOTAL hanya gambaran besar. Teks di Jumlah Realisasi (Stok Lama, dst.) atau kosong tidak dihitung."])
    except Exception:
        pass
    ex("Data bersih", "Data bersih (Bulan = tanggal 1 tiap bulan; Total Price (angka) = Total Price sebagai angka)", data_bersih_tabel(R))
    return EX


def build_excel(R, gambar=None):
    """gambar: {nama sheet: [(judul, path png), ...]} (opsional; dipakai notebook)."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    EX = susun_excel_items(R)
    gambar = gambar or {}

    def fmt_kolom(nama, sheet=""):
        n = str(nama)
        if sheet.startswith("11 Proyeksi jumlah"):
            return "0.0" if n.startswith("Porsi") else "#,##0"
        if n.startswith(("Porsi", "% dari", "MAPE", "% baris")): return "0.0"
        if "Jumlah Realisasi per bulan" in n: return "#,##0.0"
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
    sheets = list(EX) + [s for s in gambar if s not in EX]
    for sheet in sheets:
        items = EX.get(sheet, [])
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
                fm = [fmt_kolom(c, sheet) for c in obj.columns]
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
        for judul, path in gambar.get(sheet, []):
            from openpyxl.drawing.image import Image as XLImage
            daftar.append((sheet, judul))
            ws.cell(r, 1, judul).font = Font(bold=True, size=12); r += 1
            img = XLImage(path); img.width, img.height = img.width * 0.55, img.height * 0.55
            ws.add_image(img, f"A{r}"); r += int(img.height / 20) + 3
    ws0 = wb.create_sheet("Daftar isi", 0)
    ws0.cell(1, 1, "Sheet").font = Font(bold=True); ws0.cell(1, 2, "Isi").font = Font(bold=True)
    for i, (sh, ti) in enumerate(daftar, 2):
        ws0.cell(i, 1, sh); ws0.cell(i, 2, ti)
    ws0.column_dimensions["A"].width = 28; ws0.column_dimensions["B"].width = 110
    buf = io.BytesIO(); wb.save(buf)
    return buf.getvalue()
