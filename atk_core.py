"""Logika hitung proyeksi Pengeluaran ATK.
Kolom data: Bulan, Nama Barang, Unit, Jumlah Realisasi, Ekspedisi, Cabang, Total Price.
Tidak bergantung pada streamlit."""
import io
import re
import numpy as np
import pandas as pd

VERSION = "2026-12-22-b"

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


# ------------------------------------------------------------------ pengadaan (procurement)
TINGKAT_LAYANAN = [0.85, 0.90, 0.95, 0.975, 0.99]
URUT_STATUS = ["Pesan sekarang", "Tipis", "Isi stok", "Aman", "Tidak ada kebutuhan"]


def sba(y, h, alpha=0.2):
    """Croston-SBA: untuk barang yang belanjanya putus-putus. Hasil = kebutuhan rata-rata per bulan (datar)."""
    y = np.asarray(y, float); nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.zeros(h)
    z, p, q = y[nz[0]], nz[0] + 1.0, 1.0
    for t in range(nz[0] + 1, len(y)):
        if y[t] > 0:
            z += alpha * (y[t] - z); p += alpha * (q - p); q = 1.0
        else:
            q += 1.0
    return np.repeat((1 - alpha / 2) * z / p, h)


METODE_JUMLAH = {
    "Rata-rata 3 bulan": lambda y, h: np.repeat(np.mean(y[-3:]), h),
    "Rata-rata 6 bulan": lambda y, h: np.repeat(np.mean(y[-6:]), h),
    "Rata-rata semua bulan": lambda y, h: np.repeat(np.mean(y), h),
    "SBA": sba,
}


def seri_jumlah(df):
    """Jumlah Realisasi (angka saja) per Nama Barang + Unit per bulan; bulan tanpa angka = 0. Hanya barang yang pernah > 0."""
    d = df[df["bulan"].notna() & df["qty_pakai"].notna()]
    idx = pd.period_range(df["bulan"].min(), df["bulan"].max(), freq="M")
    Q = d.pivot_table(index=["barang", "unit"], columns="bulan", values="qty_pakai", aggfunc="sum", fill_value=0).reindex(columns=idx, fill_value=0)
    return Q[Q.sum(axis=1) > 0]


def backtest_jumlah(Q, min_train=3):
    """Tiap metode meramal 1 bulan ke depan memakai data sebelumnya; selisih dikumpulkan dari semua barang dan bulan uji."""
    Y = Q.values.astype(float); T = Y.shape[1]; hasil = []
    for nama, fn in METODE_JUMLAH.items():
        err = []
        for t in range(min_train, T):
            for i in range(Y.shape[0]):
                if Y[i, :t].sum() == 0:
                    continue
                err.append(fn(Y[i, :t], 1)[0] - Y[i, t])
        err = np.array(err)
        hasil.append((nama, len(err), np.abs(err).mean() if len(err) else np.nan, np.sqrt((err ** 2).mean()) if len(err) else np.nan))
    return pd.DataFrame(hasil, columns=["Metode", "Jumlah uji (barang × bulan)", "MAE", "RMSE"]).sort_values("MAE").reset_index(drop=True)


def harga_unit_tertimbang(df, bulan=None):
    """Harga per Unit = jumlah Total Price ÷ jumlah Jumlah Realisasi, pada baris yang keduanya terisi (angka > 0)."""
    d = df[df["pengeluaran"].notna() & (df["qty_pakai"] > 0)]
    if bulan is not None:
        d = d[d["bulan"].isin(bulan)]
    g = d.groupby(["barang", "unit"]).agg(rp=("pengeluaran", "sum"), q=("qty_pakai", "sum"))
    return (g["rp"] / g["q"]).rename("harga")


def template_stok(df):
    Q = seri_jumlah(df)
    t = pd.DataFrame({"Nama Barang": Q.index.get_level_values(0), "Unit": Q.index.get_level_values(1)})
    t["Stok sekarang"] = np.nan; t["Lead time (hari)"] = np.nan; t["Kelipatan order"] = 1.0
    return t


def baca_stok(file, nama=None):
    """CSV/Excel isian stok: kolom Nama Barang, Unit, Stok sekarang, Lead time (hari), Kelipatan order."""
    nama = (nama or str(file)).lower()
    t = pd.read_excel(file) if nama.endswith((".xlsx", ".xls", ".xlsm")) else pd.read_csv(file)
    t.columns = [str(c).strip() for c in t.columns]
    for c in ("Nama Barang", "Unit"):
        if c not in t.columns:
            raise ValueError(f"Kolom {c} tidak ada di file stok. Kolom yang ada: {list(t.columns)}")
    for c in ("Stok sekarang", "Lead time (hari)", "Kelipatan order"):
        if c not in t.columns:
            t[c] = np.nan
        t[c] = pd.to_numeric(t[c], errors="coerce")
    return t[["Nama Barang", "Unit", "Stok sekarang", "Lead time (hari)", "Kelipatan order"]]


def gabung_stok(template, isian):
    """Isi template dengan isian (cocokkan dengan Nama Barang + Unit yang sudah disamakan penulisannya)."""
    if isian is None or len(isian) == 0:
        return template
    def kunci(t, c):
        return t[c].astype(str).map(lambda x: re.sub(r"[^0-9a-z]", "", x.casefold()))
    a = template.copy(); b = isian.copy()
    a["_k"] = kunci(a, "Nama Barang") + "|" + kunci(a, "Unit"); b["_k"] = kunci(b, "Nama Barang") + "|" + kunci(b, "Unit")
    b = b.drop_duplicates("_k", keep="last").set_index("_k")
    for c in ("Stok sekarang", "Lead time (hari)", "Kelipatan order"):
        ada = a["_k"].map(b[c]) if c in b.columns else pd.Series(np.nan, index=a.index)
        a[c] = ada.where(ada.notna(), a[c])
    return a.drop(columns="_k")


def prioritas(df):
    """Barang diurutkan dari Total Price terbesar. Kelas A = barang yang menyumbang sampai 80% Total Price, B = sampai 95%, C = sisanya."""
    d = df[df["bulan"].notna() & df["pengeluaran"].notna()]
    n_bln = df["bulan"].nunique()
    g = d.groupby(["barang", "unit"]).agg(rp=("pengeluaran", "sum"), bln=("bulan", "nunique"))
    q = df[df["qty_pakai"].notna()].groupby(["barang", "unit"])["qty_pakai"].sum()
    g["q"] = q.reindex(g.index)
    g = g.sort_values("rp", ascending=False)
    tot = g["rp"].sum()
    g["porsi"] = g["rp"] / tot * 100 if tot else 0.0
    g["kum"] = g["porsi"].cumsum()
    sebelum = g["kum"] - g["porsi"]
    g["kelas"] = np.where(sebelum < 80, "A", np.where(sebelum < 95, "B", "C"))
    g["harga"] = harga_unit_tertimbang(df).reindex(g.index)
    out = g.reset_index()
    return pd.DataFrame({"Nama Barang": out["barang"], "Unit": out["unit"], "Kelas": out["kelas"], "Total Price": out["rp"],
                         "Porsi %": out["porsi"], "Kumulatif %": out["kum"], "Bulan ada pembelian": out["bln"].astype(str) + f" dari {n_bln}",
                         "Jumlah Realisasi (angka)": out["q"], "Harga per Unit (rata-rata)": out["harga"]})


def daftar_belanja(df, stok=None, metode="auto", lead_hari=7.0, layanan=0.95, tinjau_bulan=1.0, n_harga=3):
    """Daftar belanja bulan depan per Nama Barang + Unit.
    Kebutuhan per bulan (D) = proyeksi Jumlah Realisasi. Stok pengaman = z × simpangan baku kebutuhan bulanan × akar(lead time).
    Titik pesan ulang = D × lead time + stok pengaman. Target stok = D × (lead time + periode tinjau) + stok pengaman untuk (lead time + periode tinjau).
    Perlu dibeli = Target stok − Stok sekarang (dibulatkan naik ke kelipatan order)."""
    from statistics import NormalDist
    Q = seri_jumlah(df)
    if len(Q) == 0:
        raise ValueError("Tidak ada Jumlah Realisasi berisi angka; daftar belanja tidak bisa dihitung.")
    bt = backtest_jumlah(Q)
    dipakai = bt.loc[0, "Metode"] if metode == "auto" else metode
    Y = Q.values.astype(float)
    D = np.array([METODE_JUMLAH[dipakai](y, 1)[0] for y in Y])
    sigma = Y.std(axis=1, ddof=1) if Y.shape[1] > 1 else np.zeros(len(Y))
    z = NormalDist().inv_cdf(layanan)
    t = template_stok(df) if stok is None else stok
    t = gabung_stok(template_stok(df), t) if stok is not None else t
    t = t.set_index(["Nama Barang", "Unit"])
    ket = t.reindex(Q.index)
    lead = ket["Lead time (hari)"].fillna(lead_hari).values.astype(float); lt = lead / 30.0
    kel = ket["Kelipatan order"].fillna(1.0).clip(lower=1e-9).values.astype(float)
    stk = ket["Stok sekarang"].values.astype(float)
    ss = z * sigma * np.sqrt(lt)
    rop = D * lt + ss
    target = D * (lt + tinjau_bulan) + z * sigma * np.sqrt(lt + tinjau_bulan)
    beli = np.where(np.isnan(stk), np.nan, np.ceil(np.maximum(target - np.nan_to_num(stk), 0) / kel - 1e-9) * kel)
    bln_akhir = list(Q.columns[-n_harga:])
    h = harga_unit_tertimbang(df, bln_akhir).reindex(Q.index)
    h = h.where(h.notna(), harga_unit_tertimbang(df).reindex(Q.index))
    cukup = np.where(D > 0, stk / np.where(D > 0, D, np.nan), np.nan)
    enam = Y[:, -6:].sum(1)
    status = np.where(np.isnan(stk), "Isi stok", np.where(stk <= rop, "Pesan sekarang", np.where(stk <= rop + D, "Tipis", "Aman")))
    status = np.where((D <= 0) & (enam <= 0), "Tidak ada kebutuhan", status)
    pr = prioritas(df).set_index(["Nama Barang", "Unit"])["Kelas"]
    out = pd.DataFrame({
        "Status": status, "Nama Barang": Q.index.get_level_values(0), "Unit": Q.index.get_level_values(1),
        "Kelas": pr.reindex(Q.index).values,
        "Kebutuhan per bulan": D, "Stok sekarang": stk, "Stok cukup untuk (bulan)": cukup, "Lead time (hari)": lead,
        "Stok pengaman": ss, "Titik pesan ulang": rop, "Target stok": target, "Perlu dibeli": beli,
        "Harga per Unit (perkiraan)": h.values, "Perkiraan Rp": beli * h.values,
    })
    out["_u"] = out["Status"].map({s: i for i, s in enumerate(URUT_STATUS)})
    out = out.sort_values(["_u", "Perkiraan Rp", "Kebutuhan per bulan"], ascending=[True, False, False]).drop(columns="_u").reset_index(drop=True)
    return {"tabel": out, "bt": bt, "metode": dipakai, "D": pd.Series(D, index=Q.index), "Q": Q, "z": z}


def _porsi_cabang(df, items, pakai):
    """Porsi tiap Cabang untuk tiap Nama Barang + Unit (Jumlah Realisasi angka) pada bulan `pakai`.
    Kalau satu barang tidak punya Jumlah Realisasi di bulan itu, dipakai porsi dari semua bulan."""
    d = df[df["bulan"].notna() & df["qty_pakai"].notna()]
    g_all = d.groupby(["barang", "unit", "cabang"])["qty_pakai"].sum().unstack(fill_value=0)
    g_n = d[d["bulan"].isin(list(pakai))].groupby(["barang", "unit", "cabang"])["qty_pakai"].sum().unstack(fill_value=0).reindex(index=g_all.index, columns=g_all.columns, fill_value=0)
    g = g_n.where(g_n.sum(axis=1) > 0, g_all)
    porsi = g.div(g.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return porsi.reindex(items).fillna(0)


def kebutuhan_cabang(df, D, n_porsi=5):
    """Kebutuhan per bulan (D, per Nama Barang + Unit) dibagi ke Cabang menurut porsi Jumlah Realisasi N bulan terakhir."""
    idx = pd.period_range(df["bulan"].min(), df["bulan"].max(), freq="M")
    pakai = list(idx[-n_porsi:]) if n_porsi else list(idx)
    porsi = _porsi_cabang(df, D.index, pakai)
    hasil = porsi.mul(D, axis=0)
    hasil["Total"] = hasil.sum(axis=1)
    hasil = hasil.sort_values("Total", ascending=False).reset_index()
    hasil = hasil.rename(columns={"barang": "Nama Barang", "unit": "Unit"})
    hasil.columns.name = None
    tot = {c: hasil[c].sum() for c in hasil.columns[2:]}; tot.update({"Nama Barang": "TOTAL", "Unit": ""})
    return pd.concat([hasil, pd.DataFrame([tot])], ignore_index=True)


def proyeksi_jumlah(R, metode="auto"):
    """Proyeksi Jumlah Realisasi (angka saja) per bulan: per Nama Barang + Unit, per Cabang, dan Cabang × Nama Barang + Unit.
    Tiap barang diproyeksikan dari riwayat Jumlah Realisasi-nya sendiri (Unit berbeda tidak bisa dibagi dari satu total);
    pembagian ke Cabang memakai porsi Jumlah Realisasi tiap Cabang pada bulan dasar. Baris TOTAL menjumlahkan Unit yang berbeda apa adanya."""
    df, monthly = R["df"], R["monthly"]
    ms = list(monthly.index)
    Q = seri_jumlah(df).reindex(columns=ms, fill_value=0)
    Q = Q[Q.sum(axis=1) > 0]
    if len(Q) == 0:
        raise ValueError("Tidak ada Jumlah Realisasi berisi angka.")
    bt = backtest_jumlah(Q)
    dipakai = bt.loc[0, "Metode"] if metode == "auto" else metode
    Hn = len(R["future_idx"]); Y = Q.values.astype(float)
    F = np.array([METODE_JUMLAH[dipakai](y, Hn) for y in Y])          # barang × bulan proyeksi
    bd = list(ms[-R["n_recent"]:]); lb = [lbl([p]) for p in bd]
    kol_p = [f"{lbl([p])} (proyeksi)" for p in R["future_idx"]]
    kol_tot = f"Total proyeksi ({lbl(list(R['future_idx']))})"
    lab_dasar = f"Total {lbl(bd)}"
    TOT = "TOTAL (Unit berbeda dijumlah apa adanya)"
    # --- ringkasan
    d = {lbl([p]): [Q[p].sum()] for p in ms}
    d[lab_dasar] = [Q[bd].sum().sum()]
    for k, j in zip(kol_p, range(Hn)):
        d[k] = [F[:, j].sum()]
    d[kol_tot] = [F.sum()]
    ringkas = pd.DataFrame(d, index=["Jumlah Realisasi total (semua Cabang dan Nama Barang, Unit dijumlah apa adanya)"]); ringkas.index.name = "Keterangan"
    # --- per Nama Barang + Unit
    t = pd.DataFrame({"Nama Barang": Q.index.get_level_values(0), "Unit": Q.index.get_level_values(1)})
    for p, c in zip(bd, lb): t[c] = Q[p].values
    t[lab_dasar] = Q[bd].sum(axis=1).values
    for j, k in enumerate(kol_p): t[k] = F[:, j]
    t[kol_tot] = F.sum(axis=1)
    t = t.sort_values(kol_tot, ascending=False)
    tot = {c: t[c].sum() for c in t.columns[2:]}; tot.update({"Nama Barang": TOT, "Unit": ""})
    by_barang = pd.concat([t, pd.DataFrame([tot])], ignore_index=True)
    # --- porsi Cabang per barang
    P = _porsi_cabang(df, Q.index, bd)
    # --- per Cabang
    d_ = df[df["bulan"].notna() & df["qty_pakai"].notna()]
    cabs = list(P.columns)
    akt_c = d_.pivot_table(index="cabang", columns="bulan", values="qty_pakai", aggfunc="sum", fill_value=0).reindex(index=cabs, columns=bd, fill_value=0)
    proy_c = pd.DataFrame({k: P.mul(F[:, j], axis=0).sum(axis=0) for j, k in enumerate(kol_p)}).reindex(cabs)
    c_ = pd.DataFrame({"Cabang": cabs})
    for p, c in zip(bd, lb): c_[c] = akt_c[p].values
    c_[lab_dasar] = akt_c.sum(axis=1).values
    c_[f"Porsi % ({lbl(bd)})"] = c_[lab_dasar] / c_[lab_dasar].sum() * 100 if c_[lab_dasar].sum() else 0.0
    for k in kol_p: c_[k] = proy_c[k].values
    c_[kol_tot] = proy_c.sum(axis=1).values
    c_ = c_.sort_values(kol_tot, ascending=False)
    totc = {c: c_[c].sum() for c in c_.columns[1:]}; totc["Cabang"] = TOT
    by_cabang = pd.concat([c_, pd.DataFrame([totc])], ignore_index=True)
    # --- Cabang × Nama Barang + Unit
    akt = d_.pivot_table(index=["cabang", "barang", "unit"], columns="bulan", values="qty_pakai", aggfunc="sum", fill_value=0).reindex(columns=ms, fill_value=0)
    pas = P.stack(); pas = pas[pas > 0]
    pas.index = pas.index.set_names(["barang", "unit", "cabang"])
    kunci = sorted(set(akt.index) | {(c, b, u) for b, u, c in pas.index})
    kunci = [k for k in kunci if (k[1], k[2]) in set(Q.index)]
    idxQ = {k: i for i, k in enumerate(Q.index)}
    rows = []
    for (cab, b, u) in kunci:
        sh = float(P.loc[(b, u), cab]); i = idxQ[(b, u)]
        a = akt.loc[(cab, b, u)] if (cab, b, u) in akt.index else pd.Series(0.0, index=ms)
        rows.append([cab, b, u, *[float(a[p]) for p in ms], float(a.sum()), float(a[bd].sum()), sh * 100, *[sh * F[i, j] for j in range(Hn)], sh * F[i].sum()])
    kol_hist = [lbl([p]) for p in ms]
    lab_akt = f"Total aktual ({lbl(ms)})"
    kolom = ["Cabang", "Nama Barang", "Unit", *kol_hist, lab_akt, lab_dasar, f"Porsi % dari barang ({lbl(bd)})", *kol_p, kol_tot]
    pv = pd.DataFrame(rows, columns=kolom)
    urut_cab = pv.groupby("Cabang")[lab_akt].sum().sort_values(ascending=False).index
    out = []
    num = [c for c in pv.columns[3:] if not c.startswith("Porsi")]
    for cab in urut_cab:
        sub = pv[pv["Cabang"] == cab].sort_values(lab_akt, ascending=False)
        out.append(sub)
        sr = {c: sub[c].sum() for c in num}; sr.update({"Cabang": f"Subtotal {cab}", "Nama Barang": "", "Unit": "", kolom[kolom.index(f"Porsi % dari barang ({lbl(bd)})")]: np.nan})
        out.append(pd.DataFrame([sr]))
    gr = {c: pv[c].sum() for c in num}; gr.update({"Cabang": "TOTAL", "Nama Barang": "", "Unit": "", f"Porsi % dari barang ({lbl(bd)})": np.nan})
    out.append(pd.DataFrame([gr]))
    pivot = pd.concat(out, ignore_index=True)[kolom]
    cek = bool(np.allclose(pv[kol_tot].sum(), F.sum()) and np.allclose(c_[kol_tot].sum(), F.sum()))
    return {"ringkas": ringkas, "by_barang": by_barang, "by_cabang": by_cabang, "pivot": pivot, "metode": dipakai, "bt": bt, "cek": cek}


def _kelompok(df, n_last):
    idx = list(pd.period_range(df["bulan"].min(), df["bulan"].max(), freq="M"))
    n = max(1, min(n_last, len(idx) - 1)) if len(idx) > 1 else 1
    return idx[:-n], idx[-n:]


def harga_per_unit(df, n_last=5, naik_persen=5.0):
    """Harga per Unit per bulan (Total Price ÷ Jumlah Realisasi) dan perubahannya, kelompok AKHIR dibanding kelompok AWAL."""
    awal, akhir = _kelompok(df, n_last)
    d = df[df["bulan"].notna() & df["pengeluaran"].notna() & (df["qty_pakai"] > 0)]
    idx = list(pd.period_range(df["bulan"].min(), df["bulan"].max(), freq="M"))
    rp = d.pivot_table(index=["barang", "unit"], columns="bulan", values="pengeluaran", aggfunc="sum").reindex(columns=idx)
    q = d.pivot_table(index=["barang", "unit"], columns="bulan", values="qty_pakai", aggfunc="sum").reindex(columns=idx)
    h = (rp / q).astype(float)
    out = h.copy(); out.columns = [lbl([p]) for p in idx]
    def grup(ms):
        return rp[ms].sum(axis=1, min_count=1) / q[ms].sum(axis=1, min_count=1) if ms else pd.Series(np.nan, index=h.index)
    a, z = grup(awal), grup(akhir)
    out[f"Harga {lbl(awal)} (AWAL)" if awal else "Harga AWAL"] = a
    out[f"Harga {lbl(akhir)} (AKHIR)"] = z
    out["Perubahan % (AKHIR − AWAL)"] = (z / a - 1) * 100
    out["Status"] = np.where(out["Perubahan % (AKHIR − AWAL)"] >= naik_persen, "Naik", np.where(out["Perubahan % (AKHIR − AWAL)"] <= -naik_persen, "Turun",
                              np.where(out["Perubahan % (AKHIR − AWAL)"].isna(), "Data belum cukup", "Stabil")))
    out = out.reset_index().rename(columns={"barang": "Nama Barang", "unit": "Unit"})
    out.columns.name = None
    out["_k"] = out["Perubahan % (AKHIR − AWAL)"].abs().fillna(-1)
    return out.sort_values("_k", ascending=False).drop(columns="_k").reset_index(drop=True)


def pemakaian(df, n_last=5):
    """Rata-rata Jumlah Realisasi per bulan di kelompok AWAL dan AKHIR, perubahannya, dan sudah berapa bulan barang tidak diminta."""
    Q = seri_jumlah(df)
    awal, akhir = _kelompok(df, n_last)
    ma = Q[awal].mean(axis=1) if awal else pd.Series(np.nan, index=Q.index)
    mz = Q[akhir].mean(axis=1)
    ada = Q.values > 0
    sejak = np.where(ada.any(1), np.argmax(ada[:, ::-1], axis=1), len(Q.columns))
    ub = ((mz / ma.replace(0, np.nan)) - 1) * 100
    st_ = np.where(sejak >= 3, "Tidak diminta ≥ 3 bulan",
          np.where(ma.isna(), "Data belum cukup",
          np.where((ma == 0) & (mz > 0), "Barang baru",
          np.where(ub >= 50, "Naik tajam", np.where(ub <= -50, "Turun tajam", "Stabil")))))
    out = pd.DataFrame({"Nama Barang": Q.index.get_level_values(0), "Unit": Q.index.get_level_values(1),
                        f"Rata-rata per bulan {lbl(awal)} (AWAL)" if awal else "Rata-rata per bulan (AWAL)": ma.values,
                        f"Rata-rata per bulan {lbl(akhir)} (AKHIR)": mz.values,
                        "Perubahan % (AKHIR − AWAL)": ub.values, "Bulan sejak terakhir diminta": sejak, "Status": st_})
    out["_k"] = out["Perubahan % (AKHIR − AWAL)"].abs().fillna(-1)
    return out.sort_values("_k", ascending=False).drop(columns="_k").reset_index(drop=True)


def teks_tanpa_angka(df):
    """Baris dengan Total Price terisi tetapi Jumlah Realisasi bukan angka: pengeluarannya tidak masuk hitungan jumlah barang."""
    d = df[df["pengeluaran"].notna() & df["qty_pakai"].isna()]
    return len(d), float(d["pengeluaran"].sum())


CARA_BACA = [
    "Kebutuhan per bulan = proyeksi Jumlah Realisasi (hanya yang berisi angka) per Nama Barang + Unit. Metode dipilih lewat backtest atau manual: Rata-rata 3 bulan, Rata-rata 6 bulan, Rata-rata semua bulan, atau SBA (Croston untuk barang yang tidak dibeli tiap bulan).",
    "Stok pengaman = z × simpangan baku Jumlah Realisasi per bulan (semua bulan) × akar(lead time dalam bulan). z mengikuti tingkat layanan: 85% = 1,04; 90% = 1,28; 95% = 1,64; 97,5% = 1,96; 99% = 2,33.",
    "Titik pesan ulang = Kebutuhan per bulan × lead time (bulan) + Stok pengaman. Kalau Stok sekarang sama dengan atau di bawah angka ini, barang harus dipesan sekarang.",
    "Target stok = Kebutuhan per bulan × (lead time + periode tinjau, dalam bulan) + stok pengaman untuk (lead time + periode tinjau).",
    "Perlu dibeli = Target stok − Stok sekarang, tidak kurang dari 0, dibulatkan naik ke kelipatan order.",
    "Status: Pesan sekarang = Stok sekarang ≤ Titik pesan ulang. Tipis = Stok sekarang ≤ Titik pesan ulang + Kebutuhan per bulan. Aman = di atas itu. Isi stok = Stok sekarang belum diisi. Tidak ada kebutuhan = proyeksi 0 dan tidak ada permintaan 6 bulan terakhir.",
    "Harga per Unit (perkiraan) = Total Price ÷ Jumlah Realisasi pada baris yang keduanya terisi, dari beberapa bulan terakhir (kalau tidak ada, dari semua bulan). Perkiraan Rp = Perlu dibeli × Harga per Unit.",
    "Kelas A, B, C: barang diurutkan dari Total Price terbesar. Kelas A = barang yang menyumbang sampai 80% dari seluruh Total Price, B = sampai 95%, C = sisanya.",
    "Stok sekarang dan Lead time diisi per Nama Barang + Unit untuk seluruh Cabang. Lead time kosong memakai angka bawaan di pengaturan.",
    "Proyeksi jumlah: tiap Nama Barang + Unit diproyeksikan dari riwayat Jumlah Realisasi-nya sendiri (metode sama dengan Daftar belanja), bukan dari satu total yang dibagi porsi, karena Unit yang berbeda tidak bisa dijumlahkan lalu dibagi. Pembagian ke Cabang memakai porsi Jumlah Realisasi tiap Cabang pada bulan dasar (N bulan terakhir); kalau barang tidak punya Jumlah Realisasi di bulan dasar, dipakai porsi dari semua bulan. Baris TOTAL menjumlahkan Unit yang berbeda apa adanya.",
    "Jumlah Realisasi yang berisi teks (Stok Lama, Tidak Realisasi, Minta SC, dst.) atau kosong tidak dihitung sebagai jumlah barang, walaupun Total Price-nya terisi dan tetap masuk Pengeluaran (Rp).",
]


def susun_pengadaan_items(df, hasil, kebutuhan_cab, prior, harga, pakai, proy_jml=None):
    """Isi sheet Excel untuk bagian pengadaan."""
    ex = {}
    ex["Daftar belanja"] = [(f"Daftar belanja bulan depan (metode kebutuhan: {hasil['metode']})", hasil["tabel"]),
                            ("Backtest metode kebutuhan (1 bulan ke depan, semua barang)", hasil["bt"])]
    ex["Prioritas barang"] = [("Barang menurut Total Price (kelas A, B, C)", prior)]
    ex["Kebutuhan per Cabang"] = [("Kebutuhan per bulan per Cabang (Jumlah Realisasi, dibagi menurut porsi N bulan terakhir)", kebutuhan_cab)]
    ex["Harga per Unit"] = [("Harga per Unit per bulan dan perubahannya", harga)]
    ex["Pemakaian"] = [("Pemakaian (Jumlah Realisasi) kelompok AWAL dan AKHIR", pakai)]
    if proy_jml is not None:
        ex["Proyeksi jumlah"] = [
            (f"Ringkasan Jumlah Realisasi total bulanan (metode: {proy_jml['metode']})", proy_jml["ringkas"].reset_index()),
            ("Jumlah Realisasi per Nama Barang dan Unit: aktual bulan dasar dan proyeksi", proy_jml["by_barang"]),
            ("Jumlah Realisasi per Cabang: aktual bulan dasar dan proyeksi", proy_jml["by_cabang"]),
            ("Jumlah Realisasi per Cabang × Nama Barang dan Unit: aktual dan proyeksi", proy_jml["pivot"]),
        ]
    ex["Cara baca pengadaan"] = [("Rumus dan arti kolom", CARA_BACA)]
    return ex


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
    ex("Data bersih", "Data bersih (Bulan = tanggal 1 tiap bulan; Total Price (angka) = Total Price sebagai angka)", data_bersih_tabel(R))
    return EX


def build_excel(R, gambar=None, extra=None):
    """gambar: {nama sheet: [(judul, path png), ...]} (opsional; dipakai notebook)."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    EX = susun_excel_items(R)
    if extra:
        EX = {**extra, **EX}
    gambar = gambar or {}

    def fmt_kolom(nama, sheet=""):
        n = str(nama)
        if sheet.startswith("Proyeksi jumlah"):
            return "0.0" if n.startswith("Porsi") else "#,##0.0"
        if n.startswith(("Porsi", "% dari", "MAPE", "% baris")): return "0.0"
        if "Jumlah Realisasi per bulan" in n or "%" in n or any(k in n for k in ("Kebutuhan", "Stok", "Titik", "Target", "cukup", "Rata-rata per bulan")): return "#,##0.0"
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
