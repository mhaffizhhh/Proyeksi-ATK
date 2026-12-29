"""Jadwal pengajuan ATK per Cabang: kapan Cabang mengajukan lagi, barang apa yang biasanya ikut, dan kebutuhan per barang.
Dipakai oleh app.py (tab "Jadwal dan proyeksi mingguan"). Data: file pengajuan bertanggal; baris berwarna kuning = nomor pengajuan,
tanggal dan Cabang di baris-baris barang di bawahnya."""
import io
import math
import re

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

BATAS_LAMA = 2   # Cabang dianggap 'lama tidak mengajukan' kalau belum mengajukan lebih dari 2 x jarak biasanya
VERSION = "2026-12-28-a"
KOL = {"tanggal": ["tanggal"], "barang": ["nama barang"], "jumlah": ["jumlah"], "cabang": ["cabang", "pengirim"], "unit": ["unit"],
       "ekspedisi": ["ekspedisi", "ekpesidi", "ekp", "eks"], "total": ["total price", "total"]}
NOMOR_REGEX = r"^[A-Za-z0-9]+(?:-[A-Za-z0-9]+){2,}$"
UNIT_SUFIKS = ["pack", "pieces", "pcs", "rim", "roll", "box", "buah", "lembar", "set", "botol", "kg", "unit", "pak", "lusin", "dus", "kotak", "meter"]


# ------------------------------------------------------------------ baca data
def _kuning(cell):
    f = cell.fill
    if f is None or f.fill_type in (None, "none"):
        return False
    c = f.fgColor
    if c.type == "rgb" and isinstance(c.rgb, str):
        return c.rgb[-6:].upper() in ("FFFF00", "FFFF99", "FFFF66", "FFEB9C", "FFF2CC", "FFFFCC")
    if c.type == "indexed":
        return c.indexed in (13, 43, 44)
    return False


def _angka(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    t = re.sub(r"[Rr][Pp]\.?|\s", "", str(v))
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", t):
        t = t.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", t):
        t = t.replace(",", "")
    else:
        t = t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return np.nan


def nama_sheet(isi, nama):
    if str(nama).lower().endswith(".csv"):
        return []
    return load_workbook(io.BytesIO(isi), read_only=True).sheetnames


def baca_pengajuan(isi, nama="data.xlsx", sheet=0, gabung_unit=True, jumlah_mentah=False):
    """isi = bytes file. Mengembalikan DataFrame: no_pengajuan, tanggal, cabang, barang, unit, jumlah, ekspedisi, total."""
    if str(nama).lower().endswith(".csv"):
        raw = pd.read_csv(io.BytesIO(isi), header=None, dtype=object)
        rows = raw.where(raw.notna(), None).values.tolist(); warna = [[False] * raw.shape[1] for _ in rows]
    else:
        wb = load_workbook(io.BytesIO(isi), data_only=True)
        ws = wb[sheet] if isinstance(sheet, str) else wb.worksheets[sheet]
        rows, warna = [], []
        for r in ws.iter_rows():
            rows.append([c.value for c in r]); warna.append([_kuning(c) for c in r])
    cocok = lambda v, ks: isinstance(v, str) and any(k in v.lower() for k in ks)
    h = next((i for i, r in enumerate(rows) if any(cocok(v, KOL["tanggal"]) for v in r) and any(cocok(v, KOL["barang"]) for v in r)), None)
    if h is None:
        raise ValueError("Baris judul tidak ditemukan. Harus ada kolom 'Tanggal Pengajuan' dan 'Nama Barang'.")
    judul = [str(v).strip() if v is not None else "" for v in rows[h]]

    def cari(kunci):
        for k in kunci:
            for j, n in enumerate(judul):
                if k in n.lower():
                    return j
        return None
    j_t, j_b, j_q, j_c, j_u, j_e, j_p = (cari(KOL[k]) for k in ("tanggal", "barang", "jumlah", "cabang", "unit", "ekspedisi", "total"))
    if j_c is None:
        raise ValueError("Kolom Cabang (atau Pengirim) tidak ditemukan.")
    out, no, tgl, cab = [], None, None, None
    for i in range(h + 1, len(rows)):
        r = rows[i]; b = r[j_b]
        if b is None or str(b).strip() == "":
            continue
        b = str(b).strip()
        sepi = all(v is None or str(v).strip() == "" for k, v in enumerate(r) if k != j_b)
        if warna[i][j_b] or (sepi and re.match(NOMOR_REGEX, b)):
            no, tgl, cab = b, None, None
            continue
        if r[j_t] not in (None, ""):
            tgl = r[j_t]
        if r[j_c] not in (None, ""):
            cab = str(r[j_c]).strip()
        out.append({"no_pengajuan": no, "tanggal": tgl, "cabang": cab, "barang": b,
                    "unit": r[j_u] if j_u is not None else None, "jumlah": r[j_q] if j_q is not None else None,
                    "ekspedisi": r[j_e] if j_e is not None else None, "total": r[j_p] if j_p is not None else None})
    df = pd.DataFrame(out)
    if df.empty:
        raise ValueError("Tidak ada baris barang yang terbaca.")
    df["tanggal"] = pd.to_datetime(df["tanggal"], dayfirst=True, errors="coerce")
    if not jumlah_mentah:
        df["jumlah"] = pd.to_numeric(df["jumlah"], errors="coerce")
    df["total"] = df["total"].map(_angka)

    def rapikan(s):
        s = re.sub(r"\s+", " ", str(s)).strip()
        if gabung_unit:
            m = re.match(r"^(.*\S)\s*\(([^()]+)\)\s*$", s)
            if m and m.group(2).strip().lower() in UNIT_SUFIKS:
                s = m.group(1).strip()
        return s
    df["barang"] = df["barang"].map(rapikan)
    df["cabang"] = df["cabang"].astype(str).str.strip().str.title()
    df["ekspedisi"] = df["ekspedisi"].astype(object).where(df["ekspedisi"].notna(), None)
    buang = df["tanggal"].isna() | df["cabang"].isin(["None", "Nan", ""])
    catatan = f"{int(buang.sum())} baris dibuang karena tidak punya tanggal atau Cabang." if buang.any() else ""
    return df[~buang].reset_index(drop=True), {"kolom": {k: (judul[j] if j is not None else None) for k, j in
            zip(("tanggal", "barang", "jumlah", "cabang", "unit", "ekspedisi", "total"), (j_t, j_b, j_q, j_c, j_u, j_e, j_p))}, "catatan": catatan}


BULAN_ID = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]


def ke_format_bulanan(isi, nama="data.xlsx", sheet=0):
    """Ubah file pengajuan bertanggal (baris kuning) menjadi tabel datar format proyeksi bulanan:
    Bulan, Nama Barang, Unit, Jumlah Realisasi, Ekspedisi, Cabang, Total Price."""
    d, _ = baca_pengajuan(isi, nama, sheet, gabung_unit=False, jumlah_mentah=True)
    return pd.DataFrame({"Bulan": d["tanggal"].dt.month.map(lambda m: BULAN_ID[m - 1]), "Nama Barang": d["barang"], "Unit": d["unit"],
                         "Jumlah Realisasi": d["jumlah"], "Ekspedisi": d["ekspedisi"], "Cabang": d["cabang"], "Total Price": d["total"]})


# ------------------------------------------------------------------ model
def selang(t):
    t = np.sort(np.unique(t))
    return np.diff(t).astype("timedelta64[D]").astype(float)


def sim_renewal(terakhir, dist, t0, horizon_hari, rng, n_sim, edges=None):
    """Simulasi pengajuan berulang. edges = batas kotak waktu dalam hari sejak t0 (default: per 7 hari).
    Mengembalikan (jumlah pengajuan per kotak [n_sim x kotak], hari ke pengajuan pertama [n_sim])."""
    if edges is None:
        edges = np.arange(0, int(math.ceil(horizon_hari / 7)) * 7 + 1, 7)
    edges = np.asarray(edges, float); horizon_hari = edges[-1]
    N = np.zeros((n_sim, len(edges) - 1), int); pertama = np.full(n_sim, np.nan)
    sudah = (t0 - terakhir).days; lebih = dist[dist > sudah]
    for s in range(n_sim):
        t = float(-sudah); first = True
        while True:
            if first and len(lebih):
                d = rng.choice(lebih)
            elif first:
                d = sudah + rng.uniform(1, max(np.median(dist), 2))
            else:
                d = rng.choice(dist)
            t += max(d * rng.normal(1, 0.1), 1.0); first = False
            if t >= horizon_hari:
                break
            if t >= 0:
                N[s, int(np.searchsorted(edges, t, side="right") - 1)] += 1
                if np.isnan(pertama[s]):
                    pertama[s] = t
    return N, pertama


def pilih_distribusi(own, cadangan, semua):
    if len(own) >= 3:
        return own, "sendiri"
    if cadangan is not None and len(cadangan) >= 3:
        return np.concatenate([own, cadangan]), "pola barang"
    return np.concatenate([own, semua]), "pola umum"


def keyakinan(n, sumber, tinggi, sedang):
    return "tinggi" if (n >= tinggi and sumber == "sendiri") else ("sedang" if (n >= sedang and sumber == "sendiri") else "kasar")


def model_dua_tahap(dfx, t0, minggu, n_sim=500, seed=7, edges=None):
    d = dfx[dfx["tanggal"] <= t0]; rng = np.random.default_rng(seed)
    peng = d.groupby(["cabang", "no_pengajuan"], as_index=False)["tanggal"].min()
    iv = {cb: selang(g["tanggal"].values) for cb, g in peng.groupby("cabang")}
    semua = np.concatenate([v for v in iv.values() if len(v)]) if any(len(v) for v in iv.values()) else np.array([30.0])
    prior = d.groupby("barang")["no_pengajuan"].nunique() / max(peng["no_pengajuan"].nunique(), 1)
    qb = d.groupby("barang")["jumlah"].median(); P, rc, rb = {}, [], []
    for cb, g in peng.groupby("cabang"):
        dist, sumber = pilih_distribusi(iv[cb], None, semua)
        N, pert = sim_renewal(g["tanggal"].max(), dist, t0, minggu * 7, rng, n_sim, edges); ok = ~np.isnan(pert)
        n_c = g["no_pengajuan"].nunique(); dc = d[d["cabang"] == cb]
        tg = lambda q: t0 + pd.Timedelta(days=float(np.nanpercentile(pert, q))) if ok.any() else pd.NaT
        rc.append({"cabang": cb, "n_pengajuan": n_c, "terakhir": g["tanggal"].max(), "median_jarak": float(np.median(dist)), "sumber_jarak": sumber,
                   "tgl_median": tg(50), "tgl_p10": tg(10), "tgl_p90": tg(90), "peluang_di_horizon": float(ok.mean()),
                   "keyakinan": keyakinan(n_c, sumber, 8, 5),
                   "barang_per_pengajuan": float(dc.groupby("no_pengajuan")["barang"].nunique().mean()),
                   "nilai_biasa": float(dc.groupby("no_pengajuan")["total"].sum(min_count=1).median()),
                   "ekspedisi_utama": (dc["ekspedisi"].dropna().astype(str).mode().iloc[0] if dc["ekspedisi"].notna().any() else "")})
        P[(cb, "__cabang__")] = (N > 0).mean(axis=0); P[(cb, "__n__")] = N.mean(axis=0)
        for b, gb in dc.groupby("barang"):
            k = gb["no_pengajuan"].nunique(); p_ikut = (k + 2 * prior.get(b, 0.05)) / (n_c + 2)
            P[(cb, b)] = (1 - (1 - p_ikut) ** N).mean(axis=0)
            q = gb["jumlah"].median(); q = q if not np.isnan(q) else qb.get(b, np.nan)
            rb.append({"cabang": cb, "barang": b, "n_pengajuan": int(k), "persen_ikut": k / n_c, "qty": float(q) if not np.isnan(q) else np.nan,
                       "nilai": float(gb["total"].median()) if gb["total"].notna().any() else np.nan,
                       "keyakinan": keyakinan(n_c, sumber, 8, 5) if k >= 3 else "kasar"})
    return pd.DataFrame(rc), pd.DataFrame(rb), P


def model_per_pasangan(dfx, t0, minggu, n_sim=200, seed=7):
    d = dfx[dfx["tanggal"] <= t0]; rng = np.random.default_rng(seed)
    e = d.groupby(["cabang", "barang", "tanggal"], as_index=False)["jumlah"].sum()
    iv = {k: selang(g["tanggal"].values) for k, g in e.groupby(["cabang", "barang"])}
    pb = {}
    for (cb, b), v in iv.items():
        pb.setdefault(b, []).append(v)
    pb = {b: np.concatenate(v) for b, v in pb.items()}
    semua = np.concatenate(list(iv.values())) if any(len(v) for v in iv.values()) else np.array([30.0])
    P = {}
    for (cb, b), g in e.groupby(["cabang", "barang"]):
        dist, _ = pilih_distribusi(iv[(cb, b)], pb.get(b), semua)
        N, _ = sim_renewal(g["tanggal"].max(), dist, t0, minggu * 7, rng, n_sim); P[(cb, b)] = (N > 0).mean(axis=0)
    return P


def _laju(dfx, t0, minggu):
    d = dfx[dfx["tanggal"] <= t0]; awal = d["tanggal"].min(); out = {}
    for k, g in d.groupby(["cabang", "barang"]):
        r = g["tanggal"].nunique() / max((t0 - awal).days + 1, 30); out[k] = np.full(minggu, 1 - math.exp(-r * 7))
    return out


def backtest(dfx, n_titik=6, minggu=4, seed=7):
    """Brier peluang mingguan (dua tahap, per pasangan, laju rata-rata, tidak ada) dan selisih hari tanggal pengajuan Cabang."""
    t_akhir = dfx["tanggal"].max().normalize()
    titik = [t_akhir - pd.Timedelta(days=28 + 14 * i) for i in range(n_titik)][::-1]
    titik = [t for t in titik if t >= dfx["tanggal"].min() + pd.Timedelta(days=90)]
    if not titik:
        return None
    kum = {"Dua tahap": [], "Per pasangan": [], "Laju rata-rata": [], "Tidak ada": []}; Y = []; gm, gd = [], []
    for t0 in titik:
        rc, _, P2 = model_dua_tahap(dfx, t0, minggu, 200, seed); P1 = model_per_pasangan(dfx, t0, minggu, 200, seed); L = _laju(dfx, t0, minggu)
        fut = dfx[(dfx["tanggal"] > t0) & (dfx["tanggal"] <= t0 + pd.Timedelta(days=7 * minggu))]
        ef = fut.groupby(["cabang", "barang", "tanggal"]).size().reset_index()
        for k in L:
            y = np.zeros(minggu)
            for t in ef[(ef["cabang"] == k[0]) & (ef["barang"] == k[1])]["tanggal"]:
                y[min(int((t - t0).days // 7), minggu - 1)] = 1
            kum["Dua tahap"].append(P2.get(k, np.zeros(minggu))); kum["Per pasangan"].append(P1.get(k, np.zeros(minggu)))
            kum["Laju rata-rata"].append(L[k]); kum["Tidak ada"].append(np.zeros(minggu)); Y.append(y)
        ivs = {cb: selang(g["tanggal"].values) for cb, g in dfx[dfx["tanggal"] <= t0].groupby("cabang")}
        for r in rc[rc["n_pengajuan"] >= 4].itertuples():
            nx = dfx[(dfx["cabang"] == r.cabang) & (dfx["tanggal"] > t0)]["tanggal"]
            if len(nx) and not pd.isna(r.tgl_median):
                gm.append(abs((r.tgl_median - nx.min()).days))
                gd.append(abs((r.terakhir + pd.Timedelta(days=float(np.median(ivs[r.cabang]))) - nx.min()).days))
    Y = np.array(Y); rows = []
    for nm, p in kum.items():
        p = np.array(p); rows.append({"Metode": nm, "Brier": float(((p - Y) ** 2).mean()),
                                      "Pengajuan tertangkap (peluang >= 0,3) %": float(((p >= 0.3) & (Y == 1)).sum() / max(Y.sum(), 1) * 100),
                                      "Tebakan yang benar terjadi %": float(((p >= 0.3) & (Y == 1)).sum() / max((p >= 0.3).sum(), 1) * 100)})
    return {"tabel": pd.DataFrame(rows).sort_values("Brier").reset_index(drop=True), "titik": len(titik),
            "meleset_model": float(np.median(gm)) if gm else None, "meleset_dasar": float(np.median(gd)) if gd else None, "n_cabang_uji": len(gm)}


# ------------------------------------------------------------------ tabel untuk procurement
def _yakin(k):
    return "Bisa diandalkan" if k == "tinggi" else ("Cukup" if k == "sedang" else "Perkiraan kasar")


def _tgl(t):
    return "" if pd.isna(t) else t.strftime("%d/%m/%Y")


def _kunci(x):
    return re.sub(r"\s+", "", str(x)).casefold()


def kotak_minggu(periode, label_bulan):
    """Setiap bulan dibagi 4 kotak: tgl 1-7, 8-14, 15-21, 22-akhir bulan. periode = list pd.Period bulanan, label_bulan = nama bulan
    seperti di Streamlit (mis. 'Nov 2026'). Mengembalikan (t0, edges hari sejak t0, label kolom, indeks bulan tiap kotak)."""
    t0 = periode[0].start_time.normalize(); starts, lab, bln = [], [], []
    for mi, (p, lb) in enumerate(zip(periode, label_bulan)):
        a = p.start_time.normalize(); akhir = p.end_time.normalize(); mon = str(lb).split()[0]
        for k, (d1, d2) in enumerate(((1, 7), (8, 14), (15, 21), (22, akhir.day)), 1):
            starts.append(a + pd.Timedelta(days=d1 - 1)); lab.append(f"{mon} M{k} (tgl {d1}-{d2})"); bln.append(mi)
    ujung = periode[-1].end_time.normalize() + pd.Timedelta(days=1)
    edges = [(x - t0).days for x in starts] + [(ujung - t0).days]
    return t0, edges, lab, np.array(bln)


def _bagi_bulat(q, w):
    """Bagi bilangan bulat q menurut bobot w, hasilnya bilangan bulat dan jumlahnya tepat q (sisa ke pecahan terbesar)."""
    x = q * w; dasar = np.floor(x + 1e-9); sisa = int(round(q - dasar.sum()))
    if sisa > 0:
        dasar[np.argsort(-(x - dasar), kind="stable")[:sisa]] += 1
    return dasar


def susun_mingguan(df, periode, label_bulan, tabel_proyeksi, n_sim=500, seed=7):
    """df = data pengajuan (hasil baca_pengajuan). periode/label_bulan = bulan proyeksi di aplikasi (mulai bulan pertama proyeksi).
    tabel_proyeksi = {"Jumlah Realisasi": (tabel 'pivot' dari proyeksi_simulasi, True), "Pengeluaran": (..., False)}.
    Waktu (minggu ke berapa) dari jadwal pengajuan Cabang; jumlah/rupiah per bulan dari proyeksi bulanan, jadi total bulan tidak berubah."""
    t0, edges, lab, bln = kotak_minggu(periode, label_bulan)
    rc, rb, P = model_dua_tahap(df, t0, len(lab), n_sim, seed, edges=edges)
    kc = {_kunci(c): c for c in rc["cabang"]}
    # --- rencana pengajuan per Cabang
    rows = []
    lama = {r.cabang for r in rc.itertuples() if (t0 - r.terakhir).days > BATAS_LAMA * r.median_jarak}
    rc = rc.assign(_lama=rc["cabang"].isin(lama))
    for r in rc.sort_values(["_lama", "tgl_median"]).itertuples():
        isi = rb[rb["cabang"] == r.cabang].sort_values("persen_ikut", ascending=False).head(5)
        barang = "; ".join(f"{x.barang} ({x.qty:.0f})" for x in isi.itertuples() if x.persen_ikut >= 0.2) or "-"
        hari = (t0 - r.terakhir).days
        if r.cabang in lama:
            rows.append({"Cabang": r.cabang, "Pengajuan terakhir": _tgl(r.terakhir), "Jarak biasa antar pengajuan (hari)": round(r.median_jarak),
                         "Perkiraan pengajuan berikutnya": "Tidak bisa diperkirakan", "Paling awal": "", "Paling lambat": "", "Minggu": "",
                         "Catatan": f"Lama tidak mengajukan ({hari} hari sampai {t0.strftime('%d/%m/%Y')})",
                         "Barang yang biasanya ikut (jumlah biasa)": barang, "Seberapa pasti": "Perkiraan kasar"})
            continue
        k = int(np.searchsorted(edges, (r.tgl_median - t0).days, side="right") - 1) if not pd.isna(r.tgl_median) else None
        rows.append({"Cabang": r.cabang, "Pengajuan terakhir": _tgl(r.terakhir), "Jarak biasa antar pengajuan (hari)": round(r.median_jarak),
                     "Perkiraan pengajuan berikutnya": _tgl(r.tgl_median), "Paling awal": _tgl(r.tgl_p10), "Paling lambat": _tgl(r.tgl_p90),
                     "Minggu": lab[k] if k is not None and 0 <= k < len(lab) else "",
                     "Catatan": f"Per {t0.strftime('%d/%m/%Y')} sudah lewat dari jarak biasa" if hari > r.median_jarak else "",
                     "Barang yang biasanya ikut (jumlah biasa)": barang, "Seberapa pasti": _yakin(r.keyakinan)})
    rencana = pd.DataFrame(rows)
    # --- jadwal pengajuan yang dipakai: tiap Cabang punya K pengajuan per bulan (K = rata-rata hasil simulasi, dibulatkan),
    #     pengajuan ke-j ditaruh di minggu tempat jumlah kumulatif pengajuan mencapai j - 0,5.
    slot = {}
    for cb in rc["cabang"]:
        En = P[(cb, "__n__")]
        for m in range(len(label_bulan)):
            idx = np.where(bln == m)[0]; e = En[idx]; K = 0 if cb in lama else int(round(e.sum())); cum = np.cumsum(e)
            slot[(cb, m)] = [int(idx[min(np.searchsorted(cum, j - 0.5), len(idx) - 1)]) for j in range(1, K + 1)]
    kalender = pd.DataFrame({"Cabang": sorted(rc["cabang"])})
    for i, l in enumerate(lab):
        isi = []
        for cb in kalender["Cabang"]:
            n = sum(1 for x in slot[(cb, int(bln[i]))] if x == i)
            isi.append("" if cb in lama else ("Pengajuan" if n else ("Bisa juga" if P[(cb, "__cabang__")][i] >= 0.25 else "")))
        kalender[l] = isi
    pi = {(_kunci(r.cabang), _kunci(r.barang)): r.persen_ikut for r in rb.itertuples()}
    mingguan, tanpa = {}, set()
    for nama, (pv, bulat) in tabel_proyeksi.items():
        if pv is None:
            continue
        pv = pv[~pv["Cabang"].astype(str).str.startswith(("Subtotal ", "TOTAL")) & (pv["Nama Barang"].astype(str) != "")]
        tot_kol = next(c for c in pv.columns if str(c).startswith("Total proyeksi ("))
        out = []
        for r in pv.itertuples(index=False):
            d = dict(zip(pv.columns, r)); baris = {"Cabang": d["Cabang"], "Nama Barang": d["Nama Barang"], "Unit": d["Unit"]}; v = np.zeros(len(lab))
            k = kc.get(_kunci(d["Cabang"]))
            if k is None:
                tanpa.add(d["Cabang"])
            for m, lb in enumerate(label_bulan):
                q = float(d[f"{lb} (proyeksi)"]); idx = np.where(bln == m)[0]
                sl = slot[(k, m)] if k is not None else []
                if q <= 0:
                    continue
                if not sl:   # Cabang tidak punya jadwal di bulan ini: bagi rata ke minggu
                    v[idx] += _bagi_bulat(int(round(q)), np.full(len(idx), 1 / len(idx))) if bulat else q / len(idx)
                    continue
                K = len(sl); nb = int(np.clip(round(K * pi.get((_kunci(d["Cabang"]), _kunci(d["Nama Barang"])), 1.0)), 1, K))
                if bulat:
                    nb = min(nb, max(int(round(q)), 1))
                pilih = sorted({int(round(x)) for x in np.linspace(0, K - 1, nb)}) if nb < K else list(range(K))
                bagi = _bagi_bulat(int(round(q)), np.full(len(pilih), 1 / len(pilih))) if bulat else np.full(len(pilih), q / len(pilih))
                for p_, x in zip(pilih, bagi):
                    v[sl[p_]] += x
            for l, x in zip(lab, v):
                baris[l] = x
            baris[tot_kol] = float(v.sum()); out.append(baris)
        mingguan[nama] = pd.DataFrame(out)
    return {"t0": t0, "lab": lab, "bln": bln, "lama": sorted(lama), "rencana": rencana, "kalender": kalender, "mingguan": mingguan, "tanpa_jadwal": sorted(tanpa)}


def agregat(tbl, sumbu):
    """Tabel proyeksi per minggu menurut baris yang dipilih, dengan baris TOTAL. sumbu = nama pilihan seperti di tab 'Rekap aktual per bulan'."""
    kunci = {"Cabang × Nama Barang + Unit": ["Cabang", "Nama Barang", "Unit"], "Nama Barang + Unit": ["Nama Barang", "Unit"], "Cabang": ["Cabang"]}[sumbu]
    angka = [c for c in tbl.columns if c not in ("Cabang", "Nama Barang", "Unit")]
    g = tbl.groupby(kunci, as_index=False)[angka].sum()
    g = g[g[angka].sum(axis=1) > 0]
    g = g.sort_values(angka[-1], ascending=False).reset_index(drop=True)
    tot = {k: "" for k in kunci}; tot[kunci[0]] = "TOTAL"; tot.update(g[angka].sum().to_dict())
    return pd.concat([g, pd.DataFrame([tot])], ignore_index=True)


def pemeriksaan(df):
    """Tabel bantu untuk analis: dari mana angka 'berapa kali diajukan' berasal."""
    d = df.assign(bulan=df["tanggal"].dt.to_period("M").astype(str))
    pcb = d.groupby(["cabang", "no_pengajuan"], as_index=False).agg(tanggal=("tanggal", "min"), bulan=("bulan", "min"))
    per_bulan = pcb.pivot_table(index="cabang", columns="bulan", values="no_pengajuan", aggfunc="nunique", fill_value=0)
    per_bulan["Total pengajuan"] = per_bulan.sum(axis=1)
    pb = d.groupby(["cabang", "barang"]).agg(Baris=("barang", "size"), Pengajuan=("no_pengajuan", "nunique"), Bulan=("bulan", "nunique")).reset_index()
    pb = pb[(pb["Baris"] != pb["Pengajuan"]) | (pb["Pengajuan"] != pb["Bulan"])].sort_values("Pengajuan", ascending=False)
    ganda = d.groupby("no_pengajuan").agg(tgl=("tanggal", "nunique"), cab=("cabang", "nunique")).query("tgl > 1 or cab > 1")
    dobel = d.groupby(["no_pengajuan", "barang"]).size(); dobel = dobel[dobel > 1]
    return {"per_bulan": per_bulan.reset_index().rename(columns={"cabang": "Cabang"}), "selisih": pb.rename(columns={"cabang": "Cabang", "barang": "Nama Barang"}),
            "nomor_ganda": len(ganda), "barang_dobel": len(dobel), "cabang_bulan_ganda": int((per_bulan.drop(columns="Total pengajuan") >= 2).sum().sum())}


# ------------------------------------------------------------------ Excel untuk procurement
def excel_procurement(h):
    wb = Workbook(); wb.remove(wb.active); tipis = Side(style="thin", color="BBBBBB")

    def lembar(nama, tabel, judul, petunjuk, lebar):
        ws = wb.create_sheet(nama[:31]); ws.cell(1, 1, judul).font = Font(bold=True, size=14); ws.cell(2, 1, petunjuk).font = Font(italic=True, color="555555")
        for j, c in enumerate(tabel.columns, 1):
            x = ws.cell(4, j, str(c)); x.font = Font(bold=True, color="FFFFFF"); x.fill = PatternFill("solid", fgColor="2A6FDB")
            x.alignment = Alignment(wrap_text=True, vertical="center"); ws.column_dimensions[get_column_letter(j)].width = lebar[j - 1] if j - 1 < len(lebar) else 16
        for i, row in enumerate(tabel.itertuples(index=False), 5):
            tebal = str(row[0]).startswith("TOTAL")
            for j, v in enumerate(row, 1):
                if isinstance(v, (np.floating, float)):
                    v = None if np.isnan(v) else float(v)
                elif isinstance(v, np.integer):
                    v = int(v)
                x = ws.cell(i, j, v); x.alignment = Alignment(wrap_text=True, vertical="top"); x.border = Border(bottom=tipis)
                if tebal:
                    x.font = Font(bold=True)
                if isinstance(v, float):
                    x.number_format = "#,##0"
        ws.freeze_panes = "A5"
        return ws
    w1 = lembar("Rencana pengajuan", h["rencana"], "Rencana pengajuan per Cabang",
                f"Perkiraan mulai {h['t0'].strftime('%d/%m/%Y')}, dari kebiasaan jarak antar pengajuan tiap Cabang. Ini perkiraan, bukan kepastian.",
                [14, 14, 14, 16, 13, 13, 22, 24, 60, 16])
    for i in range(5, 5 + len(h["rencana"])):
        if w1.cell(i, 8).value:
            w1.cell(i, 8).fill = PatternFill("solid", fgColor="F4B084")
    w2 = lembar("Kalender", h["kalender"], "Cabang mana kemungkinan mengajukan di minggu mana",
                "Pengajuan = minggu yang dipakai untuk menaruh pengajuan Cabang. Bisa juga = tanggalnya bisa geser ke minggu ini. Kosong = kecil kemungkinannya.", [14] + [18] * len(h["lab"]))
    for i in range(5, 5 + len(h["kalender"])):
        for j in range(2, 2 + len(h["lab"])):
            v = w2.cell(i, j).value
            if v:
                w2.cell(i, j).fill = PatternFill("solid", fgColor="F4B084" if v == "Pengajuan" else "FFE699"); w2.cell(i, j).alignment = Alignment(horizontal="center")
    ket = "Total tiap bulan sama dengan proyeksi bulanan di aplikasi; di sini ditaruh di minggu pengajuan Cabang (lihat sheet Kalender)."
    for nama, tbl in h["mingguan"].items():
        lembar(f"{nama} per minggu", agregat(tbl, "Nama Barang + Unit"), f"{nama} per minggu: per Nama Barang dan Unit", ket, [38, 10] + [16] * 60)
    if "Jumlah Realisasi" in h["mingguan"]:
        lembar("Cabang x Nama Barang", agregat(h["mingguan"]["Jumlah Realisasi"], "Cabang × Nama Barang + Unit"),
               "Jumlah Realisasi per minggu: per Cabang dan Nama Barang", ket, [14, 38, 10] + [16] * 60)
    buf = io.BytesIO(); wb.save(buf)
    return buf.getvalue()
