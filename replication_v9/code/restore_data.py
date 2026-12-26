"""Restores the factor file of Global Factor Data from the compact copy in this package.
The compact copy holds the same table with less overhead. The restored CSV file is identical to the original byte for byte, which is checked with its SHA-256.
    python code/restore_data.py        writes data/[all_countries]_[all_factors]_[monthly]_[vw_cap]_[factor].zip; about half a minute, numpy only

Data: Jensen, Kelly and Pedersen (2023), Global Factor Data, https://jkpfactors.com, file of 14 April 2026, licence CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
Change made here: the storage format. No value was altered."""
import calendar, hashlib, io, lzma, os, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DATA = os.path.join(HERE, "data"); NAME = "[all_countries]_[all_factors]_[monthly]_[vw_cap]"
COMPACT, TARGET = os.path.join(DATA, "global_factor_data_compact.npz.xz"), os.path.join(DATA, NAME + "_[factor].zip")
CSV_SHA256 = "d5e92bc956ab719b87e483f6cd24c80e34fd65b54efd8bc0d4194fa50d0951c0"


def text(v):
    """the number format of the source: positional down to 1e-5, scientific without a leading zero in the exponent below"""
    s = repr(v)
    if "e" not in s: return s
    if 1e-5 <= abs(v) < 1e-4: return np.format_float_positional(v, unique=True, trim="0")
    m, e = s.split("e"); return m + "e" + ("-" if e[0] == "-" else "") + str(abs(int(e)))


def whole(b, kind): n = np.dtype(kind).itemsize; return np.ascontiguousarray(b.reshape(n, -1).T).view(kind).ravel()


def lines():
    with lzma.open(COMPACT) as f: Z = np.load(io.BytesIO(f.read()))
    ret, months, stocks, least = whole(Z["ret"], "<f8").tolist(), np.cumsum(whole(Z["months"], "<i4")).tolist(), whole(Z["stocks"], "<u4").tolist(), whole(Z["least"], "<u4").tolist(); loc, name, sign = Z["locations"].tolist(), Z["names"].tolist(), Z["directions"].tolist(); day = {m: "%d-%02d-%02d" % (m // 12, m % 12 + 1, calendar.monthrange(m // 12, m % 12 + 1)[1]) for m in set(months)}
    yield "location,name,freq,weighting,direction,n_stocks,n_stocks_min,date,ret\n"; k = 0
    for a, b, n in zip(Z["run_location"].tolist(), Z["run_name"].tolist(), Z["run_length"].tolist()):
        head = "%s,%s,monthly,vw_cap,%d," % (loc[a], name[b], sign[b]); yield "".join("%s%d,%d,%s,%s\n" % (head, stocks[i], least[i], day[months[i]], text(ret[i])) for i in range(k, k + n)); k += n


def main():
    if os.path.exists(TARGET): print("already there:", os.path.basename(TARGET)); return
    if not os.path.exists(COMPACT): sys.exit("Put the file " + os.path.basename(TARGET) + " into data/. See data/README.md for its source.")
    h = hashlib.sha256(); part = TARGET + ".part"
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        with z.open(NAME + ".csv", "w", force_zip64=True) as f:
            for s in lines(): b = s.encode(); h.update(b); f.write(b)
    if h.hexdigest() != CSV_SHA256: os.remove(part); sys.exit("The restored file differs from the original. Nothing was written.")
    os.replace(part, TARGET); print("restored and verified:", TARGET)


if __name__ == "__main__": main()
