import os
import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# =========================
# KONFIGURASI
# =========================
INPUT_EXCEL = r"D:\MATHEMATIC FOR AI\Dataset_GradientBoosting_Pendidikan_50Data.xlsx"
SHEET_NAME = "DATASET_PENDIDIKAN"   # kalau beda, ganti "Sheet1"

OUTPUT_EXCEL = r"D:\MATHEMATIC FOR AI\GradientBoosting_50data_Iterasi0-5.xlsx"

FEATURES = ["jam_belajar", "kehadiran", "tugas", "motivasi"]
TARGET = "nilai_akhir"
ID_COL = "id"

# Parameter model
N_ESTIMATORS = 5
LEARNING_RATE = 0.1
MAX_DEPTH = 3
RANDOM_STATE = 42

# Preview baris di terminal (biar tidak kepanjangan)
PREVIEW_ROWS = 10  # tampilkan 10 baris pertama
# =========================
# UTIL: auto rename kalau file terkunci
# =========================
def safe_output_path(path: str) -> str:
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    k = 2
    while True:
        cand = f"{base}_v{k}{ext}"
        if not os.path.exists(cand):
            return cand
        k += 1


# =========================
# 1) LOAD DATA
# =========================
if not os.path.exists(INPUT_EXCEL):
    raise FileNotFoundError(f"File tidak ditemukan: {INPUT_EXCEL}")

df = pd.read_excel(INPUT_EXCEL, sheet_name=SHEET_NAME)

missing = [c for c in [ID_COL] + FEATURES + [TARGET] if c not in df.columns]
if missing:
    raise ValueError(f"Kolom tidak ditemukan: {missing}\nKolom tersedia: {list(df.columns)}")

df = df[[ID_COL] + FEATURES + [TARGET]].copy()
n = len(df)

X = df[FEATURES].values
y = df[TARGET].values.astype(float)
ids = df[ID_COL].values.astype(int)

print("=== CEK FILE ===")
print("File Excel:", INPUT_EXCEL)
print("Sheet     :", SHEET_NAME)
print("Ada file? :", os.path.exists(INPUT_EXCEL))
print("\n=== INFO DATASET ===")
print("Jumlah data :", n)
print("Fitur       :", FEATURES)
print("Target      :", TARGET)


# =========================
# 2) TRAIN MODEL (UNTUK SEMUA 50 DATA)
# =========================
model = GradientBoostingRegressor(
    n_estimators=N_ESTIMATORS,
    learning_rate=LEARNING_RATE,
    max_depth=MAX_DEPTH,
    random_state=RANDOM_STATE
)
model.fit(X, y)

# F0 sesuai permintaan: mean seluruh y (50 data)
F0 = float(np.mean(y))

# staged_predict: F1..F5
staged = list(model.staged_predict(X))

# delta_m = Fm - F(m-1)
deltas = []
prev = np.full(n, F0, dtype=float)
for m in range(1, N_ESTIMATORS + 1):
    Fm = np.array(staged[m - 1], dtype=float)
    delta = Fm - prev
    deltas.append(delta)
    prev = Fm


# =========================
# 3) CETAK PROSES DI TERMINAL (Iterasi 0..5)
# =========================
print("\n" + "="*60)
print("PROSES PERHITUNGAN GRADIENT BOOSTING (REGRESI) - 50 DATA")
print("="*60)

print("\n[Langkah 0] Inisialisasi model (konstanta)")
print("Rumus: F0(x) = mean(y)")
print(f"F0 = {F0:.6f}")

F_prev = np.full(n, F0, dtype=float)
res0 = y - F_prev
mse0 = mean_squared_error(y, F_prev)
rmse0 = np.sqrt(mse0)
mae0 = mean_absolute_error(y, F_prev)
r2_0 = r2_score(y, F_prev)

print("\n[Iterasi 0] Prediksi awal memakai F0")
preview = pd.DataFrame({
    "id": ids[:PREVIEW_ROWS],
    "y_true": y[:PREVIEW_ROWS],
    "F_prev(F0)": F_prev[:PREVIEW_ROWS],
    "residual(y-F)": res0[:PREVIEW_ROWS]
})
print(preview.to_string(index=False))

print("\nEvaluasi Iterasi 0:")
print(f"MSE_0  = {mse0:.6f}")
print(f"RMSE_0 = {rmse0:.6f}")
print(f"MAE_0  = {mae0:.6f}")
print(f"R2_0   = {r2_0:.6f}")

# Iterasi 1..5
for m in range(1, N_ESTIMATORS + 1):
    delta = deltas[m - 1]
    F_new = F_prev + delta
    residual = y - F_new

    mse = mean_squared_error(y, F_new)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y, F_new)
    r2 = r2_score(y, F_new)

    print("\n" + "-"*60)
    print(f"[Iterasi {m}] Update model")
    print("Rumus update: F_m(x) = F_{m-1}(x) + eta * h_m(x)")
    print("Kontribusi iterasi ini (delta) = F_m(x) - F_{m-1}(x)")

    preview_m = pd.DataFrame({
        "id": ids[:PREVIEW_ROWS],
        "y_true": y[:PREVIEW_ROWS],
        "F_prev": F_prev[:PREVIEW_ROWS],
        "delta": delta[:PREVIEW_ROWS],
        "F_new": F_new[:PREVIEW_ROWS],
        "residual": residual[:PREVIEW_ROWS],
    })
    print("\nPreview (10 baris pertama):")
    print(preview_m.to_string(index=False))

    print("\nEvaluasi iterasi ini:")
    print(f"MSE_{m}  = {mse:.6f}")
    print(f"RMSE_{m} = {rmse:.6f}")
    print(f"MAE_{m}  = {mae:.6f}")
    print(f"R2_{m}   = {r2:.6f}")

    F_prev = F_new  # update untuk iterasi berikutnya

print("\n" + "="*60)
print("HASIL AKHIR (SETELAH 5 ITERASI) - 50 DATA")
print("="*60)
print("Rumus akhir: F_5(x) = F0 + delta1 + delta2 + delta3 + delta4 + delta5")
print("(delta_m sudah termasuk efek learning_rate karena berasal dari staged_predict model)")
print("Selesai proses terminal.\n")


# =========================
# 4) BUAT WORKBOOK EXCEL (FULL RUMUS)
# =========================
wb = Workbook()
ws = wb.active
ws.title = "Dataset"

bold = Font(bold=True)
center = Alignment(horizontal="center")

# Header dataset
headers_dataset = [ID_COL] + FEATURES + [TARGET]
for col, h in enumerate(headers_dataset, 1):
    cell = ws.cell(row=1, column=col, value=h)
    cell.font = bold
    cell.alignment = center

# Data 50 baris
for i in range(n):
    r = i + 2
    ws.cell(row=r, column=1, value=int(ids[i]))
    for j, f in enumerate(FEATURES, start=2):
        ws.cell(row=r, column=j, value=float(df.iloc[i][f]))
    ws.cell(row=r, column=2 + len(FEATURES), value=float(y[i]))

def make_iter_sheet(name: str):
    wsi = wb.create_sheet(name)
    headers = ["id", "y_true", "F_prev", "delta", "F_new", "residual", "squared_error", "absolute_error"]
    for col, h in enumerate(headers, 1):
        cell = wsi.cell(row=1, column=col, value=h)
        cell.font = bold
        cell.alignment = center

    # Ringkasan kanan
    wsi["J1"] = "Ringkasan"
    wsi["J1"].font = bold
    wsi["J2"] = "Mean(y)"
    wsi["J3"] = "MSE"
    wsi["J4"] = "RMSE"
    wsi["J5"] = "MAE"
    wsi["J6"] = "R2"
    for r in range(2, 7):
        wsi[f"J{r}"].font = bold
    return wsi

# Iterasi_0
ws0 = make_iter_sheet("Iterasi_0")
ws0["L1"] = "F0"
ws0["L1"].font = bold
ws0["L2"] = F0

y_col_in_dataset = 2 + len(FEATURES)
y_letter = get_column_letter(y_col_in_dataset)

for i in range(n):
    r = i + 2
    ws0.cell(row=r, column=1, value=f"=Dataset!A{r}")
    ws0.cell(row=r, column=2, value=f"=Dataset!{y_letter}{r}")
    ws0.cell(row=r, column=3, value="=$L$2")      # F_prev = F0
    ws0.cell(row=r, column=4, value=0.0)          # delta = 0
    ws0.cell(row=r, column=5, value=f"=C{r}+D{r}")# F_new
    ws0.cell(row=r, column=6, value=f"=B{r}-E{r}")# residual
    ws0.cell(row=r, column=7, value=f"=F{r}^2")   # squared error
    ws0.cell(row=r, column=8, value=f"=ABS(F{r})")# abs error

ws0["K2"] = "=AVERAGE(B2:B51)"
ws0["K3"] = "=AVERAGE(G2:G51)"
ws0["K4"] = "=SQRT(K3)"
ws0["K5"] = "=AVERAGE(H2:H51)"
ws0["K6"] = "=1-(SUM(G2:G51)/SUMXMY2(B2:B51,K2))"

# Iterasi_1..Iterasi_5 (terhubung)
for m in range(1, N_ESTIMATORS + 1):
    wsm = make_iter_sheet(f"Iterasi_{m}")
    prev_sheet = f"Iterasi_{m-1}"

    for i in range(n):
        r = i + 2
        wsm.cell(row=r, column=1, value=f"=Iterasi_0!A{r}")
        wsm.cell(row=r, column=2, value=f"=Iterasi_0!B{r}")
        wsm.cell(row=r, column=3, value=f"='{prev_sheet}'!E{r}")         # F_prev dari sebelumnya
        wsm.cell(row=r, column=4, value=float(deltas[m - 1][i]))         # delta angka
        wsm.cell(row=r, column=5, value=f"=C{r}+D{r}")                   # F_new
        wsm.cell(row=r, column=6, value=f"=B{r}-E{r}")                   # residual
        wsm.cell(row=r, column=7, value=f"=F{r}^2")                      # squared error
        wsm.cell(row=r, column=8, value=f"=ABS(F{r})")                   # abs error

    wsm["K2"] = "=AVERAGE(B2:B51)"
    wsm["K3"] = "=AVERAGE(G2:G51)"
    wsm["K4"] = "=SQRT(K3)"
    wsm["K5"] = "=AVERAGE(H2:H51)"
    wsm["K6"] = "=1-(SUM(G2:G51)/SUMXMY2(B2:B51,K2))"

# =========================
# 5) SIMPAN (AMAN)
# =========================
final_output = safe_output_path(OUTPUT_EXCEL)

try:
    wb.save(final_output)
    print("SUKSES! File Excel dibuat:", final_output)
except PermissionError:
    # Kalau masih terkunci, paksa versi baru lagi
    final_output = safe_output_path(final_output)
    wb.save(final_output)
    print("SUKSES! File Excel dibuat (nama baru karena terkunci):", final_output)
