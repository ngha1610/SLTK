# %% [markdown]
# # BÁO CÁO CUỐI KỲ MI3031 - SUY LUẬN THỐNG KÊ - NHÓM 8
# Phân tích dữ liệu giá nhà ở Đài Bắc (Real Estate Valuation Data Set, UCI).
#
# Code chia thành các ô (# %%) theo đúng thứ tự các mục trong báo cáo:
#   1   Giới thiệu            : 1.1.1 Làm sạch, 1.1.2 Thống kê mô tả
#   2   Ước lượng tham số     : 2.2.1 Ước lượng điểm, 2.2.2 Khoảng tin cậy
#   3   Kiểm định giả thuyết  : 3.1.1 Kiểm định kỳ vọng, 3.2 Kiểm tra tính chuẩn của giá nhà
#   4   Tương quan và hồi quy : 4.2 Tương quan, 4.3 Hồi quy đơn, 4.4 Phân tích phần dư,
#                               4.5.1 Hồi quy bội 6 biến, 4.5.2 Kiểm định riêng cho X1,
#                               4.5.3 PCA và hồi quy theo 4 PC
#
# Chạy cả file:  python phan_tich_gia_nha.py hoặc chạy từng ô trong VS Code / Spyder / Jupyter.

# %% =========================================================================
# 0. THƯ VIỆN, CẤU HÌNH VÀ CÁC HÀM DÙNG CHUNG
# ============================================================================
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

try:
    THU_MUC = os.path.dirname(os.path.abspath(__file__))
except NameError:                      # khi chạy trong Jupyter
    THU_MUC = os.getcwd()
FILE_CSV = os.path.join(THU_MUC, "..", "du_lieu", "real_estate_valuation.csv")
URL_CSV = ("https://raw.githubusercontent.com/ngha1610/SLTK/refs/heads/main/"
           "Real%20estate%20valuation%20data%20set.csv")
ALPHA = 0.05

TEN = {
    "X1": "X1 transaction date",
    "X2": "X2 house age",
    "X3": "X3 distance to the nearest MRT station",
    "X4": "X4 number of convenience stores",
    "X5": "X5 latitude",
    "X6": "X6 longitude",
    "Y": "Y house price of unit area",
}
BIEN_X = ["X1", "X2", "X3", "X4", "X5", "X6"]

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
MAU, MAU2 = "#2a6f97", "#c8553d"


def hien_hinh():
    """Căn chỉnh và hiện hình vừa vẽ."""
    plt.tight_layout()
    plt.show()


def tieu_de(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


def kiem_dinh_chuan_chi2(x, rong=5, alpha=ALPHA):
    """Kiểm định phi tham số chi2 (mục 3.1.2): H0: X ~ N(mu, sigma^2).
    Chia lớp độ rộng `rong`, lớp đầu/cuối mở rộng về -inf/+inf, gộp lớp hai đầu tới khi nPi >= 5.
    chi2 = sum (ni - nPi)^2 / nPi ~ chi2(k - r - 1), r = 2 (mu, sigma ước lượng bởi x_tb, s)."""
    x = np.asarray(x, float)
    n, tb, s = len(x), x.mean(), x.std(ddof=1)
    b = list(np.arange(np.floor(x.min() / rong) * rong, np.ceil(x.max() / rong) * rong + rong, rong))

    def np_lop(bb):
        cdf = stats.norm.cdf(np.array(bb), tb, s)
        cdf[0], cdf[-1] = 0, 1
        return n * np.diff(cdf)

    while len(b) > 3 and np_lop(b)[0] < 5:      # gộp lớp đầu
        b.pop(1)
    while len(b) > 3 and np_lop(b)[-1] < 5:     # gộp lớp cuối
        b.pop(-2)
    canh = np.r_[-np.inf, b[1:-1], np.inf]
    ni = np.histogram(x, canh)[0]
    Pi = np.diff(stats.norm.cdf(canh, tb, s))
    nPi = n * Pi
    chi2 = float(np.sum((ni - nPi) ** 2 / nPi))
    k = len(ni)
    tdl = stats.chi2.ppf(1 - alpha, k - 3)
    bang = pd.DataFrame({"a_i": canh[:-1], "a_i+1": canh[1:], "ni": ni, "Pi": Pi.round(4),
                         "nPi": nPi.round(2), "ni-nPi": (ni - nPi).round(2),
                         "(ni-nPi)^2/nPi": ((ni - nPi) ** 2 / nPi).round(2)})
    return {"tb": tb, "s": s, "bang": bang, "chi2": chi2, "k": k, "bac": k - 3,
            "tdl": tdl, "bac_bo": chi2 > tdl}


def hoi_quy_don(x, y, alpha=ALPHA):
    """Hồi quy tuyến tính đơn theo công thức mục 4.1.1."""
    n = len(x)
    Sx, Sy, Sxy_, Sxx_, Syy_ = x.sum(), y.sum(), (x * y).sum(), (x * x).sum(), (y * y).sum()
    xb, yb = Sx / n, Sy / n
    Sxx = Sxx_ - Sx ** 2 / n
    Sxy = Sxy_ - Sx * Sy / n
    SST = Syy_ - Sy ** 2 / n
    b1 = Sxy / Sxx                                 # (4.1)
    b0 = yb - b1 * xb
    SSR = b1 * Sxy
    SSE = SST - SSR
    s2 = SSE / (n - 2)                             # (4.2)
    q0 = 1 / n + xb ** 2 / Sxx                     # số trong ngoặc vuông của KTC cho beta0
    se1, se0 = np.sqrt(s2 / Sxx), np.sqrt(s2 * q0)
    tc = stats.t.ppf(1 - alpha / 2, n - 2)
    return {"n": n, "Sx": Sx, "Sy": Sy, "Sxy_": Sxy_, "Sxx_": Sxx_, "Syy_": Syy_,
            "xb": xb, "yb": yb, "Sxx": Sxx, "Sxy": Sxy, "SST": SST,
            "b0": b0, "b1": b1, "SSR": SSR, "SSE": SSE, "s2": s2, "s": np.sqrt(s2),
            "se1": se1, "se0": se0, "q0": q0, "tc": tc, "fc": stats.f.ppf(1 - alpha, 1, n - 2),
            "t1": b1 / se1, "t0": b0 / se0, "f0": SSR / (SSE / (n - 2)),
            "ktc1": (b1 - tc * se1, b1 + tc * se1), "ktc0": (b0 - tc * se0, b0 + tc * se0),
            "R2": SSR / SST, "e": y - (b0 + b1 * x)}


def hoi_quy_boi(X, y, alpha=ALPHA):
    """Hồi quy bội dạng ma trận (mục 4.1.3): beta = (X^T X)^(-1) X^T y, s^2 = SSE/(n-p),
    se(beta_j) = sqrt(s^2 * Cjj), F0 = (SSR/k)/(SSE/(n-p)), T0 = beta_j / se(beta_j)."""
    n, p = X.shape
    k = p - 1
    XtX, Xty = X.T @ X, X.T @ y
    C = np.linalg.inv(XtX)
    b = C @ Xty
    e = y - X @ b
    # SSE = e^T e (về lý thuyết bằng y^T y - beta^T X^T y; tính trực tiếp từ phần dư
    # để tránh sai số làm tròn khi trừ hai số rất lớn)
    SSE = float(e @ e)
    SST = float(((y - y.mean()) ** 2).sum())
    SSR = SST - SSE
    s2 = SSE / (n - p)
    se = np.sqrt(s2 * np.diag(C))
    return {"n": n, "p": p, "k": k, "XtX": XtX, "Xty": Xty, "C": C, "hang": np.linalg.matrix_rank(X),
            "b": b, "e": e, "yh": X @ b, "SSE": SSE, "SST": SST, "SSR": SSR, "s2": s2, "s": np.sqrt(s2),
            "se": se, "t": b / se, "tc": stats.t.ppf(1 - alpha / 2, n - p),
            "F": (SSR / k) / s2, "fc": stats.f.ppf(1 - alpha, k, n - p),
            "R2": SSR / SST, "R2adj": 1 - (SSE / (n - p)) / (SST / (n - 1))}


def ket_luan(bac_bo):
    return "Bác bỏ H0" if bac_bo else "Chưa có cơ sở bác bỏ H0"


# %% =========================================================================
# 1.1 BỘ DỮ LIỆU: đọc file
# ============================================================================
if os.path.exists(FILE_CSV):
    df = pd.read_csv(FILE_CSV)
else:                                  # không có file đi kèm thì đọc từ GitHub của nhóm
    df = pd.read_csv(URL_CSV)
df = df.rename(columns={v: k for k, v in TEN.items()})[BIEN_X + ["Y"]]
y = df.Y.to_numpy(float)
n = len(y)
print("Kích thước dữ liệu:", df.shape)

# %% =========================================================================
# 1.1.1 LÀM SẠCH
# ============================================================================
tieu_de("1.1.1 LÀM SẠCH")
print("Giá trị thiếu:", int(df.isna().sum().sum()))
print("Dòng trùng lặp:", int(df.duplicated().sum()))
print("Hợp lệ (tuổi nhà >= 0, số cửa hàng nguyên trong [0;10], giá > 0):",
      bool((df.X2 >= 0).all() and df.X4.between(0, 10).all()
           and (df.X4 == df.X4.round()).all() and (df.Y > 0).all()))
print("Số giá trị ngoại lai theo quy tắc 1,5*IQR:")
for c in df.columns:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    so = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    print(f"  {c}: {so}")
print("Giá lớn nhất:", df.Y.max(), "-> giữ nguyên n =", n, "quan sát")

# %% =========================================================================
# 1.1.2 THỐNG KÊ MÔ TẢ  (Hình 1.1)
# ============================================================================
tieu_de("1.1.2 THỐNG KÊ MÔ TẢ")
mo_ta = pd.DataFrame({"x_tb": df.mean(), "s": df.std(ddof=1), "min": df.min(),
                      "trung_vi": df.median(), "max": df.max()})
print(mo_ta.round(4))

fig, ax = plt.subplots(2, 4, figsize=(12, 5.4))
for a, c in zip(ax.ravel(), BIEN_X + ["Y"]):
    a.hist(df[c], bins=20, color=MAU, edgecolor="white")
    a.set_title(TEN[c], fontsize=8.5)
ax.ravel()[-1].axis("off")
hien_hinh()

# %% =========================================================================
# 2.2.1 ƯỚC LƯỢNG ĐIỂM CHO KỲ VỌNG CỦA GIÁ NHÀ
#       (phương pháp mô men và hợp lý cực đại cùng cho mu_hat = y_tb)
# ============================================================================
tieu_de("2.2.1 ƯỚC LƯỢNG ĐIỂM")
sum_y, sum_y2 = y.sum(), (y ** 2).sum()
M1, M2 = sum_y / n, sum_y2 / n                     # mô men mẫu bậc 1, bậc 2
mu_mm = M1                                         # phương pháp mô men
# hợp lý cực đại: kiểm tra lại bằng tối ưu số hàm -ln L
from scipy.optimize import minimize
r = minimize(lambda t: -np.sum(stats.norm.logpdf(y, t[0], np.exp(t[1]))), [30, 2.0])
mu_mle = r.x[0]
print(f"sum y = {sum_y:.4f}; sum y^2 = {sum_y2:.4f}")
print(f"Mô men: mu_hat = {mu_mm:.4f};  Hợp lý cực đại (tối ưu số): mu_hat = {mu_mle:.4f}")

# %% =========================================================================
# 2.2.2 KHOẢNG TIN CẬY CHO KỲ VỌNG (n lớn, sigma chưa biết)
# ============================================================================
tieu_de("2.2.2 KHOẢNG TIN CẬY")
y_tb, s_y = y.mean(), y.std(ddof=1)
se_y = s_y / np.sqrt(n)
z2, z1 = stats.norm.ppf(1 - ALPHA / 2), stats.norm.ppf(1 - ALPHA)
eps = z2 * se_y
print(f"y_tb = {y_tb:.4f}; s = {s_y:.4f}; s/sqrt(n) = {se_y:.4f}; sai số eps = {eps:.4f}")
print(f"a. KTC đối xứng 95%: ({y_tb - eps:.4f}; {y_tb + eps:.4f})")
print(f"b. KTC một phía: mu > {y_tb - z1 * se_y:.4f};  mu < {y_tb + z1 * se_y:.4f}")

# %% =========================================================================
# 3.1.1 KIỂM ĐỊNH GIẢ THUYẾT VỀ KỲ VỌNG: H0: mu = 40, H1: mu != 40
# ============================================================================
tieu_de("3.1.1 KIỂM ĐỊNH KỲ VỌNG")
mu0 = 40
z0 = (y_tb - mu0) / se_y
print(f"z0 = ({y_tb:.4f} - {mu0}) / {se_y:.4f} = {z0:.4f}")
print(f"W_alpha = (-inf; -{z2:.2f}) U ({z2:.2f}; +inf) -> {ket_luan(abs(z0) > z2)}")

# %% =========================================================================
# 3.2 KIỂM TRA TÍNH CHUẨN CỦA GIÁ NHÀ (chi2, lớp độ rộng 5)  (Hình 3.1)
# ============================================================================
tieu_de("3.2 KIỂM TRA TÍNH CHUẨN CỦA GIÁ NHÀ")
cY = kiem_dinh_chuan_chi2(y, 5)
print(cY["bang"].to_string(index=False))
print(f"k = {cY['k']}; chi2_0 = {cY['chi2']:.2f}; W = ({cY['tdl']:.3f}; +inf) -> {ket_luan(cY['bac_bo'])}")

fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.hist(y, bins=np.arange(5, 125, 5), color=MAU, edgecolor="white", density=True, label="Tần suất / độ rộng")
xx = np.linspace(0, 120, 300)
ax.plot(xx, stats.norm.pdf(xx, cY["tb"], cY["s"]), color=MAU2, lw=2, label="Mật độ chuẩn ước lượng")
ax.set_xlabel("Y (10 000 NT$/ping)")
ax.legend(frameon=False)
hien_hinh()

# %% =========================================================================
# 4.2 TƯƠNG QUAN GIỮA CÁC BIẾN  (Hình 4.1, Bảng 4.1)
# ============================================================================
tieu_de("4.2 TƯƠNG QUAN GIỮA CÁC BIẾN")
ma_tran = df.corr()
print(ma_tran.round(2))


def muc_tuong_quan(r):
    """Quy ước của nhóm: |r| >= 0,3 là có quan hệ tuyến tính, |r| >= 0,7 là quan hệ mạnh."""
    a = abs(r)
    if a < 0.1:
        return "Không đáng kể"
    if a < 0.3:
        return "Yếu"
    if a < 0.7:
        return "Có quan hệ tuyến tính"
    return "Quan hệ tuyến tính mạnh"


tc_r = stats.t.ppf(1 - ALPHA / 2, n - 2)
dong = []
for c in BIEN_X:
    r = ma_tran.loc[c, "Y"]
    t0 = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)          # H0: rho = 0
    u = np.arctanh(r)                                      # KTC cho rho qua U = (1/2) ln((1+R)/(1-R))
    dong.append({"Biến": c, "r": round(r, 4), "Mức": muc_tuong_quan(r), "t0": round(t0, 4),
                 "H0: rho=0": "Bác bỏ" if abs(t0) > tc_r else "Chưa bác bỏ",
                 "KTC 95%": (round(np.tanh(u - z2 / np.sqrt(n - 3)), 4), round(np.tanh(u + z2 / np.sqrt(n - 3)), 4))})
print(f"t_0,025;{n - 2} = {tc_r:.4f}")
print(pd.DataFrame(dong).to_string(index=False))

M = ma_tran.to_numpy()
fig, ax = plt.subplots(figsize=(5.6, 4.6))
im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(7), BIEN_X + ["Y"])
ax.set_yticks(range(7), BIEN_X + ["Y"])
for i in range(7):
    for j in range(7):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(M[i, j]) > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.8)
hien_hinh()

# %% =========================================================================
# 4.3 HỒI QUY ĐƠN: bảng tóm tắt sáu mô hình (Bảng 4.2)
# ============================================================================
tieu_de("4.3 HỒI QUY ĐƠN - TÓM TẮT 6 MÔ HÌNH")
DON = {c: hoi_quy_don(df[c].to_numpy(float), y) for c in BIEN_X}
print(f"t_0,025;412 = {DON['X1']['tc']:.4f};  f_0,05;1;412 = {DON['X1']['fc']:.4f}")
print(pd.DataFrame([{"Biến": c, "b0": round(m["b0"], 4), "b1": round(m["b1"], 6), "t0": round(m["t1"], 4),
                     "f0": round(m["f0"], 4), "R2": round(m["R2"], 4)} for c, m in DON.items()]).to_string(index=False))


def in_mo_hinh_don(c):
    """In toàn bộ các bước của mục 4.3.x cho mô hình Y theo biến c và vẽ biểu đồ phân tán."""
    m = DON[c]
    tieu_de(f"4.3 HỒI QUY ĐƠN: Y THEO {c} ({TEN[c]})")
    print("a) Ước lượng beta0, beta1 bằng bình phương nhỏ nhất")
    print(f"   sum x = {m['Sx']:.4f}; sum y = {m['Sy']:.4f}; sum xy = {m['Sxy_']:.4f}; "
          f"sum x^2 = {m['Sxx_']:.4f}; sum y^2 = {m['Syy_']:.4f}")
    print(f"   x_tb = {m['xb']:.4f}; y_tb = {m['yb']:.4f}; Sxx = {m['Sxx']:.4f}; Sxy = {m['Sxy']:.4f}")
    print(f"   b1 = {m['b1']:.6f}; b0 = {m['b0']:.4f}  ->  y_hat = {m['b0']:.4f} + ({m['b1']:.6f}) x")
    print("b) Ước lượng sigma^2")
    print(f"   SST = {m['SST']:.4f}; SSE = {m['SSE']:.4f}; s^2 = {m['s2']:.4f}; s = {m['s']:.4f}")
    print("c) Kiểm định ý nghĩa của hồi quy")
    print(f"   T-test beta1: t0 = {m['t1']:.4f}, W = |t| > {m['tc']:.4f} -> {ket_luan(abs(m['t1']) > m['tc'])}")
    print(f"   T-test beta0: t0 = {m['t0']:.4f} -> {ket_luan(abs(m['t0']) > m['tc'])}")
    print(f"   ANOVA: SSR = {m['SSR']:.4f}; SSE = {m['SSE']:.4f}; f0 = {m['f0']:.4f}, "
          f"W = ({m['fc']:.4f}; +inf) -> {ket_luan(m['f0'] > m['fc'])}")
    print(f"   KTC 95% beta1: ({m['ktc1'][0]:.6f}; {m['ktc1'][1]:.6f})")
    print(f"   KTC 95% beta0: [1/n + x_tb^2/Sxx] = {m['q0']:.6f} -> ({m['ktc0'][0]:.4f}; {m['ktc0'][1]:.4f})")
    print(f"d) Hệ số xác định R^2 = {m['R2']:.4f}")

    x = df[c].to_numpy(float)
    fig, a = plt.subplots(figsize=(6, 3.4))
    a.scatter(x, y, s=10, alpha=0.6, color=MAU)
    xx = np.linspace(x.min(), x.max(), 100)
    a.plot(xx, m["b0"] + m["b1"] * xx, color=MAU2, lw=2)
    a.set_xlabel(TEN[c])
    a.set_ylabel("Y")
    hien_hinh()


# %% =========================================================================
# 4.3.1 GIÁ NHÀ THEO THỜI ĐIỂM GIAO DỊCH (X1)  (Hình 4.2)
# ============================================================================
in_mo_hinh_don("X1")

# %% =========================================================================
# 4.3.2 GIÁ NHÀ THEO TUỔI NHÀ (X2)  (Hình 4.3)
# ============================================================================
in_mo_hinh_don("X2")

# %% =========================================================================
# 4.3.3 GIÁ NHÀ THEO KHOẢNG CÁCH TỚI GA GẦN NHẤT (X3)  (Hình 4.4)
# ============================================================================
in_mo_hinh_don("X3")

# %% =========================================================================
# 4.4 PHÂN TÍCH PHẦN DƯ của 3 mô hình đơn  (Bảng 4.6, Hình 4.5)
# ============================================================================
tieu_de("4.4 PHÂN TÍCH PHẦN DƯ")
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for a, c in zip(ax, ["X1", "X2", "X3"]):
    m = DON[c]
    ce = kiem_dinh_chuan_chi2(m["e"], 5)
    print(f"Y theo {c}: tổng phần dư = {m['e'].sum():.2e}; k = {ce['k']}; bậc tự do = {ce['bac']}; "
          f"chi2_0 = {ce['chi2']:.2f}; chi2_0,05 = {ce['tdl']:.3f} -> {ket_luan(ce['bac_bo'])}")
    a.scatter(y - m["e"], m["e"], s=9, alpha=0.6, color=MAU)
    a.axhline(0, color=MAU2, lw=1)
    a.set_xlabel(r"$\hat y$ (mô hình theo " + c + ")")
    a.set_ylabel("Phần dư e")
hien_hinh()

# %% =========================================================================
# 4.5.1 HỒI QUY BỘI THEO CẢ 6 BIẾN  (Bảng 4.7, Hình 4.6)
# ============================================================================
tieu_de("4.5.1 HỒI QUY BỘI THEO CẢ 6 BIẾN")
X = np.column_stack([np.ones(n), df[BIEN_X].to_numpy(float)])
B = hoi_quy_boi(X, y)
with np.printoptions(precision=2, suppress=True, linewidth=160):
    print("X^T X =\n", B["XtX"])
    print("X^T y =", B["Xty"])
with np.printoptions(precision=6, suppress=True):
    print("beta_hat =", B["b"])
print(f"Hạng của X = {B['hang']} = p -> (X^T X)^(-1) tồn tại")
print(f"SSE = {B['SSE']:.4f}; s^2 = {B['s2']:.4f}; s = {B['s']:.4f}")
print(f"ANOVA: SSR = {B['SSR']:.4f}; SSE = {B['SSE']:.4f}; SST = {B['SST']:.4f}; "
      f"f0 = {B['F']:.4f}; W = ({B['fc']:.4f}; +inf) -> {ket_luan(B['F'] > B['fc'])}")
print(f"R^2 = {B['R2']:.4f}; R^2_adj = {B['R2adj']:.4f}")
cB = kiem_dinh_chuan_chi2(B["e"], 5)
print(f"Tính chuẩn của phần dư: k = {cB['k']}; chi2_0 = {cB['chi2']:.2f}; "
      f"chi2_0,05({cB['bac']}) = {cB['tdl']:.3f} -> {ket_luan(cB['bac_bo'])}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].scatter(B["yh"], B["e"], s=9, alpha=0.6, color=MAU)
ax[0].axhline(0, color=MAU2)
ax[0].set_xlabel(r"Giá trị phù hợp $\hat y$")
ax[0].set_ylabel("Phần dư e")
ax[1].hist(B["e"], bins=30, color=MAU, edgecolor="white", density=True)
xx = np.linspace(B["e"].min(), B["e"].max(), 200)
ax[1].plot(xx, stats.norm.pdf(xx, 0, B["e"].std(ddof=1)), color=MAU2, lw=2)
ax[1].set_xlabel("Phần dư e")
hien_hinh()

# %% =========================================================================
# 4.5.2 KIỂM ĐỊNH HỒI QUY RIÊNG CHO THỜI ĐIỂM GIAO DỊCH (X1)  (Bảng 4.8)
# ============================================================================
tieu_de("4.5.2 KIỂM ĐỊNH HỒI QUY RIÊNG")
C11 = B["C"][1, 1]
print(f"beta1 = {B['b'][1]:.6f}; s^2 = {B['s2']:.4f}; C11 = {C11:.4e}; "
      f"se(beta1) = {B['se'][1]:.6f}; t0 = {B['t'][1]:.4f}")
print(f"W = |t| > {B['tc']:.4f} -> {ket_luan(abs(B['t'][1]) > B['tc'])}")
print(f"KTC 95% beta1: ({B['b'][1] - B['tc'] * B['se'][1]:.4f}; {B['b'][1] + B['tc'] * B['se'][1]:.4f})")
print(f"So sánh: se(beta1) trong mô hình đơn = sqrt({DON['X1']['s2']:.4f}/{DON['X1']['Sxx']:.4f}) "
      f"= {DON['X1']['se1']:.4f}; trong mô hình bội = {B['se'][1]:.4f}")
print("\nCác hệ số còn lại:")
print(pd.DataFrame({"Hệ số": [f"beta{j}" for j in range(7)], "beta_hat": B["b"].round(6),
                    "Cjj": [f"{v:.4e}" for v in np.diag(B["C"])], "se": B["se"].round(6),
                    "t0": B["t"].round(4),
                    "H0: beta_j=0": ["Bác bỏ" if abs(t) > B["tc"] else "Chưa bác bỏ" for t in B["t"]]}).to_string(index=False))
# mô hình bỏ X6 (beta6 không có ý nghĩa)
B5 = hoi_quy_boi(np.column_stack([np.ones(n), df[BIEN_X[:5]].to_numpy(float)]), y)
print(f"Bỏ X6: R^2_adj = {B5['R2adj']:.4f} (mô hình 6 biến: {B['R2adj']:.4f})")

# %% =========================================================================
# 4.5.3 PHÂN TÍCH THÀNH PHẦN CHÍNH (PCA)  (Bảng 4.9, 4.10, Hình 4.7)
# ============================================================================
tieu_de("4.5.3 PCA")
Xs = df[BIEN_X].to_numpy(float)
Z = (Xs - Xs.mean(0)) / Xs.std(0, ddof=1)          # chuẩn hóa Z_j = (X_j - X_tb_j) / S_j
R = np.corrcoef(Z, rowvar=False)                   # ma trận tương quan của X1..X6
lam, V = np.linalg.eigh(R)
thu_tu = lam.argsort()[::-1]                       # sắp trị riêng giảm dần
lam, V = lam[thu_tu], V[:, thu_tu]
for j in range(V.shape[1]):                        # cố định dấu: phần tử lớn nhất của mỗi véc tơ dương
    if V[np.abs(V[:, j]).argmax(), j] < 0:
        V[:, j] *= -1
ty_le = lam / lam.sum()
print(pd.DataFrame({"PC": [f"PC{j + 1}" for j in range(6)], "lambda": lam.round(4),
                    "Tỷ lệ %": (100 * ty_le).round(2), "Tích lũy %": (100 * np.cumsum(ty_le)).round(2)}).to_string(index=False))
K_PC = int(np.argmax(np.cumsum(ty_le) >= 0.8) + 1)  # số PC giữ lại: tích lũy >= 80%
print(f"Kaiser (lambda > 1): {int((lam > 1).sum())} PC;  tích lũy >= 80%: {K_PC} PC -> chọn k = {K_PC}")
print("Véc tơ riêng của", K_PC, "PC đầu tiên:")
print(pd.DataFrame(V[:, :K_PC].round(3), index=BIEN_X, columns=[f"v{j + 1}" for j in range(K_PC)]))

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(range(1, 7), ty_le * 100, color=MAU)
ax.plot(range(1, 7), np.cumsum(ty_le) * 100, "o-", color=MAU2, label="Tích lũy")
ax.axhline(80, ls="--", color="gray", lw=1)
ax.set_xlabel("Thành phần chính")
ax.set_ylabel("% phương sai")
ax.legend(frameon=False)
hien_hinh()

# %% =========================================================================
# 4.5.3 (tiếp) HỒI QUY BỘI THEO 4 PC  (Bảng 4.11, 4.12) VÀ SO SÁNH VỚI MÔ HÌNH 6 BIẾN
# ============================================================================
tieu_de("4.5.3 HỒI QUY BỘI THEO 4 PC")
PC = Z @ V[:, :K_PC]
G = hoi_quy_boi(np.column_stack([np.ones(n), PC]), y)
print("X^T X = diag(", np.round(np.diag(G["XtX"]), 2), ")  (= 414; 413*lambda_k)")
print("gamma_hat =", np.round(G["b"], 4))
print(f"SSE = {G['SSE']:.4f}; s^2 = {G['s2']:.4f}; s = {G['s']:.4f}")
print(f"ANOVA: SSR = {G['SSR']:.4f}; f0 = {G['F']:.4f}; W = ({G['fc']:.4f}; +inf) -> {ket_luan(G['F'] > G['fc'])}")
print(f"R^2 = {G['R2']:.4f}; R^2_adj = {G['R2adj']:.4f}")
# các PC không tương quan nên R^2 = tổng đóng góp của từng PC: gamma_k^2 * 413 * lambda_k / SST
dong_gop = G["b"][1:] ** 2 * np.diag(G["XtX"])[1:] / G["SST"]
print("Đóng góp vào R^2 của từng PC:", np.round(dong_gop, 4))
print(pd.DataFrame({"PC": [f"PC{j}" for j in range(1, K_PC + 1)], "gamma_hat": G["b"][1:].round(4),
                    "se": G["se"][1:].round(4), "t0": G["t"][1:].round(4),
                    "H0: gamma_k=0": ["Bác bỏ" if abs(t) > G["tc"] else "Chưa bác bỏ" for t in G["t"][1:]]}).to_string(index=False))
print(f"t_0,025;409 = {G['tc']:.4f}")

print("\nSo sánh với mô hình 6 biến gốc:")
print(pd.DataFrame({"6 biến gốc": [B["R2"], B["R2adj"], B["s"], B["F"]],
                    f"{K_PC} PC": [G["R2"], G["R2adj"], G["s"], G["F"]]},
                   index=["R^2", "R^2_adj", "s", "f0"]).round(4))