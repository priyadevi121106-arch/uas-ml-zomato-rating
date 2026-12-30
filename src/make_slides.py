from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
OUT_PPTX = BASE_DIR / "presentation" / "Presentasi_UAS_PM_2413231030.pptx"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

NAVY = RGBColor(15, 23, 42)
TEAL = RGBColor(13, 148, 136)
SLATE = RGBColor(51, 65, 85)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)

def add_header(slide, title_text, subtitle_text, slide_num):
    # Top accent bar
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.7), Inches(0.35), Inches(11.2), Inches(0.7))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY

    # Subtitle
    sb = slide.shapes.add_textbox(Inches(0.7), Inches(0.95), Inches(11.2), Inches(0.4))
    stf = sb.text_frame
    sp = stf.paragraphs[0]
    sp.text = subtitle_text
    sp.font.size = Pt(14)
    sp.font.color.rgb = TEAL

    # Slide number
    nb = slide.shapes.add_textbox(Inches(12.0), Inches(0.4), Inches(0.7), Inches(0.4))
    ntf = nb.text_frame
    np_ = ntf.paragraphs[0]
    np_.text = f"{slide_num}/5"
    np_.alignment = PP_ALIGN.RIGHT
    np_.font.size = Pt(14)
    np_.font.bold = True
    np_.font.color.rgb = SLATE

def add_bullets(slide, items, left=0.7, top=1.65, width=11.8, height=5.2, font_size=19):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, desc) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(18)
        r1 = p.add_run()
        r1.text = f"▪ {lead}: "
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = NAVY

        r2 = p.add_run()
        r2.text = desc
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = SLATE

# SLIDE 1: Masalah, Pengguna, Target
s1 = prs.slides.add_slide(blank_layout)
add_header(
    s1,
    "Estimasi Nilai Rating Restoran & Kafe (Random Forest)",
    "Project UAS Pembelajaran Mesin | Ni Putu Laksmi Priya Dewi Dasi (2413231030 - IF24)",
    1,
)
add_bullets(
    s1,
    [
        ("Masalah Bisnis", "Persaingan kuliner menuntut pemahaman kuantitatif atas pengaruh harga dan fasilitas terhadap kepuasan pelanggan."),
        ("Target Pengguna", "Pemilik dan pengelola restoran/kafe dalam merancang strategi layanan dan penetapan harga."),
        ("Target Prediksi", "Estimasi nilai rating kontinu (skala 1.0 - 5.0) menggunakan pendekatan Supervised Learning (Regresi)."),
        ("Fitur Masukan", "Avg cost (2 orang), jumlah ulasan, ketersediaan online order, dan layanan table booking."),
    ],
)

# SLIDE 2: Dataset, Perbaikan Preprocessing, Split
s2 = prs.slides.add_slide(blank_layout)
add_header(
    s2,
    "Dataset & Perbaikan Pipeline Preprocessing",
    "Evaluasi dan penyempurnaan dari tahap UTS untuk mencegah kebocoran data",
    2,
)
add_bullets(
    s2,
    [
        ("Sumber Dataset", "Zomato Restaurants Data (Kaggle): 7.105 baris awal, 4 fitur operasional, 1 target rating."),
        ("Perbaikan 1 (Drop Target Kosong)", "Menghapus 68 baris tanpa nilai rating (tersisa 7.037 baris) agar evaluasi tidak bias ke label imputasi."),
        ("Perbaikan 2 (Anti Data Leakage)", "Split data dilakukan di awal; SimpleImputer, OrdinalEncoder, dan StandardScaler hanya di-fit pada train."),
        ("Pembagian Data (80:20)", "5.629 baris Data Latih (Train) dan 1.408 baris Data Uji (Test) dengan random_state = 42."),
    ],
)

# SLIDE 3: Algoritma, Training, Parameter
s3 = prs.slides.add_slide(blank_layout)
add_header(
    s3,
    "Arsitektur Model & Proses Training",
    "Penyetelan hyperparameter menggunakan 5-Fold Cross-Validation pada data latih",
    3,
)
add_bullets(
    s3,
    [
        ("Algoritma Utama", "Random Forest Regressor (ensemble decision trees yang tangguh terhadap hubungan non-linear & outlier)."),
        ("Model Pembanding", "HistGradientBoostingRegressor diuji pada split dan metrik evaluasi yang sama sebagai pembanding."),
        ("Validasi Silang", "GridSearchCV (5-fold CV) pada data latih untuk optimasi metrik MAE tanpa menyentuh data uji."),
        ("Parameter Terbaik", "n_estimators = 100, max_depth = 10, min_samples_split = 5 (seluruh pipeline disimpan ke .joblib)."),
    ],
    width=7.2,
    font_size=17,
)
fi_img = ARTIFACTS_DIR / "feature_importance.png"
if fi_img.exists():
    s3.shapes.add_picture(str(fi_img), Inches(8.0), Inches(1.85), width=Inches(4.9))

# SLIDE 4: Hasil Evaluasi & 3 Contoh Prediksi
s4 = prs.slides.add_slide(blank_layout)
add_header(
    s4,
    "Hasil Evaluasi Model & Contoh Prediksi",
    "Pengujian pada 1.408 data uji dengan MAE sebagai metrik utama",
    4,
)
add_bullets(
    s4,
    [
        ("Metrik Utama (MAE = 0.2360)", "Rata-rata meleset ±0.24 poin pada skala 1-5; RMSE = 0.3354 dan R2 Score = 0.4563."),
        ("Sampel 1 (Akurat)", "Cost 400 | 9 ulasan | No/No -> Aktual: 3.30 | Prediksi: 3.300 (Error: 0.000)."),
        ("Sampel 2 (Tipikal)", "Cost 500 | 11 ulasan | No/No -> Aktual: 3.50 | Prediksi: 3.334 (Error: 0.166)."),
        ("Sampel 3 (Error Ekstrem)", "Cost 1200 | 224 ulasan | No/No -> Aktual: 1.80 | Prediksi: 4.128 (Error: 2.328)."),
    ],
    width=7.2,
    font_size=16,
)
sc_img = ARTIFACTS_DIR / "actual_vs_predicted.png"
if sc_img.exists():
    s4.shapes.add_picture(str(sc_img), Inches(8.1), Inches(1.75), width=Inches(4.7))

# SLIDE 5: Analisis Kesalahan, Keterbatasan, Kesimpulan
s5 = prs.slides.add_slide(blank_layout)
add_header(
    s5,
    "Analisis Kesalahan, Keterbatasan & Kesimpulan",
    "Evaluasi kritis dan arah pengembangan model ke depan",
    5,
)
add_bullets(
    s5,
    [
        ("Penyebab Error Ekstrem", "Model mengasumsikan biaya tinggi dan ulasan banyak identik dengan rating tinggi (kasus sampel 3)."),
        ("Keterbatasan Dataset", "Belum mencakup kualitas rasa makanan, kebersihan, kecepatan staf, dan analisis sentimen ulasan."),
        ("Kesimpulan Utama", "Pipeline Random Forest stabil (MAE 0.236) dan siap dipakai memprediksi profil kafe baru."),
        ("Saran Pengembangan", "Menambahkan fitur kategori masakan (cuisines), lokasi area, dan ekstraksi teks ulasan (NLP)."),
    ],
)

OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT_PPTX)
print(f"Slide presentasi berhasil dibuat di: {OUT_PPTX}")
