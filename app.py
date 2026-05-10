import os
import sys
import json
import numpy as np
import tensorflow as tf
from flask import Flask, render_template_string, request, jsonify
from PIL import Image
import io
import requests

try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    import functools
    print = functools.partial(print, flush=True)

import os
from dotenv import load_dotenv


load_dotenv()


ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY") 

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# ====================================================
# AYARLAR
# ====================================================
MODEL_PATH = 'saved_models/best_mobilenetv2_plant_model.h5'

# Sabit yol yerine proje ana dizinini baz alalım
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASS_INDICES_PATH = os.path.join(BASE_DIR, 'class_indices.json')

# API Anahtarlarını sadece .env dosyasından çekiyoruz
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY") 
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

MODEL_ID = "plantdoc-0dshp/1"
ROBOFLOW_CONFIDENCE_THRESHOLD = 70

# ====================================================
# FLASK
# ====================================================
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024
os.makedirs('uploads', exist_ok=True)

# ====================================================
# MODEL DEĞİŞKENLERİ
# ====================================================
model = None
input_shape = None
CLASS_NAMES = []

def load_model_once():
    global model, input_shape, CLASS_NAMES

    if os.path.exists(CLASS_INDICES_PATH):
        with open(CLASS_INDICES_PATH, 'r', encoding='utf-8') as f:
            class_indices = json.load(f)
        CLASS_NAMES = [k for k, v in sorted(class_indices.items(), key=lambda x: x[1])]
        print(f"✅ Sınıf isimleri yüklendi: {len(CLASS_NAMES)} sınıf")
    else:
        print("⚠️ class_indices.json bulunamadı, varsayılan liste kullanılıyor.")
        CLASS_NAMES = [
            'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
            'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
            'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
            'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
            'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
            'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
            'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
            'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
            'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
            'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
            'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
            'Tomato___Spider_mites Two-spotted_spider_mite',
            'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
            'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
        ]

    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model dosyası bulunamadı: {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
        input_shape = model.input_shape[1:3]
        print(f"✅ Model yüklendi. Giriş boyutu: {input_shape}")
    except Exception as e:
        print(f"❌ Model yüklenemedi: {e}")
        raise

# ====================================================
# TÜRKÇE İSİMLER
# ====================================================
TURKISH_NAMES = {
    'Apple___Apple_scab': 'Elma - Karaleke Hastalığı',
    'Apple___Black_rot': 'Elma - Siyah Çürüklük',
    'Apple___Cedar_apple_rust': 'Elma - Pas Hastalığı',
    'Apple___healthy': 'Elma - Sağlıklı',
    'Blueberry___healthy': 'Yaban Mersini - Sağlıklı',
    'Cherry_(including_sour)___Powdery_mildew': 'Kiraz - Külleme Hastalığı',
    'Cherry_(including_sour)___healthy': 'Kiraz - Sağlıklı',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'Mısır - Yaprak Lekesi (Cercospora)',
    'Corn_(maize)___Common_rust_': 'Mısır - Pas Hastalığı',
    'Corn_(maize)___Northern_Leaf_Blight': 'Mısır - Kuzey Yaprak Yanıklığı',
    'Corn_(maize)___healthy': 'Mısır - Sağlıklı',
    'Grape___Black_rot': 'Üzüm - Siyah Çürüklük',
    'Grape___Esca_(Black_Measles)': 'Üzüm - Esca (Karakol)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 'Üzüm - Yaprak Yanıklığı',
    'Grape___healthy': 'Üzüm - Sağlıklı',
    'Orange___Haunglongbing_(Citrus_greening)': 'Portakal - Turunçgil Sararma Hastalığı',
    'Peach___Bacterial_spot': 'Şeftali - Bakteriyel Leke',
    'Peach___healthy': 'Şeftali - Sağlıklı',
    'Pepper,_bell___Bacterial_spot': 'Biber - Bakteriyel Leke',
    'Pepper,_bell___healthy': 'Biber - Sağlıklı',
    'Potato___Early_blight': 'Patates - Erken Yanıklık',
    'Potato___Late_blight': 'Patates - Geç Yanıklık',
    'Potato___healthy': 'Patates - Sağlıklı',
    'Raspberry___healthy': 'Ahududu - Sağlıklı',
    'Soybean___healthy': 'Soya Fasulyesi - Sağlıklı',
    'Squash___Powdery_mildew': 'Kabak - Külleme Hastalığı',
    'Strawberry___Leaf_scorch': 'Çilek - Yaprak Yanıklığı',
    'Strawberry___healthy': 'Çilek - Sağlıklı',
    'Tomato___Bacterial_spot': 'Domates - Bakteriyel Leke',
    'Tomato___Early_blight': 'Domates - Erken Yanıklık',
    'Tomato___Late_blight': 'Domates - Geç Yanıklık',
    'Tomato___Leaf_Mold': 'Domates - Yaprak Küfü',
    'Tomato___Septoria_leaf_spot': 'Domates - Septoria Yaprak Lekesi',
    'Tomato___Spider_mites Two-spotted_spider_mite': 'Domates - Kırmızı Örümcek',
    'Tomato___Target_Spot': 'Domates - Hedef Leke Hastalığı',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Domates - Sarı Yaprak Kıvırcıklık Virüsü',
    'Tomato___Tomato_mosaic_virus': 'Domates - Mozaik Virüsü',
    'Tomato___healthy': 'Domates - Sağlıklı'
}

# ====================================================
# KARAR DESTEĞİ
# ====================================================
KARAR_DESTEGI = {
    'Apple': {
        'Apple_scab': {'aciliyet': 'ORTA', 'adimlar': ['Etkilenmiş yaprakları temizleyin.', 'Uygun fungisit uygulayın.', 'Ağaç hava alacak şekilde budama yapın.']},
        'Black_rot': {'aciliyet': 'ACİL', 'adimlar': ['Kanserli dalları kesin.', 'Meyve mumyalarını toplayıp yakın.', 'Bakırlı ilaçlama yapın.']},
        'Cedar_apple_rust': {'aciliyet': 'ORTA', 'adimlar': ['Yakınlardaki ardıç ağaçlarını kontrol edin.', 'Pas dirençli çeşitler seçin.', 'Koruyucu ilaçlama yapın.']},
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Düzenli sulama ve gübrelemeye devam.', 'Yıllık budamayı aksatmayın.']}
    },
    'Blueberry': {
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Toprak pH değerini (4.5-5.5) koruyun.', 'Malçlama yapın.']}
    },
    'Cherry_(including_sour)': {
        'Powdery_mildew': {'aciliyet': 'ORTA', 'adimlar': ['Hava sirkülasyonunu artırın.', 'Kükürt bazlı ilaçlar kullanın.', 'Sabah erken sulama yapın.']},
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Meyve toplama sonrası bakım yapın.', 'Ağaç sağlığını izleyin.']}
    },
    'Corn_(maize)': {
        'Cercospora_leaf_spot Gray_leaf_spot': {'aciliyet': 'ACİL', 'adimlar': ['Hasat sonrası kalıntıları temizleyin.', 'Münavebe yapın.', 'Dirençli tohum kullanın.']},
        'Common_rust_': {'aciliyet': 'ORTA', 'adimlar': ['Gerekirse fungisit uygulayın.', 'Erken ekim yapmaya çalışın.']},
        'Northern_Leaf_Blight': {'aciliyet': 'ACİL', 'adimlar': ['Sistemik fungisitler kullanın.', 'Toprağı derin sürün.']},
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Azot desteği sağlayın.', 'Zararlı kontrolü yapın.']}
    },
    'Grape': {
        'Black_rot': {'aciliyet': 'ACİL', 'adimlar': ['Çürük salkımları imha edin.', 'Güneş ışığı alımını artırın.', 'İlaçlama takvimine uyun.']},
        'Esca_(Black_Measles)': {'aciliyet': 'ACİL', 'adimlar': ['Enfekte asmaları işaretleyin.', 'Budama aletlerini dezenfekte edin.', 'Büyük yaraları kapatın.']},
        'Leaf_blight_(Isariopsis_Leaf_Spot)': {'aciliyet': 'ORTA', 'adimlar': ['Bağ altı temizliği yapın.', 'Hasat sonrası bakırlı ilaçlama yapın.']},
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Uç alma ve koltuk alma işlemlerini yapın.', 'Düzenli kontrol.']}
    },
    'Orange': {
        'Haunglongbing_(Citrus_greening)': {'aciliyet': 'ÇOK ACİL', 'adimlar': ['Vektör böceklerle (Psyllid) mücadele edin.', 'Besin takviyesi yapın.', 'Enfekte ağacı gerekirse sökün.']}
    },
    'Peach': {
        'Bacterial_spot': {'aciliyet': 'ACİL', 'adimlar': ['Bakırlı bileşikler kullanın.', 'Aşırı azotlu gübrelemeden kaçının.', 'Dirençli tür dikin.']},
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Meyve seyreltmesi yapın.', 'Gövde temizliğine dikkat edin.']}
    },
    'Pepper,_bell': {
        'Bacterial_spot': {'aciliyet': 'ACİL', 'adimlar': ['Tohum dezenfeksiyonu yapın.', 'Yağmurlama sulamadan kaçının.', 'Bitkiler arası mesafeyi koruyun.']},
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Yeterli kalsiyum desteği sağlayın.', 'Düzenli sulayın.']}
    },
    'Potato': {
        'Early_blight': {'aciliyet': 'ORTA', 'adimlar': ['Münavebe uygulayın.', 'Bitkiyi stresten koruyun.', 'Alt yaprakları gözlemleyin.']},
        'Late_blight': {'aciliyet': 'ÇOK ACİL', 'adimlar': ['Hemen uygun fungisit sıkın.', 'Nemli havalarda dikkatli olun.', 'Enfekte yumruları ayırın.']},
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Boğaz doldurma işlemini yapın.', 'Toprak nemini dengede tutun.']}
    },
    'Raspberry': {
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Eski dalları budayın.', 'Yabancı ot mücadelesi yapın.']}
    },
    'Soybean': {
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Zararlı kontrolü yapın.', 'Toprak analizine göre gübreleyin.']}
    },
    'Squash': {
        'Powdery_mildew': {'aciliyet': 'ORTA', 'adimlar': ['Küllemeye karşı ilaçlama yapın.', 'Bitkiyi gölge alanlardan kaçının.']}
    },
    'Strawberry': {
        'Leaf_scorch': {'aciliyet': 'ORTA', 'adimlar': ['Yaşlı yaprakları temizleyin.', 'Aşırı nemden kaçının.', 'Fungisit desteği alın.']},
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Malç olarak saman kullanın.', 'Kolların aşırı yayılmasını engelleyin.']}
    },
    'Tomato': {
        'Bacterial_spot': {'aciliyet': 'ACİL', 'adimlar': ['Bakırlı ilaçlama yapın.', 'Çalışırken ellerinizi dezenfekte edin.', 'Bitkiyi kuru tutmaya çalışın.']},
        'Early_blight': {'aciliyet': 'ORTA', 'adimlar': ['Toprağa değen yaprakları koparın.', 'Münavebe yapın.', 'Malçlama uygulayın.']},
        'Late_blight': {'aciliyet': 'ÇOK ACİL', 'adimlar': ['Acilen ilaçlama (Metalaxyl vb.) yapın.', 'Hava akışını artırın.', 'Gerekirse bitkiyi imha edin.']},
        'Leaf_Mold': {'aciliyet': 'ORTA', 'adimlar': ['Seralarda nem oranını düşürün.', 'Hava sirkülasyonu sağlayın.', 'Dirençli çeşit seçin.']},
        'Septoria_leaf_spot': {'aciliyet': 'ORTA', 'adimlar': ['Toprağa damlama sulama yapın.', 'Hastalıklı artıkları tarladan uzaklaştırın.']},
        'Spider_mites Two-spotted_spider_mite': {'aciliyet': 'ACİL', 'adimlar': ['Akarisit kullanın.', 'Nemi artırın (kuru havayı severler).', 'Kükürt uygulaması yapın.']},
        'Target_Spot': {'aciliyet': 'ACİL', 'adimlar': ['Bitkiyi düzenli budayın.', 'Koruyucu ilaçlama yapın.', 'Hava nemini kontrol edin.']},
        'Tomato_Yellow_Leaf_Curl_Virus': {'aciliyet': 'ÇOK ACİL', 'adimlar': ['Beyaz sinekle (vektör) mücadele edin.', 'Sarı yapışkan tuzaklar kurun.', 'Virüslü bitkiyi hemen söküp yakın.']},
        'Tomato_mosaic_virus': {'aciliyet': 'ACİL', 'adimlar': ['Sigara içenler bitkiye dokunmamalı.', 'Aletleri çamaşır suyu ile yıkayın.', 'Dirençli tohum kullanın.']},
        'healthy': {'aciliyet': 'DÜŞÜK', 'adimlar': ['Koltuk alma budamasını yapın.', 'Düzenli kalsiyum ve potasyum verin.']}
    }
}

# ====================================================
# ROBOFLOW → KARAR DESTEĞİ EŞLEMESİ
# ====================================================
ROBOFLOW_TO_LOCAL = {
    'Tomato Early blight leaf': ('Tomato', 'Early_blight'),
    'Tomato Late blight leaf': ('Tomato', 'Late_blight'),
    'Tomato leaf': ('Tomato', 'healthy'),
    'Tomato leaf bacterial spot': ('Tomato', 'Bacterial_spot'),
    'Tomato mold leaf': ('Tomato', 'Leaf_Mold'),
    'Tomato Septoria leaf spot': ('Tomato', 'Septoria_leaf_spot'),
    'Tomato two spotted spider mites leaf': ('Tomato', 'Spider_mites Two-spotted_spider_mite'),
    'Tomato Target Spot': ('Tomato', 'Target_Spot'),
    'Tomato Yellow Leaf Curl Virus': ('Tomato', 'Tomato_Yellow_Leaf_Curl_Virus'),
    'Tomato Mosaic virus': ('Tomato', 'Tomato_mosaic_virus'),
    'Potato leaf early blight': ('Potato', 'Early_blight'),
    'Potato leaf late blight': ('Potato', 'Late_blight'),
    'Potato leaf': ('Potato', 'healthy'),
    'Apple Scab Leaf': ('Apple', 'Apple_scab'),
    'Apple leaf': ('Apple', 'healthy'),
    'Apple rust leaf': ('Apple', 'Cedar_apple_rust'),
    'Corn Gray leaf spot': ('Corn_(maize)', 'Cercospora_leaf_spot Gray_leaf_spot'),
    'Corn leaf blight': ('Corn_(maize)', 'Northern_Leaf_Blight'),
    'Corn rust leaf': ('Corn_(maize)', 'Common_rust_'),
    'Grape leaf': ('Grape', 'healthy'),
    'Grape leaf black rot': ('Grape', 'Black_rot'),
    'Squash Powdery mildew leaf': ('Squash', 'Powdery_mildew'),
    'Strawberry leaf': ('Strawberry', 'healthy'),
    'Peach leaf': ('Peach', 'healthy'),
    'Bell_pepper leaf': ('Pepper,_bell', 'healthy'),
    'Bell_pepper leaf spot': ('Pepper,_bell', 'Bacterial_spot'),
    'Cherry leaf': ('Cherry_(including_sour)', 'healthy'),
    'Soybean leaf': ('Soybean', 'healthy'),
    'Blueberry leaf': ('Blueberry', 'healthy'),
}

DEFAULT_REC = {
    'aciliyet': 'BİLİNMİYOR',
    'adimlar': ['Lütfen bir ziraat mühendisine danışın.']
}

# ====================================================
# YARDIMCI FONKSİYONLAR
# ====================================================
def predict_image_local(img_data):
    """Kendi modelimizle tahmin yap."""
    img = Image.open(io.BytesIO(img_data)).convert('RGB')
    target_size = input_shape if input_shape else (128, 128)
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_array, verbose=0)[0]
    class_idx = int(np.argmax(preds))
    confidence = float(preds[class_idx] * 100)
    return CLASS_NAMES[class_idx], confidence

def get_karar_destegi(bitki, hastalik):
    """Karar destek sözlüğünden bilgi al."""
    return KARAR_DESTEGI.get(bitki, {}).get(hastalik, DEFAULT_REC)

def yerel_model_sonucu(class_name_local, confidence):
    """Yerel model sonucunu JSON formatına çevir."""
    turkish_name = TURKISH_NAMES.get(class_name_local, class_name_local)
    if '___' in class_name_local:
        bitki, hastalik = class_name_local.split('___', 1)
        rec = get_karar_destegi(bitki, hastalik)
    else:
        rec = DEFAULT_REC
    return {
        'turkish_name': turkish_name,
        'confidence': round(confidence, 1),
        'aciliyet': rec['aciliyet'],
        'steps': rec['adimlar'],
        'is_healthy': 'healthy' in class_name_local,
        'kaynak': 'Kendi Modelim (PlantVillage)'
    }

# ====================================================
# HTML ŞABLONU
# ====================================================
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🌿 Bitki Hastalık Teşhisi</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0-alpha1/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    <style>
        body { background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%); font-family: Segoe UI, sans-serif; padding: 2rem 0; min-height: 100vh; }
        .main-card { border: none; border-radius: 30px; box-shadow: 0 20px 40px rgba(0,0,0,0.1); background: rgba(255,255,255,0.95); overflow: hidden; }
        .header { background: linear-gradient(135deg, #2c3e50 0%, #2ecc71 100%); color: white; text-align: center; padding: 2rem; }
        .url-area { border: 2px dashed #ccc; border-radius: 20px; padding: 1.5rem; text-align: center; background: #f9f9f9; margin: 1rem 0; }
        .btn-green { background-color: #2ecc71; border: none; padding: 0.6rem 1.5rem; border-radius: 40px; font-weight: 600; color: white; }
        .btn-green:hover { background-color: #27ae60; color: white; }
        .result-area { display: none; margin-top: 2rem; }
        .diagnosis-card { background: white; border-radius: 20px; padding: 1.5rem; box-shadow: 0 5px 15px rgba(0,0,0,0.05); height: 100%; }
        .confidence-bar { height: 10px; background: #e9ecef; border-radius: 5px; margin: 1rem 0; overflow: hidden; }
        .confidence-fill { width: 0%; height: 100%; background: #2ecc71; border-radius: 5px; transition: width 0.8s ease; }
        .aciliyet-badge { display: inline-block; padding: 0.4rem 1rem; border-radius: 30px; font-weight: bold; color: white; }
        .step-list { padding-left: 0; margin-top: 1rem; list-style: none; }
        .step-list li { margin-bottom: 0.6rem; padding-left: 1.2rem; position: relative; }
        .step-list li::before { content: "→"; position: absolute; left: 0; color: #2ecc71; }
        .uploaded-img { max-width: 100%; max-height: 300px; border-radius: 16px; box-shadow: 0 5px 15px rgba(0,0,0,0.1); }
        .kaynak-badge { font-size: 0.75rem; background: #e9ecef; border-radius: 20px; padding: 0.2rem 0.7rem; color: #666; }
        .footer-note { font-size: 0.85rem; color: #6c757d; text-align: center; margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #dee2e6; }
    </style>
</head>
<body>
<div class="container">
    <div class="main-card">
        <div class="header">
            <h1><i class="fas fa-leaf"></i> Yapay Zeka ile Bitki Hastalık Teşhisi</h1>
            <p>Bir yaprak fotoğrafının URL'sini girin — sistem otomatik olarak en iyi modeli seçer.</p>
        </div>
        <div class="card-body p-4">
            <div class="url-area">
                <i class="fas fa-link fa-2x mb-2 text-success"></i>
                <h5>Resim URL'si Girin</h5>
                <div class="input-group mt-2">
                    <input type="text" id="imageUrl" class="form-control" placeholder="https://ornek.com/yaprak.jpg">
                    <button type="button" class="btn btn-green" id="urlBtn">
                        <i class="fas fa-search"></i> Teşhis Et
                    </button>
                </div>
            </div>
            <div id="resultArea" class="result-area">
                <div class="row g-4">
                    <div class="col-md-6">
                        <div class="diagnosis-card text-center">
                            <h5><i class="fas fa-image"></i> Yüklenen Yaprak</h5>
                            <img id="previewImg" class="uploaded-img mt-2" src="" alt="Yaprak">
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="diagnosis-card">
                            <div id="loadingSpinner" class="text-center py-4">
                                <div class="spinner-border text-success" role="status"></div>
                                <p class="mt-2">Yaprak analiz ediliyor...</p>
                            </div>
                            <div id="diagnosisInfo" style="display:none;">
                                <div class="d-flex justify-content-between align-items-center mb-2">
                                    <h4 class="mb-0"><i class="fas fa-stethoscope"></i> Teşhis</h4>
                                    <span id="kaynakBadge" class="kaynak-badge"></span>
                                </div>
                                <p><strong>Tanı:</strong> <span id="className"></span></p>
                                <p><strong>Güven:</strong> <span id="confidenceVal"></span>%</p>
                                <div class="confidence-bar"><div id="confidenceFill" class="confidence-fill"></div></div>
                                <p><strong>Aciliyet:</strong> <span id="aciliyetBadge" class="aciliyet-badge"></span></p>
                                <div class="mt-3">
                                    <strong>Yapılması Gerekenler:</strong>
                                    <ul id="stepsList" class="step-list mt-2"></ul>
                                </div>
                                <div id="healthAlert" class="alert alert-success mt-3" style="display:none;">
                                    <i class="fas fa-check-circle"></i> Bitki sağlıklı görünüyor!
                                </div>
                                <div id="diseaseAlert" class="alert alert-warning mt-3" style="display:none;">
                                    <i class="fas fa-exclamation-triangle"></i> Hastalık tespit edildi. Önerileri uygulayın.
                                </div>
                                <div id="lowConfAlert" class="alert alert-info mt-3" style="display:none;">
                                    <i class="fas fa-info-circle"></i> Güven skoru %70 altında. Uzman görüşü alın.
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            <div class="footer-note">
                <i class="fas fa-robot"></i> PlantVillage + PlantDoc veri setleriyle desteklenmektedir.
            </div>
        </div>
    </div>
</div>
<script>
document.getElementById('urlBtn').addEventListener('click', function() {
    var url = document.getElementById('imageUrl').value.trim();
    if (!url) { alert('Lütfen bir URL girin.'); return; }

    document.getElementById('resultArea').style.display = 'block';
    document.getElementById('loadingSpinner').style.display = 'block';
    document.getElementById('diagnosisInfo').style.display = 'none';
    document.getElementById('previewImg').src = url;

    fetch('/predict_url', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url: url})
    })
    .then(function(res) { return res.json(); })
    .then(function(data) {
        console.log("Sunucu yanıtı:", data);
        document.getElementById('loadingSpinner').style.display = 'none';

        if (data.error) { alert('Hata: ' + data.error); return; }

        document.getElementById('diagnosisInfo').style.display = 'block';
        document.getElementById('className').innerText = data.turkish_name || "Bilinmiyor";
        document.getElementById('kaynakBadge').innerText = data.kaynak || "";

        var conf = parseFloat(data.confidence || 0).toFixed(1);
        document.getElementById('confidenceVal').innerText = conf;
        document.getElementById('confidenceFill').style.width = conf + '%';

        var badge = document.getElementById('aciliyetBadge');
        var aciliyetMetni = data.aciliyet || "BİLİNMİYOR";
        badge.innerText = aciliyetMetni;

        if (aciliyetMetni.includes('ÇOK')) {
            badge.style.backgroundColor = '#c0392b';
        } else if (aciliyetMetni.includes('ACİL')) {
            badge.style.backgroundColor = '#e74c3c';
        } else if (aciliyetMetni.includes('ORTA')) {
            badge.style.backgroundColor = '#f39c12';
        } else if (aciliyetMetni.includes('DÜŞÜK')) {
            badge.style.backgroundColor = '#2ecc71';
        } else {
            badge.style.backgroundColor = '#6c757d';
        }

        var stepsList = document.getElementById('stepsList');
        stepsList.innerHTML = '';
        (data.steps || ["Bilgi bulunamadı."]).forEach(function(step) {
            var li = document.createElement('li');
            li.textContent = step;
            stepsList.appendChild(li);
        });

        document.getElementById('healthAlert').style.display = data.is_healthy ? 'block' : 'none';
        document.getElementById('diseaseAlert').style.display = data.is_healthy ? 'none' : 'block';
        document.getElementById('lowConfAlert').style.display = (data.confidence < 70) ? 'block' : 'none';
    })
    .catch(function(err) {
        document.getElementById('loadingSpinner').style.display = 'none';
        alert('Bağlantı hatası: ' + err);
    });
});
</script>
</body>
</html>
'''

# ====================================================
# ROTALAR
# ====================================================
@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict_url', methods=['POST'])
def predict_url():
    data = request.get_json()
    url = data.get('url', '').strip()
    if not url:
        return jsonify({'error': 'URL boş olamaz.'}), 400

    try:
        # 1. Resmi indir
        img_response = requests.get(url, timeout=10)
        img_response.raise_for_status()
        img_data = img_response.content

        # 2. Önce Roboflow'a sor
        try:
            rf_response = requests.post(
                f"https://detect.roboflow.com/{MODEL_ID}",
                params={"api_key": ROBOFLOW_API_KEY},
                files={"file": img_data}
            )
            result = rf_response.json()
            print(f"Roboflow yanıtı: {result}")

            if 'predictions' in result and len(result['predictions']) > 0:
                best_pred = max(result['predictions'], key=lambda x: x['confidence'])
                rf_confidence = best_pred['confidence'] * 100

                if rf_confidence >= ROBOFLOW_CONFIDENCE_THRESHOLD:
                    class_name = best_pred['class']
                    print(f"✅ Roboflow kullanıldı: {class_name} | {rf_confidence:.1f}%")

                    esleme = ROBOFLOW_TO_LOCAL.get(class_name)
                    if esleme:
                        bitki, hastalik = esleme
                        rec = get_karar_destegi(bitki, hastalik)
                        turkish_name = TURKISH_NAMES.get(f"{bitki}___{hastalik}", class_name)
                    else:
                        rec = DEFAULT_REC
                        turkish_name = class_name

                    return jsonify({
                        'turkish_name': turkish_name,
                        'confidence': round(rf_confidence, 1),
                        'aciliyet': rec['aciliyet'],
                        'steps': rec['adimlar'],
                        'is_healthy': 'healthy' in class_name.lower(),
                        'kaynak': '🌐 Roboflow (PlantDoc)'
                    })
                else:
                    print(f"⚠️ Roboflow güveni düşük ({rf_confidence:.1f}%), yerel modele geçiliyor...")
            else:
                print("⚠️ Roboflow tahmin bulamadı, yerel modele geçiliyor...")

        except Exception as e:
            print(f"⚠️ Roboflow hatası: {e}, yerel modele geçiliyor...")

        # 3. Yerel modelle tahmin yap
        class_name_local, confidence = predict_image_local(img_data)
        print(f"✅ Yerel model kullanıldı: {class_name_local} | {confidence:.1f}%")
        return jsonify(yerel_model_sonucu(class_name_local, confidence))

    except Exception as e:
        print(f"❌ Hata: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ====================================================
# ÇALIŞTIR
# ====================================================
if __name__ == '__main__':
    load_model_once()
    app.run(debug=False, host='0.0.0.0', port=5000)
