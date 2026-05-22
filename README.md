# agent_ai_bitki_hastalik_teshis


# 🌿 Bitki Hastalığı Teşhis Sistemi | Plant Disease Diagnosis System

Bu proje, derin öğrenme (Deep Learning) ve hibrit modelleme kullanarak bitki yapraklarındaki hastalıkları tespit eden ve çözüm önerileri sunan bir karar destek sistemidir.

## 🇺🇸 English Version <a name="english-version"></a>

### 🚀 Features
- **Hybrid Diagnosis:** High accuracy using both a local MobileNetV2 model and Roboflow API (PlantDoc) integration.
- **Decision Support:** Provides urgency levels and treatment steps for the detected diseases.
- **Web Interface:** Flask-based, user-friendly, and fast UI.
- **Wide Coverage:** Detects 38 different plant/disease classes, including apple, tomato, corn, grape, and potato.

### 🛠️ Installation
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Create your `.env` file and add your API keys.
4. Run the app: `python app.py`

### 📊 Dataset & Model
- **Dataset:** PlantVillage and PlantDoc datasets were used for training.
- **Model:** Trained using Transfer Learning with the MobileNetV2 architecture.

## 🇹🇷 Türkçe Tanıtım

### 🚀 Özellikler
- **Hibrit Teşhis:** Hem yerel MobileNetV2 modeli hem de Roboflow API (PlantDoc) entegrasyonu ile yüksek doğruluk.
- **Karar Destek:** Tespit edilen hastalık için aciliyet durumu ve tedavi adımları önerir.
- **Web Arayüzü:** Flask tabanlı, kullanıcı dostu ve hızlı arayüz.
- **Geniş Kapsam:** Elma, domates, mısır, üzüm ve patates dahil 38 farklı bitki/hastalık sınıfı.

### 🛠️ Kurulum
1. Bu depoyu indirin.
2. Gerekli kütüphaneleri yükleyin: `pip install -r requirements.txt`
3. `.env` dosyanızı oluşturun ve API anahtarlarınızı ekleyin.
4. Uygulamayı çalıştırın: `python app.py`

### 📊 Veri Seti ve Model
- **Veri Seti:** PlantVillage ve PlantDoc veri setleri kullanılmıştır.
- **Model:** Transfer Learning (MobileNetV2) ile eğitilmiştir.

### 📥 Model Dosyasını İndirin / Download Model File
> **Not:** Model dosyası (.h5) büyük boyutta olduğu için GitHub'a doğrudan yüklenmemiştir. Uygulamanın çalışması için aşağıdaki linkten modeli indirip `saved_models/` klasörüne yerleştirmeniz gerekmektedir.
>
> **Note:** Since the model file (.h5) is large, it has not been uploaded directly to GitHub. To run the app, please download the model from the link below and place it in the `saved_models/` folder.

📌 **[MODEL İNDİRME LİNKİ / DOWNLOAD LINK HERE]**
https://drive.google.com/drive/folders/1rY0tZYxxWOVYJhtPHErM3JKXR5bbewvE?usp=sharing



---
**Geliştirici / Developer:** Orhan-Merve
**Üniversite / University:** Afyon Kocatepe Üniversitesi (AKÜ) - MIS
