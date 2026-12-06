import os
import cv2
from flask import Flask, render_template, request
from ultralytics import RTDETR

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = RTDETR("best.onnx")

# Kamus informasi lengkap penyakit & saran penanganan
INFO_PENYAKIT = {
    "late_blight": {
        "nama_id": "Hawar Daun (Late Blight)",
        "penyebab": "Jamur air (oomycete) Phytophthora infestans yang berkembang pesat pada cuaca lembap dan sejuk.",
        "gejala": "Bercak cokelat kehitaman lebar tampak basah di tepi daun, disertai lapisan jamur putih keabuan di bagian bawah daun saat lembap.",
        "solusi": "Pangkas dan bakar daun yang terinfeksi (jangan dijadikan kompos), hindari penyiraman dari atas daun, serta semprot fungisida berbahan aktif mankozeb, klorotalonil, atau tembaga.",
        "pencegahan": "Atur jarak tanam agar sirkulasi udara lancar dan gunakan mulsa untuk mencegah percikan spora dari tanah."
    },
    "early_blight": {
        "nama_id": "Bercak Kering (Early Blight)",
        "penyebab": "Jamur Alternaria solani yang umumnya menyerang daun-daun tua terlebih dahulu.",
        "gejala": "Bercak cokelat tua berbentuk bulat dengan pola cincin konsentris (seperti papan target) yang dikelilingi area menguning.",
        "solusi": "Buang daun bagian bawah yang sakit, kurangi kelembapan berlebih di sekitar tanaman, dan aplikasikan fungisida berbahan aktif azoksistrobin atau mankozeb.",
        "pencegahan": "Lakukan rotasi tanaman (hindari menanam tomat/kentang di lahan yang sama berturut-turut) dan bersihkan sisa tanaman setelah panen."
    },
    "septoria_spot": {
        "nama_id": "Bercak Daun Septoria (Septoria Leaf Spot)",
        "penyebab": "Jamur Septoria lycopersici yang menyebar melalui percikan air hujan atau alat berkebun.",
        "gejala": "Banyak bintik kecil bulat bertepi cokelat gelap dengan bagian tengah berwarna abu-abu pucat, diikuti daun menguning lalu gugur.",
        "solusi": "Petik dan musnahkan daun yang bergejala, pastikan daun tetap kering saat menyiram, serta semprot fungisida berbahan dasar tembaga atau klorotalonil.",
        "pencegahan": "Bersihkan gulma di sekitar tanaman (terutama gulma keluarga terung-terungan) dan sterilkan gunting pangkas."
    },
    "bacterial_spot": {
        "nama_id": "Bercak Bakteri (Bacterial Spot)",
        "penyebab": "Bakteri Xanthomonas campestris pv. vesicatoria yang menular lewat benih atau percikan air.",
        "gejala": "Bintik-bintik hitam kecil tampak berminyak di daun yang dapat menyatu, membuat daun menguning, mengering, dan berlubang.",
        "solusi": "Isolasi tanaman yang terinfeksi, hindari menyentuh atau memangkas tanaman saat kondisi basah, dan gunakan bakterisida berbahan aktif tembaga hidroksida.",
        "pencegahan": "Gunakan benih bersertifikat bebas penyakit dan hindari penyiraman sistem curah (sprinkler)."
    },
    "leaf_mold": {
        "nama_id": "Kapang Daun (Leaf Mold)",
        "penyebab": "Jamur Passalora fulva yang sering muncul pada lingkungan dengan kelembapan di atas 85%.",
        "gejala": "Bercak kuning pucat tidak beraturan di permukaan atas daun, disertai lapisan beludru berwarna zaitun hingga keunguan di bawah daun.",
        "solusi": "Pangkas daun bagian bawah untuk membuka sirkulasi udara, turunkan kelembapan ruang tanam, dan gunakan fungisida yang sesuai.",
        "pencegahan": "Pastikan ventilasi udara optimal dan siram tanaman hanya pada bagian pangkal akar."
    },
    "mosaic_virus": {
        "nama_id": "Virus Mosaik Tomat (Tomato Mosaic Virus)",
        "penyebab": "Infeksi virus ToMV yang sangat mudah menular melalui sentuhan tangan, alat pertanian, maupun benih.",
        "gejala": "Pola belang hijau muda dan hijau tua (mosaik) pada permukaan daun disertai daun yang mengeriting dan pertumbuhan tanaman terhambat.",
        "solusi": "Belum ada obat kimia untuk menyembuhkan tanaman terinfeksi virus; segera cabut dan musnahkan tanaman sakit agar tidak menular ke tanaman sehat.",
        "pencegahan": "Cuci tangan dengan sabun sebelum memegang tanaman dan rendam alat berkebun dalam larutan disinfektan."
    },
    "yellow_leaf_curl_virus": {
        "nama_id": "Virus Kuning Keriting (TYLCV)",
        "penyebab": "Begomovirus yang ditularkan oleh hama serangga kutu kebul (Bemisia tabaci).",
        "gejala": "Daun muda menguning di bagian tepi, mengecil, dan melengkung ke atas menyerupai bentuk mangkuk.",
        "solusi": "Cabut tanaman yang terinfeksi parah dan kendalikan populasi kutu kebul menggunakan perangkap likat kuning (yellow sticky trap) atau insektisida nabati.",
        "pencegahan": "Pasang kelambu pelindung serangga (insect net) di sekitar area pembibitan dan gunakan varietas tomat tahan virus."
    },
    "healthy": {
        "nama_id": "Daun Sehat (Healthy)",
        "penyebab": "Tidak ditemukan infeksi patogen jamur, bakteri, maupun virus pada daun.",
        "gejala": "Daun berwarna hijau segar merata, permukaan rata, dan tidak terdapat bercak atau kelainan bentuk.",
        "solusi": "Tidak diperlukan tindakan pengobatan khusus; lanjutkan perawatan harian secara rutin.",
        "pencegahan": "Pertahankan jadwal penyiraman di pagi hari, pemupukan berimbang (NPK), serta pemantauan berkala."
    }
}

@app.route("/", methods=["GET", "POST"])
def index():
    hasil_gambar = None
    gambar_asli = None
    daftar_deteksi = []
    conf_threshold = 0.40

    if request.method == "POST":
        file = request.files.get("gambar")
        conf_threshold = float(request.form.get("confidence", 40)) / 100.0

        if file and file.filename != "":
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)
            gambar_asli = f"uploads/{file.filename}"

            results = model.predict(filepath, conf=conf_threshold)

            output_filename = "hasil_" + file.filename
            output_path = os.path.join(UPLOAD_FOLDER, output_filename)
            res_plotted = results[0].plot()
            cv2.imwrite(output_path, res_plotted)
            hasil_gambar = f"uploads/{output_filename}"

            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                raw_name = model.names[cls_id]
                key_name = raw_name.lower().replace(" ", "_")

                detail = INFO_PENYAKIT.get(key_name, {
                    "nama_id": raw_name,
                    "penyebab": "Patogen penyebab kelainan pada jaringan daun.",
                    "gejala": "Terdeteksi kelainan visual pada permukaan daun.",
                    "solusi": "Pisahkan daun yang bergejala dan lakukan pemantauan lebih lanjut.",
                    "pencegahan": "Jaga kebersihan area tanam dan sirkulasi udara."
                })

                daftar_deteksi.append({
                    "label_asli": raw_name,
                    "nama_id": detail["nama_id"],
                    "akurasi": f"{conf:.2%}",
                    "penyebab": detail["penyebab"],
                    "gejala": detail["gejala"],
                    "solusi": detail["solusi"],
                    "pencegahan": detail["pencegahan"]
                })

    return render_template(
        "index.html",
        gambar_asli=gambar_asli,
        hasil_gambar=hasil_gambar,
        daftar_deteksi=daftar_deteksi,
        conf_persen=int(conf_threshold * 100)
    )

if __name__ == "__main__":
    app.run(debug=True)