import cv2
import mediapipe as mp
import math
import pyautogui
import time
import numpy as np
import screen_brightness_control as sbc

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
cap = cv2.VideoCapture(0)
pyautogui.FAILSAFE = False

waktu_terakhir_aksi = 0
kecerahan_sebelumnya = -1
mode_pcd = 'normal' # Status awal kamera

while True:
    success, img = cap.read()
    if not success:
        break
    img = cv2.flip(img, 1)
    
    # 1. AI Memproses Gambar Asli (RGB)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    # 2. PENGOLAHAN CITRA DIGITAL (PCD MODES)
    if mode_pcd == 'grayscale':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Dikembalikan ke BGR agar garis AI dan Teks bisa tetap berwarna
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) 
        cv2.putText(img, "MODE PCD: GRAYSCALE", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    elif mode_pcd == 'edge':
        img = cv2.Canny(img, 50, 150) # Algoritma Canny Edge Detection
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.putText(img, "MODE PCD: EDGE DETECTION", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
    else:
        cv2.putText(img, "MODE PCD: NORMAL", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # 3. LOGIKA DETEKSI JARI (Tetap jalan di semua mode)
    if results.multi_hand_landmarks and results.multi_handedness:
        for handLms, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            jenis_tangan = handedness.classification[0].label
            lmList = [[id, int(lm.x * img.shape[1]), int(lm.y * img.shape[0])] for id, lm in enumerate(handLms.landmark)]
            
            x_jempol, y_jempol = lmList[4][1], lmList[4][2]
            x_telunjuk, y_telunjuk = lmList[8][1], lmList[8][2]
            x_tengah, y_tengah = lmList[12][1], lmList[12][2]
            x_manis, y_manis = lmList[16][1], lmList[16][2]
            x_kelingking, y_kelingking = lmList[20][1], lmList[20][2]
            
            jarak_telunjuk = math.hypot(x_telunjuk - x_jempol, y_telunjuk - y_jempol)
            jarak_tengah = math.hypot(x_tengah - x_jempol, y_tengah - y_jempol)
            jarak_manis = math.hypot(x_manis - x_jempol, y_manis - y_jempol)
            jarak_kelingking = math.hypot(x_kelingking - x_jempol, y_kelingking - y_jempol)

            waktu_sekarang = time.time()
            
            tengah_nempel = jarak_tengah < 35
            manis_nempel = jarak_manis < 35
            kelingking_nempel = jarak_kelingking < 35
            
            tengah_klik = False
            manis_klik = False
            kelingking_klik = False
            
            if kelingking_nempel:
                kelingking_klik = True
            elif manis_nempel:
                manis_klik = True
            elif tengah_nempel:
                tengah_klik = True
            
            semua_terbuka = not (tengah_nempel or manis_nempel or kelingking_nempel)

            # --- TANGAN KANAN ---
            if jenis_tangan == "Right":
                cv2.putText(img, "KANAN", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                
                if tengah_klik and (waktu_sekarang - waktu_terakhir_aksi > 2.0):
                    pyautogui.press('playpause')
                    cv2.putText(img, "PLAY/PAUSE", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    waktu_terakhir_aksi = waktu_sekarang
                elif manis_klik and (waktu_sekarang - waktu_terakhir_aksi > 2.0):
                    pyautogui.press('volumemute')
                    cv2.putText(img, "MUTE", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    waktu_terakhir_aksi = waktu_sekarang
                elif kelingking_klik and (waktu_sekarang - waktu_terakhir_aksi > 2.0):
                    pyautogui.press('nexttrack')
                    cv2.putText(img, "NEXT TRACK", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    waktu_terakhir_aksi = waktu_sekarang
                elif semua_terbuka:
                    cv2.line(img, (x_jempol, y_jempol), (x_telunjuk, y_telunjuk), (255, 0, 0), 2)
                    if jarak_telunjuk < 40:
                        pyautogui.press('volumedown')
                        cv2.putText(img, "VOL DOWN", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    elif jarak_telunjuk > 120:
                        pyautogui.press('volumeup')
                        cv2.putText(img, "VOL UP", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            # --- TANGAN KIRI ---
            elif jenis_tangan == "Left":
                cv2.putText(img, "KIRI", (180, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                if tengah_klik and (waktu_sekarang - waktu_terakhir_aksi > 2.0):
                    nama_file = f"Screenshot_{int(waktu_sekarang)}.png"
                    pyautogui.screenshot(nama_file)
                    cv2.putText(img, "SCREENSHOT!", (180, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    waktu_terakhir_aksi = waktu_sekarang
                elif manis_klik and (waktu_sekarang - waktu_terakhir_aksi > 2.0):
                    pyautogui.hotkey('win', 'd')
                    cv2.putText(img, "SHOW DESKTOP", (180, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    waktu_terakhir_aksi = waktu_sekarang
                elif kelingking_klik and (waktu_sekarang - waktu_terakhir_aksi > 2.0):
                    pyautogui.hotkey('win', 'tab')
                    cv2.putText(img, "TASK VIEW", (180, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    waktu_terakhir_aksi = waktu_sekarang
                elif semua_terbuka:
                    cv2.line(img, (x_jempol, y_jempol), (x_telunjuk, y_telunjuk), (0, 255, 255), 2)
                    kecerahan_mentah = np.interp(jarak_telunjuk, [20, 120], [0, 100])
                    kecerahan_stabil = int(kecerahan_mentah / 5) * 5
                    
                    if kecerahan_stabil != kecerahan_sebelumnya:
                        sbc.set_brightness(kecerahan_stabil)
                        kecerahan_sebelumnya = kecerahan_stabil
                    
                    cv2.putText(img, f"Cahaya: {kecerahan_stabil}%", (180, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("AI Controller", img)
    
    # LOGIKA TOMBOL KEYBOARD
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('n'):
        mode_pcd = 'normal'
    elif key == ord('g'):
        mode_pcd = 'grayscale'
    elif key == ord('e'):
        mode_pcd = 'edge'

cap.release()
cv2.destroyAllWindows()
