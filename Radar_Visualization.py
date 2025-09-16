import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import windows
from scipy.ndimage import median_filter
from scipy.ndimage import gaussian_filter



data=pd.read_excel(r"C:\Users\ASUS\Desktop\proje\radar verisi.xlsx",header=None,skiprows=7)
data=data.dropna(axis=0,how="all") # axis=0 için tüm boş olan satırları atla
data=data.dropna(axis=0,how="all") # axis= 1 içib tüm boş olan sütunları atla
matris=data.to_numpy() # verileri matrise çevirdim 
# print(matris)
# print(matris.dtype) #object oalrak çıktı
matris=matris.astype(np.complex128) # türünü komleks olarak değiştirdim
matris_inverse_fft=np.fft.ifft(matris)
print(matris_inverse_fft)
print(matris_inverse_fft.shape) ## 133,128
print(matris_inverse_fft.dtype) #complex 128
res=[]
window=np.hamming(128)
for i in range(1,len(matris_inverse_fft)):
    fark=matris_inverse_fft[i] - matris_inverse_fft[i-1]
    abs_fark=abs(fark)
    windowing_function= window * abs_fark
    res.append(windowing_function)
# print(res)
res_arrayy=np.array(res)
print(res_arrayy.shape)
# threshold=np.mean(res_arrayy) + np.std(res_arrayy) ### np.mean ortalama hesaplar np.std standart sapma hesaplar ikisinin toplamı benim threshold eşik değerim
res_array_copy=np.copy(res_arrayy)
# res_array_copy[res_array_copy < threshold]=0
res_array_copy = median_filter(res_array_copy, size=(3, 3)) #burada size ı (5,5) olarak seçtim (3,3) yapınca daha çok gürültü oluyordu. ama ince detaylar yok oldu
# res_array_copy = gaussian_filter(res_array_copy,sigma=2)

print(res_array_copy.shape)

start_freq=2e9
stop_freq=4e9
bw=(stop_freq - start_freq) / 1e9
print(bw) # 2Ghz
dr=0.15 / bw
print(dr) # 0.075
r_max= dr* (128 - 1) ## sütun sayısı 
print(r_max) # 9.825



plt.imshow(res_array_copy, aspect='auto', origin='lower', cmap='viridis', extent=[0,r_max,0,127],interpolation="gaussian")
plt.xlabel("Uzunluk")
plt.ylabel("Büyüklük")
plt.title("Yürüyüş grafiği")
plt.tight_layout()
plt.show()







