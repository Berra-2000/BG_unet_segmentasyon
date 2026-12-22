# Dermoskopik görüntülerde deri lezyonu segmentasyonu
**U-Net ve SAM2-UNet karşılaştırması · Ayşe Berra Özdamar · Bilgisayarlı Görü yüksek lisans projesi**

**[▶ Uygulama videosunu YouTube’da izle](https://youtu.be/CRAvu05ZCVA)** · Model tahminleri, test sonuçları ve hata haritaları

Bir deri görüntüsünde lezyonun kapladığı alanı hangi model daha doğru belirliyor? Bu çalışmada standart U-Net ile ön eğitimli SAM2 kodlayıcısı kullanan SAM2-UNet’i aynı 131 test görüntüsünde karşılaştırdım. Her modelin ürettiği maskeyi veri setindeki uzman işaretlemesiyle karşılaştırarak hem örtüşmeyi hem de hataların görüntüdeki yerini inceledim.

**SAM2-UNet’in ortalama Dice skoru %91,90, U-Net’in ise %87,71 oldu.** Görüntü bazında SAM2-UNet 86, U-Net 45 örnekte daha yüksek Dice skoru elde etti.

[U-Net test sonuçları](Pytorch-UNet-berra/test_metrics_unet_epoch56.txt) · [SAM2-UNet test sonuçları](test_metrics_sam2unet_best.txt) · [Test görüntülerinin listesi](Pytorch-UNet-berra/splits/test.txt)

## Test sonuçları

Her satır, 131 görüntü için ayrı ayrı hesaplanan ölçümlerin ortalamasını gösterir.

| Metrik | U-Net | SAM2-UNet | Fark (yüzde puan) |
|---|---:|---:|---:|
| Dice | 0,877072 | **0,919034** | +4,20 |
| IoU | 0,806064 | **0,856798** | +5,07 |
| Precision | 0,904207 | **0,918138** | +1,39 |
| Recall | 0,895187 | **0,935377** | +4,02 |
| Accuracy | 0,955104 | **0,970392** | +1,53 |

Dice ve IoU, tahmin edilen lezyon alanı ile referans maskenin örtüşmesini ölçer. Arka planın geniş olduğu görüntülerde yalnızca doğruluğa (Accuracy) bakmak, küçük bir lezyonun kaçırıldığını gizleyebilir.

## İki görüntüde farklı hata türleri

| Görüntü | U-Net Dice | SAM2-UNet Dice | Gözlem |
|---|---:|---:|---|
| ISIC_0012179 | 0,0531 | **0,8360** | U-Net lezyonun tamamını yakaladı ancak lezyon olarak işaretlediği piksellerin yalnızca %2,73’ü doğruydu. |
| ISIC_0014952 | **0,8851** | 0,7259 | SAM2-UNet’in işaretlediği piksellerin tamamı doğruydu ancak lezyonun yalnızca %56,98’ini yakaladı. |

Bu iki örnek, fazla ve eksik segmentasyonun sonuçlara nasıl yansıdığını gösteriyor. Ayrıca U-Net skorlarına göre [seçilen 10 görüntü](selected_error_overlay_cases.txt) için iki modelin hata haritalarını aynı vakalar üzerinde karşılaştırdım. Haritalarda **yeşil** doğru bulunan lezyonu, **kırmızı** yanlışlıkla lezyona katılan arka planı, **mavi** kaçırılan lezyonu gösterir. Doğru arka plan şeffaftır.

## Deney düzeni

[ISIC 2018 Task 1](https://www.kaggle.com/datasets/tschandl/isic2018-challenge-task1-data-segmentation) etiketli eğitim havuzundaki 2.594 görüntüyü iki model için ortak üç gruba ayırdım. Her pikselin hedef etiketi lezyon veya arka plandır. Çalışma hastalık tanısı üretmez.

| [Eğitim](Pytorch-UNet-berra/splits/train.txt) | [Doğrulama](Pytorch-UNet-berra/splits/val.txt) | [Test](Pytorch-UNet-berra/splits/test.txt) |
|---:|---:|---:|
| 2.204 | 259 | 131 |

İki modeli de 60 epoch, 4 görüntülük gruplarla eğittim. Test için doğrulama Dice skoruna göre seçilen ağırlıkları kullandım.

| Özellik | U-Net | SAM2-UNet |
|---|---|---|
| Kodlayıcı | Evrişimli ağ | Ön eğitimli, sabit Hiera-L ve eğitilebilir adaptörler |
| Test giriş boyutu | 256 × 256 | 352 × 352 |
| Optimizasyon | RMSprop | AdamW |
| Model dosyası | `checkpoint_epoch56.pth` | `SAM2-UNet-best.pth` |

Sonuçlar bu iki eğitim ve test düzeni için geçerlidir. Giriş çözünürlüğü, ön eğitim, kayıp fonksiyonu ve maske üretimi farklı olduğu için performans farkını yalnızca kodlayıcıya bağlayamayız. Buradaki IoU, projeye özgü test grubunda hesaplandı. Resmî ISIC yarışmasının eşikli Jaccard puanıyla doğrudan karşılaştırılamaz.

## Kod ve deney kayıtları

| Aşama | U-Net | SAM2-UNet |
|---|---|---|
| Veri hazırlama | [Bölüm listeleri](Pytorch-UNet-berra/make_isic_splits.py) | [Aynı listelerden veri hazırlama](prepare_sam2unet_isic_from_splits.py) |
| Mimari | [U-Net](Pytorch-UNet-berra/unet/unet_model.py) | [SAM2-UNet](SAM2UNet.py) |
| Eğitim | [U-Net eğitimi](Pytorch-UNet-berra/train_isic_stable.py) | [Eğitim ve doğrulama](train_sam2unet_isic_val.py) |
| Test | [Tahmin ve metrikler](Pytorch-UNet-berra/evaluate_isic_test_no_numpy.py) | [Tahmin](test.py) · [Metrikler](evaluate_sam2unet_predictions_metrics.py) |
| Hata analizi | [Örnek seçimi ve paneller](Pytorch-UNet-berra/make_three_panel_error_overlay_unet.py) | [Aynı örneklerde paneller](make_same_cases_sam2unet_error_overlay.py) |

**Tekrar çalıştırma notu.** Depoda kaynak kodları, veri bölüm listeleri ve görüntü bazında sonuçlar bulunur. Görüntüler, eğitilmiş ağırlıklar, SAM2 kaynak paketi ve `sam2_hiera_l.yaml` yapılandırması ayrıca sağlanmalıdır. `sam2_hiera_large.pt` kodlayıcının başlangıç ağırlıklarını içerir. ISIC testinde kullanılan tam model dosyası `SAM2-UNet-best.pth` adını taşır. Mevcut `test.py` doğrudan CUDA çağrısı içerir.

## Yararlanılan çalışmalar

Bu projenin katkısı, mevcut iki mimarinin ortak ISIC veri bölümlerine uyarlanması, aynı görüntüler üzerinde değerlendirilmesi ve hataların vaka bazında incelenmesidir.

- Codella ve ark. · [ISIC 2018 yarışması ve görev tanımları](https://arxiv.org/abs/1902.03368)
- Ronneberger ve ark. · [U-Net](https://arxiv.org/abs/1505.04597) · [PyTorch uygulaması](https://github.com/milesial/Pytorch-UNet)
- Xiong ve ark. · [SAM2-UNet](https://arxiv.org/abs/2408.08870) · [Kaynak depo](https://github.com/WZH0120/SAM2-UNet) · [Özgün README ve atıf bilgileri](README-SAM2-UNet.md)
