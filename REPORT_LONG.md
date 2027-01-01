# Jamba2-3B-Turkish — Uzun Bağlam Attention Ablation Raporu

Yalnızca inference: ağırlık değişmedi, gradient yok, eğitim yok. Mamba katmanlarına dokunulmadı.
Yalnızca iki attention katmanı (L7, L21) önce tek tek, sonra birlikte sıfırlandı. Değerlendirme
16k, 32k, 64k ve 128k token'lık pencerelerde yapıldı. Önceki çalışmadaki 1024 token sınırı kalktı.

Ham sonuçlar: `results/longctx_{cpt,sft}_ckpt/results.{csv,json}`, özet: `results/summary_long.md`,
log: `results/run_long_all.log`.

## 1. Neden yeni bir forward yolu gerekti

- **HF tam-dizi forward 8 GB'a sığmıyor.** Native forward 4k'da 6.38 GiB kullanıyor, 8k'da OOM.
  128k'da yalnızca logits ~17 GB tutar.
- **HF Jamba parça parça (chunked) çalıştırılamıyor.** `cuda_kernels_forward` önceki Mamba
  durumunu yalnızca `seq_len == 1` iken kullanıyor. Daha uzun bir parça verilirse durum sessizce
  yok sayılıyor ve sonuç yanlış oluyor.

Çözüm `run_long_context.py` içinde, yalnızca çalışma anında uygulanan iki monkeypatch:

- `JambaMambaMixer.forward`: Parçalar arasında conv kuyruğunu (son 3 giriş) ve SSM durumunu
  taşıyor. Başlangıç durumu, aynı `selective_scan` kernel'ine 16 adımlık bir önek (B=birim vektör,
  C=0, çıktılar atılıyor) ile enjekte ediliyor. İlk parça HF ile birebir aynı yoldan geçiyor.
- `JambaSdpaAttention.forward`: Geçmiş parçaların K/V'sini GPU'da tutuyor. Geçmiş (maskesiz) ve
  mevcut parça (causal) iki ayrı efficient-attention çağrısıyla hesaplanıp log-sum-exp ile
  birleştiriliyor. Maskeli tek çağrıya göre 128k'da ~690 MiB daha az bellek, ~%22 daha hızlı.
- lm_head ve cross-entropy 1024 satırlık dilimlerle hesaplanıyor; logits hiçbir zaman tamamı
  bellekte tutulmuyor.

Checkpoint, model sınıfı ve eğitim kodu değişmedi. Ablation, önceki çalışmadaki aynı
`zero_branch` hook'u ile yapıldı.

### Doğruluk kontrolleri (`--verify`)

| kontrol | sonuç | eşik |
|---|---:|---:|
| fp32 Mamba modülü, parçalı ve tam, göreli hata | 8.6e-7 | 1e-4 |
| fp32 attention modülü, parçalı ve tam, göreli hata | 8.6e-7 | 1e-4 |
| 4096 token, native HF ve stream, baseline, chunk 2048 | \|Δ\| 4.7e-4 | 2e-3 |
| aynı, chunk 1000 | 8.6e-4 | 2e-3 |
| aynı, L7+L21 kapalı, chunk 2048 / 1000 | 9.0e-4 / 4.4e-5 | 2e-3 |
| önek paylaşımı ile yeniden hesaplama, [21] ve [7,21] | 0.0 | 0 |

Referans: HF native'in kendisi, aynı token'larda yalnızca dizi uzunluğu değişince token başına
ortalama 1.9e-2 sapıyor (bf16 gürültüsü). Stream yolunun sapması bu gürültünün içinde.

### Önek paylaşımı

Bir ablation, ilk kapatılan katmana kadar baseline ile aynı hesabı yapar. Baseline, L7 ve L21
girişlerini CPU'ya kaydediyor. `attention_L21` doğrudan L21'den, `attention_L07` ve
`attention_L07+L21` L7'den başlıyor. 4 değerlendirme ~2.75 tam forward maliyetinde. Sonucun
tam yeniden hesaplamayla bit-bit aynı olduğu doğrulandı (tablo, son satır).

## 2. Veri

Gerçek uzun Türkçe metinler, Vikikaynak'tan (`prepare_long_data.py`, revizyon id ve SHA-256
`data/long/manifest.json`'da). ≥131072 token olan 4 eser kullanıldı; her biri tam 131072
token'a kırpıldı:

| eser | ham token |
|---|---:|
| Nutuk | 513,115 |
| Girid Cezire Tarihi | 260,175 |
| Devlet Memurları Kanunu | 214,897 |
| Sevr Antlaşması | 136,372 |

Her bağlam uzunluğunda **aynı 524,288 token** değerlendiriliyor; yalnızca pencere boyu değişiyor
(16k'da 32 pencere, 128k'da 4 pencere). Böylece uzunluklar arası fark metin farkından değil,
bağlamdan geliyor.

Uyarılar:
- Girid ve Sevr Osmanlıca transliterasyon (arkaik dil); mutlak loss değerleri modern metinden
  yüksek olabilir.
- Bu metinler pretraining verisinde yer almış olabilir (contamination). Δ'lar yine anlamlı, ama
  mutlak loss iyimser olabilir.
- 4 eser, 2 tür (tarih/hukuk). Genelleme sınırlı.

## 3. VRAM ve performans

RTX 4060 Laptop 8 GB (Godot ~630 MiB tutuyordu), bf16, chunk 2048.

| mod | bağlam | tok/s | tepe VRAM |
|---|---:|---:|---:|
| HF native | 4k | 2162 | 6.38 GiB |
| HF native | 8k | — | OOM |
| stream | 16k | 1975 | 6.43 GiB |
| stream | 32k | 1901 | 6.45 GiB |
| stream | 64k | 1771 | 6.48 GiB |
| stream | 128k | 1602 | 6.54 GiB |

- Ağırlıklar 5.69 GiB. 128k'nın ek maliyeti ~0.85 GiB, çoğu attention K/V önbelleği
  (2 katman × 128k × 1 KV head × 128 × bf16 × K+V ≈ 128 MiB) ve aktivasyonlar.
- 16k'dan 128k'ya hız %19 düşüyor: attention n² maliyeti, ama 26 Mamba katmanı lineer
  olduğundan toplamda baskın değil.
- Chunk boyu: 1024 / 2048 / 4096 neredeyse aynı hız (1929 / 1940 / 1958 tok/s); 8192 OOM.

Tüm koşu süresi (verify + profil + 2 checkpoint × 4 uzunluk × 4 deney = 32 değerlendirme):
~1 sa 55 dk. Checkpoint başına ~53 dk.

**Süre sorusuna cevap.** Önceki tarama 340 değerlendirmeydi (85 deney × 4 koşu), her biri
1024 token'lık paketlerle 27–60 s. Burada 32 değerlendirme var ama her biri 524k token
işliyor; zamanın ~%61'i GEMM (ağırlık × aktivasyon), yani token sayısıyla lineer. Önek
paylaşımı olmadan ~%45 daha uzun sürerdi. Daha hızlı yapmanın tek ciddi yolu token sayısını
azaltmak (örn. eser başına 1 pencere).

## 4. Sonuçlar

Δ = attention sıfırlanmış loss − baseline loss (nat/token), aynı token'larda.

### 4.1 Bağlam uzunluğuna göre

**CPT**

| bağlam | baseline | Δ L7 | Δ L21 | Δ L7+L21 | L7 + L21 toplamı |
|---:|---:|---:|---:|---:|---:|
| 1k (önceki, FineWeb) | — | +0.063 | +0.159 | — | — |
| 16k | 2.494 | +0.420 | +0.559 | +0.939 | 0.978 |
| 32k | 2.530 | +0.515 | +0.588 | +1.179 | 1.103 |
| 64k | 2.606 | +0.441 | +0.582 | +1.179 | 1.022 |
| 128k | 2.676 | +0.391 | +0.595 | +1.186 | 0.986 |

**SFT**

| bağlam | baseline | Δ L7 | Δ L21 | Δ L7+L21 | L7 + L21 toplamı |
|---:|---:|---:|---:|---:|---:|
| 16k | 2.441 | +0.413 | +0.649 | +1.005 | 1.062 |
| 32k | 2.477 | +0.535 | +0.688 | +1.313 | 1.223 |
| 64k | 2.543 | +0.527 | +0.715 | +1.420 | 1.242 |
| 128k | 2.626 | +0.510 | +0.737 | +1.528 | 1.247 |

![CPT](results/plots/longctx_cpt_ckpt_lengths.png)
![SFT](results/plots/longctx_sft_ckpt_lengths.png)

### 4.2 Pencere içi konuma göre (128k pencere)

| konum | CPT baseline | CPT Δ L7 | CPT Δ L21 | CPT Δ ikisi | SFT baseline | SFT Δ L7 | SFT Δ L21 | SFT Δ ikisi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–1k | 2.604 | +0.143 | +0.340 | +0.455 | 2.636 | +0.143 | +0.354 | +0.478 |
| 1k–4k | 2.554 | +0.217 | +0.465 | +0.599 | 2.585 | +0.214 | +0.501 | +0.637 |
| 4k–16k | 2.634 | +0.399 | +0.485 | +0.892 | 2.554 | +0.410 | +0.600 | +0.975 |
| 16k–32k | 2.517 | +0.593 | +0.616 | +1.388 | 2.455 | +0.640 | +0.745 | +1.598 |
| 32k–64k | 2.713 | +0.378 | +0.560 | +1.138 | 2.648 | +0.536 | +0.716 | +1.489 |
| 64k–128k | 2.712 | +0.358 | +0.639 | +1.253 | 2.674 | +0.503 | +0.788 | +1.691 |

![CPT konum](results/plots/longctx_cpt_ckpt_buckets.png)
![SFT konum](results/plots/longctx_sft_ckpt_buckets.png)

Not: konumlar arası mutlak baseline farkı kısmen metin içeriğinden gelir (her konum aralığı
farklı metin parçası). Konum içindeki Δ'lar ise aynı token'larda olduğundan doğrudan
karşılaştırılabilir.

### 4.3 Yorum

- **Attention uzun bağlamda belirleyici.** 1k'da iki attention katmanı tek tek +0.06 / +0.16
  Δ veriyordu; 16k+ pencerelerde +0.4–0.7. Konum tablosu bunu doğruluyor: aynı 128k pencere
  içinde ilk 1k token'da Δ L7 +0.14, 16k–32k'da +0.59–0.64. Uzun mesafeli bilgiyi Mamba değil,
  attention taşıyor.
- **L21, L7'den daha önemli** — her uzunlukta, her konumda, iki checkpoint'te de. 1k
  sonucuyla aynı sıra.
- **Birlikte çıkarma ≥ toplam (32k+).** 16k'da etki toplamın biraz altında (biri diğerinin
  işini kısmen yapıyor). 32k ve üstünde toplamın üstüne çıkıyor; SFT 128k'da +1.53 ve toplam
  1.25. Uzun bağlamda iki katman birbirini telafi ediyor: biri kalınca uzak bilgi kısmen
  taşınabiliyor, ikisi gidince tamamen kayboluyor.
- **Model ~32k'dan sonra uzun bağlamı iyi kullanamıyor.** Baseline loss konuma göre 16k–32k'ya
  kadar düşüyor (CPT 2.60 → 2.52, SFT 2.64 → 2.45), sonra 32k+ konumlarda yükseliyor
  (~2.71 / ~2.65). Pencere ortalaması da 16k'dan 128k'ya artıyor (CPT 2.49 → 2.68). Aynı
  token'lara daha fazla bağlam verilince loss yükselmesi bir bozulma işareti. Sebep büyük
  ihtimalle eğitim bağlam uzunluğu: CPT seq_len 1024 ile yapıldı; uzun bağlam yeteneği temel
  modelden geliyor ve 32k+ konumlarda zayıf. (İçerik farkı da katkıda bulunabilir; kesin
  ayrım için uzunluk başına konum-eşlenik karşılaştırma gerekir.)
- **SFT attention'a CPT'den daha bağımlı.** SFT'nin Δ'ları her uzunlukta daha büyük ve farkı
  bağlamla açılıyor (128k ikisi birden: +1.53 / +1.19). SFT'nin baseline'ı da uzun bağlamda
  CPT'den biraz daha iyi (128k: 2.626 / 2.676). SFT uzun bağlam kullanımını attention
  üzerinden güçlendirmiş görünüyor.

## 5. Sınırlamalar

- Ölçü yalnızca loss. Görev doğruluğu (örn. needle-in-a-haystack, uzun belge QA) ölçülmedi.
- Sıfırlama ablation'ı; mean ablation daha yumuşak sonuç verir. Δ'lar üst sınır.
- 4 eser, 2 tür, kısmen arkaik dil, olası contamination.
- bf16 sayısal gürültü token başına ~2e-2, ortalamada ~1e-3; raporlanan Δ'lar bunun çok
  üstünde.

## 6. Yeniden üretme

```bash
conda activate jamba_ablation
python ablation/prepare_long_data.py                      # Vikikaynak, data/long/
python ablation/run_long_context.py --checkpoint cpt --verify
python ablation/run_long_context.py --checkpoint cpt --profile
PY=python bash ablation/run_long_all.sh                    # verify + profil + cpt + sft + rapor, ~2 sa
python ablation/report_long.py                             # yalnızca tablolar/grafikler
```
