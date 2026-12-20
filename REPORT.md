# Jamba2-3B-Turkish — Architecture Ablation Raporu

Yalnızca inference yapıldı: ağırlık değişmedi, gradient hesaplanmadı, eğitim yok. Bileşenler
forward hook ile devre dışı bırakıldı; her deneyden sonra hook'lar kaldırıldı ve kaldırıldığı
doğrulandı.

Ham sonuçlar: `results/<run>/results.{csv,json}`, birleşik `results/all_results.csv`,
özet tablolar `results/summary.md`, grafikler `results/plots/`.

## 1. Ortam

| bileşen | sürüm | neden |
|---|---|---|
| Python | 3.11 | mamba/causal-conv1d hazır wheel'leri cp311 |
| torch | 2.5.1+cu121 | CUDA 12.1 runtime torch wheel'i içinde; sistem CUDA'sına bağlı değil (driver 595 / CUDA 13.2 geriye uyumlu) |
| mamba-ssm | 2.2.4 (cu12torch2.5 wheel) | derleme yok; `selective_scan_fn` GPU'da çalıştırılarak doğrulandı |
| causal-conv1d | 1.5.0.post8 (cu12torch2.5 wheel) | aynı; `causal_conv1d_fn` doğrulandı |
| transformers | 4.57.6 | SFT reposunun pin'i; SFT checkpoint bu sürümle kaydedildi. CPT checkpoint 4.56.1 ile kaydedildi, 4.57.6'da kayıpsız yüklendi (HF loss = bizim loss, fark 3.5e-8) |

- Kurulum: `ablation/setup_env.sh` (`environment.yml`).
- `accelerate` eklenmedi. Model CPU'ya yüklenip `.to("cuda")` yapılıyor.
- Conda `defaults` kanalı ToS onayı istedi. ToS kullanıcı adına kabul edilmedi. Bunun yerine
  `CONDA_CHANNELS=conda-forge CONDA_DEFAULT_CHANNELS=https://conda.anaconda.org/conda-forge`
  ile yalnızca conda-forge kullanıldı.
- Donanım: RTX 4060 Laptop 8 GB. Model bf16 halinde 5.69 GiB yer tutuyor. Tepe kullanım:
  cpt_val koşularında 6.50 GiB, sft_val koşularında 6.35 GiB.

## 2. Mimari (`inspect_architecture.py`, `results/architecture.csv`)

- 28 decoder layer. Attention yalnızca L7 ve L21'de (offset 7, period 14); kalan 26 layer Mamba.
- `num_experts=1`: her layer'da dense SwiGLU MLP var, MoE yok.
- hidden 2560, MLP 8192, 20 head / 1 KV head. Mamba: d_state 16, d_conv 4, expand 2.
- Vocab 69,632; embedding ve lm_head bağlı (tied). Toplam 3.04 B parametre.
- Modül başına parametre: Mamba mixer 41.2 M, Attention 13.8 M, MLP 62.9 M.
- Layer pre-norm yapıda:

  ```
  h   = x + mixer(input_layernorm(x))
  out = h + feed_forward(pre_ff_layernorm(h))
  ```

## 3. Yöntem

### Hook'lar

| deney | hook | etkisi |
|---|---|---|
| attention_LXX / mamba_LXX | mixer çıktısı → `zeros_like` (tuple'ın diğer elemanları korunur) | `h = x` |
| mlp_LXX | feed_forward çıktısı → 0 | `out = h` |
| layer_LXX | decoder layer çıktısı → girişi (`(args[0],) + output[1:]`) | `out = x` |

Residual yol ve norm'lar korunuyor. Sıfırlanan şey yalnızca residual'a eklenen dal.

### Doğrulama (`run_ablation.py --verify`; CPT ve SFT'de geçti)

1. HF'nin kendi loss'u ile bizim loss eşit: fark CPT'de 3.5e-8, SFT'de 2.4e-8.
2. 84 hedefin hepsine identity hook takıldı. Loss bit düzeyinde aynı kaldı.
3. Mixer ve MLP birlikte sıfırlanınca sonuç layer bypass ile aynı çıktı (L0 ve L7'de denendi).
4. Mixer sıfırken layer çıktısı `x + ffn(norm(x))` ile örtüşüyor (max hata 9.8e-4, bf16 düzeyi).
5. Hook'lar kaldırıldıktan sonra baseline birebir aynı. Her koşunun sonunda baseline yeniden
   ölçüldü; dört koşuda da drift = 0.0.

### Veri: train/val ayrımı

| set | kaynak | loss | token |
|---|---|---|---|
| cpt_val | FineWeb-2 `tur_Latn` **test** split. Seed 42, 3000 doküman. CPT `pack_and_tokenize` ile 1024'lük paketler, ilk 128 paket kullanıldı. | causal next-token, tüm token'lar | 130,944 |
| sft_val | 4 onaylı SFT kaynağından eğitimde kullanılmamış satırlar, toplam 548. SFT `convert_to_messages` ve `apply_sft_template` ile işlendi. | yalnızca assistant token'ları (prompt = -100) | 80,399 |

- Pad ve -100 etiketleri loss'a girmiyor.
- Her deney aynı örnek, aynı tokenization, aynı seq_len (1024) ve aynı batch düzeniyle koştu.
- sft_val, mixture'daki prompt'larla ve gold set ile (tam eşleşme + fuzzy) kesişmeyecek
  şekilde seçildi. Onaylı alt kümenin SHA'sı manifest ile eşleşiyor.
- **Uyarı:** CPT verisinin manifest'i yok (mC4/OSCAR + FineWeb-Edu). FineWeb-2 test ile web
  kaynaklı bir örtüşme dışlanamıyor. Mutlak loss iyimser olabilir. Deltalar arası
  karşılaştırma bundan etkilenmez.

### Koşular

İki checkpoint, iki veri setinde, toplam 4 koşu. Her koşuda 85 deney var: 1 baseline,
2 attention, 26 mamba, 28 MLP ve 28 layer.

| checkpoint | val | baseline loss | ppl |
|---|---|---:|---:|
| CPT (9524af9e) | cpt_val | 1.9599 | 7.10 |
| SFT-v1 (LoRA merge) | cpt_val | 1.9874 | 7.30 |
| CPT | sft_val | 1.6921 | 5.43 |
| SFT-v1 | sft_val | 1.3207 | 3.75 |

SFT checkpoint'i, CPT dağılımında yalnızca +0.028 nat kaybediyor. Sohbet verisinde ise
−0.371 nat kazandırıyor.

## 4. Bulgular

### 4.1 En kritik bileşenler

Sıralama dört koşuda da neredeyse aynı. Aşağıdaki değerler CPT checkpoint'i ve cpt_val
içindir; Δ birimi nat/token.

| sıra | deney | Δ loss | ppl (baseline 7.10) |
|---:|---|---:|---:|
| 1 | layer_L00 | +2.948 | 135.4 |
| 2 | mamba_L00 | +2.167 | 62.0 |
| 3 | mlp_L00 | +1.456 | 30.4 |
| 4 | layer_L01 | +1.244 | 24.6 |
| 5 | layer_L27 | +0.971 | 18.8 |
| 6 | mlp_L01 | +0.871 | 17.0 |
| 7 | layer_L20 | +0.769 | 15.3 |
| 8 | layer_L02 | +0.746 | 15.0 |
| 9 | layer_L22 | +0.678 | 14.0 |
| 10 | mlp_L27 | +0.590 | 12.8 |

- **L0 tek başına modelin temeli.** Mamba L0'ın çıkarılması perplexity'yi 7'den 62'ye
  çıkarıyor. Embedding'den gelen sinyali ilk işleyen bu katman.
- **Uç katmanlar kritik.** Katman bandı başına ortalama layer-bypass Δ:

  | bant | CPT/cpt_val | SFT/sft_val |
  |---|---:|---:|
  | 0–2 | 1.65 | 1.70 |
  | 3–7 | 0.17 | 0.12 |
  | 8–18 | 0.07 | 0.06 |
  | 19–27 | 0.58 | 0.52 |

- **Uç katmanlarda MLP mixer'dan daha önemli.** Örnekler (mixer / MLP Δ): L1 0.32 / 0.87,
  L21 0.16 / 0.29, L27 0.24 / 0.59. Bunun tek istisnası L0.
- **L21 attention, L7 attention'dan önemli:** 0.159'a karşı 0.063 (CPT/cpt_val).
  Parametre başına bakılırsa attention verimli. 13.8 M parametreyle +0.16 Δ veriyor.
  Orta bölgedeki Mamba mixer'lar ise 41 M parametreyle +0.02–0.05 Δ veriyor.

### 4.2 Beklenenden az katkı verenler

- **Orta katmanlar (L8–L18).** Hem Mamba mixer hem MLP tek başına çıkarıldığında Δ
  0.02–0.05 nat. Örnekler: mlp_L14 +0.020, mamba_L15 +0.020, mamba_L14 +0.021. Bütün layer
  çıkarıldığında bile en düşük değer L14'te +0.035. Bu bant yaklaşık 11 × 104 M ≈ 1.15 B
  parametre içeriyor ve tek tek çıkarıldığında perplexity 7.10'dan en fazla ~7.6'ya çıkıyor.
- **L7 attention** (+0.06) tek global attention'lardan biri olmasına rağmen ortalama bir
  Mamba katmanı kadar katkı veriyor. SFT'den sonra sft_val'de katkısı daha da düşüyor
  (0.094 → 0.051).
- **Negatif Δ.** Yalnızca CPT checkpoint'inde, sft_val üzerinde görüldü: mlp_L06 −0.034,
  mlp_L07 −0.027, mamba_L12 −0.018, mlp_L13 −0.007. Yani bu modüller kaldırıldığında CPT
  modeli sohbet formatında biraz daha iyi tahmin yapıyor. SFT checkpoint'inde bu dört
  değerin hepsi pozitif. Örneğin SFT'de mlp_L06 +0.135, layer_L06 +0.188. LoRA bu modülleri
  sohbet görevine yeniden yönlendirmiş görünüyor. L6 SFT ile en çok önem kazanan katman.

Önemli not: bunlar **tek bileşenli** ablation sonuçları. Etkiler toplamsal değil. Örneğin
L0'da mixer + MLP Δ toplamı 3.62, layer bypass Δ'sı 2.95. Birden fazla orta katmanı
birlikte çıkarmak bu sonuçlardan çıkarsanamaz. Pruning kararı için çoklu ablation ve kısa
bir recovery fine-tune gerekir; bu çalışmanın kapsamı dışında.

### 4.3 CPT ve SFT karşılaştırması

84 deneyin Δ sıralaması için Spearman korelasyonları:

| karşılaştırma | ρ |
|---|---:|
| CPT ckpt ve SFT ckpt, cpt_val | 0.998 |
| CPT ckpt ve SFT ckpt, sft_val | 0.921 |
| cpt_val ve sft_val, SFT ckpt | 0.984 |
| pilot (16 paket) ve tam koşu (128 paket) | 0.996 |

- SFT (LoRA r16, merge) katman önem yapısını korumuş. Değişiklik lokal ve sohbet
  dağılımında görünür (L6, L7 attention, L9–L13 MLP).
- 16 paketlik pilot sıralamayı zaten yakalamıştı. Ucuz bir tarama için yeterli.

## 5. Olaylar ve sınırlamalar

- **Uyku modu.** Tarama sırasında laptop 21 dk uykuya geçti. CUDA bağlamı askıda kaldı.
  Süreç sonlandırıldı ve CUDA smoke test ile yeniden doğrulandı. Ardından `run_all.sh`'a iki
  şey eklendi: `systemd-inhibit` (uyku kilidi) ve tamamlanmış koşuları atlama mantığı.
  Bitmiş koşulara dokunulmadı. Yarım kalan koşu baştan çalıştırıldı.
- Ölçü yalnızca loss/perplexity. Görev doğruluğu ve üretim kalitesi ölçülmedi.
- Değerlendirme seq_len 1024 ile yapıldı. Uzun bağlamda attention katmanlarının rolü daha
  büyük olabilir. 1024 token'da Mamba kısa bağlamı büyük ölçüde tek başına taşıyabiliyor.
- Sıfırlama ablation'ı ortalama-değer (mean) ablation'ına göre daha serttir. Δ değerleri
  "bileşen yoksa" senaryosunun üst sınırı sayılmalı.

## 6. Yeniden üretme

```bash
bash ablation/setup_env.sh                         # env + kernel smoke test
python ablation/prepare_eval_data.py               # data/cpt_val.jsonl, data/sft_val.jsonl
python ablation/run_ablation.py --checkpoint cpt --dataset cpt --verify --limit 8
PY=$CONDA_PREFIX/bin/python ablation/run_all.sh    # 4 koşu (~5.5 saat, 4060) + report.py
```
