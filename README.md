# Mini-GPT-TR

**Sıfırdan geliştirilmiş bir Türkçe dil modeli ve karakter seviyesi ile BPE tokenizasyonunun kontrollü karşılaştırması**

![tests](https://github.com/ozlemharmanci/mini-gpt-tr/actions/workflows/tests.yml/badge.svg)
[![Demo](https://img.shields.io/badge/canl%C4%B1%20demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/ozlemharmanci/mini-gpt-tr)
[![Model](https://img.shields.io/badge/a%C4%9F%C4%B1rl%C4%B1klar-Hugging%20Face-orange)](https://huggingface.co/ozlemharmanci/mini-gpt-tr)

Bu proje, PyTorch ile sıfırdan geliştirilmiş ~11M parametreli bir GPT modelini ve bu model üzerinde yürütülen 12 kontrollü deneyi içermektedir. Araştırma sorusu şudur: Türkçe gibi eklemeli bir dilde, küçük ölçekli bir model için karakter seviyesi tokenizasyon mu, yoksa BPE (Byte Pair Encoding) mi daha iyi sonuç verir? Bulgular, cevabın veri boyutuna bağlı olduğunu ve eşit adım sayısına dayalı yaygın karşılaştırma yönteminin farkı olduğundan büyük gösterdiğini ortaya koymaktadır.

**Canlı demo:** [huggingface.co/spaces/ozlemharmanci/mini-gpt-tr](https://huggingface.co/spaces/ozlemharmanci/mini-gpt-tr) (model, sunucu gerektirmeden tamamen tarayıcıda çalışır)

![Mini-GPT-TR tarayıcı demosu](assets/demo.png)

## Temel Bulgular

![Veri boyutuna göre karakter ve BPE](assets/scaling.png)

1. **1M karakterin altında karakter seviyesi daha iyi.** Bu sonuç iki farklı derlemde (Ömer Seyfettin hikâyeleri ve Wikipedia) tekrarlandı.
2. **Veri büyüdükçe BPE öne geçiyor ve fark açılıyor:** 1M'de +0.032, 5M'de −0.024, 20M'de −0.041 (karakter başına loss farkı).
3. **Aynı adım sayısında yapılan karşılaştırma bu farkı ~3 kat abartıyor.** 20M'de fark ilk ölçümde 0.122 çıktı; karakter modeline BPE kadar metin gösterildiğinde 0.041'e indi.

| Eğitim verisi | Karakter (5k adım) | Karakter (eşit hesaplama, 10k adım) | BPE-512 (5k adım) | Gerçek fark |
|---|---|---|---|---|
| 1M karakter | **1.625** | **1.625** | 1.657 | +0.032 |
| 5M karakter | 1.389 | 1.331 | **1.307** | −0.024 |
| 20M karakter | 1.321 | 1.240 | **1.199** | −0.041 |

*Karakter başına val loss; düşük değer daha iyi. 1M'de iki model de erken durduğu için hesaplama farkı sonucu etkilemedi.*

---

## Araştırma Süreci

Deneyler, her biri bir öncekinin ortaya koyduğu soruyu yanıtlayacak şekilde aşamalı olarak tasarlanmıştır.

### 1. Baseline: Bigram ve Transformer

İlk model, sadece bir önceki karaktere bakan bir **bigram** modeliydi. Val loss 2.49 ile Türkçeye benzeyen ama Türkçe olmayan metinler üretiyordu:

```
— İstçtarmdabizlas'in ap suhire, İstislayuğiocuyenaltir Müylededak, berıköş...
```

Aynı veriyle eğitilen 10.8M parametreli Transformer val loss'u **1.447**'ye, perplexity'yi ~12'den ~4.2'ye indirdi. Kelimeler artık gerçek Türkçeydi:

```
— Her güldü. "Ama, istersen..." dedi. Yavaş yavaş yürüyorum. Başımı kesildim.
Dizlerimi açtım. Ve tüfek, ayaklarımın arasında yeşil karartılarından çıkmaz...
```

Model kökleri ve ekleri kendisi ayırt etmeyi öğrenmişti ("yürüyorum", "ayaklarımın"), ama 2000. adımdan sonra **ezberlemeye** başladı: train loss 0.33'e inerken val loss 1.95'e çıktı.

### 2. Düzenlileştirme ve Model Boyutu

İki yol denendi: daha fazla dropout ve üç kat küçük bir model.

![Ömer Seyfettin deneyleri](assets/experiments.png)

| Deney | Parametre | En iyi val loss | Ezberleme başladığı adım |
|---|---|---|---|
| Transformer, dropout 0.2 | 10.8M | 1.447 | 2000 |
| Transformer, dropout 0.3 | 10.8M | **1.430** | 3000 |
| Küçük Transformer | ~3.2M | 1.439 | 3500 |

Dropout ezberlemeyi geciktirdi, küçük model aynı sonucu 2.4 kat daha hızlı verdi. Ama asıl dikkat çeken şuydu: **Birbirinden çok farklı üç ayar aynı seviyede (1.43–1.45) takıldı.** Sorun modelde değil, verideydi: 64 hikâyeden (677 bin karakter) öğrenilebilecek olan öğrenilmişti.

### 3. Küçük Veride BPE Tokenizasyonu

Sıfırdan yazılan BPE tokenizer'ın ilk birleştirmeleri, hiçbir dil bilgisi verilmeden Türkçe ekleri ortaya çıkardı: `lar` 19. birleştirmede, `di`, `ın`, `ak` ilk 20'de.

```
gelemeyeceklermiş → g · e · le · m · eye · cek · ler · miş
```

Ancak BPE ile eğitilen model karakter başına **1.485**'te kaldı ve 1250. adımda ezberlemeye başladı. Aynı metin yarı sayıda token'a dönüşünce model her token'ı daha az örnekle öğrenmek zorunda kalıyordu.

İki modelin hataları da farklı türdendi:

| | Karakter modeli | BPE modeli |
|---|---|---|
| Hatalı kelimeler | "arkadaşi", "yapayacaksın", "bekledidi" | "darbağı", "Yüdü", "teeslim" |
| Hata türü | **Ek zincirinde** kayboluyor | Ekler doğru, **kökler** bozuk |

### 4. Veri Ölçeklendirme Deneyi

Önceki bulgular, veri boyutunun belirleyici olduğuna işaret ediyordu. Bunu test etmek için Türkçe Wikipedia'dan iç içe üç eğitim seti (1M ⊂ 5M ⊂ 20M karakter) ve hiçbirinde kullanılmayan maddelerden oluşan sabit bir val seti hazırlandı. Her iki tokenizer da 20M'lik setten bir kez oluşturuldu; deneyler arasında sadece veri miktarı değişti.

İlk sonuç açıktı: 5M'de BPE 0.082, 20M'de 0.122 farkla öndeydi.

### 5. Hesaplama Eşitlemeli Kontrol Deneyi

Loglarda iki şey dikkat çekti: Karakter modelleri hâlâ iyileşiyordu ve iki model aynı adım sayısında **farklı miktarda metin** görmüştü:

```
Her iki model: 5000 adım × 64 batch × 256 token = 82M token
Karakter     : 82M token = 82M karakter
BPE          : 82M token ≈ 170M karakter   (token başına ~2.1 karakter)
```

Karakter modelleri 10.000 adımla yeniden eğitilerek eşit hesaplama sağlandı. Fark 5M'de 0.082'den **0.024**'e, 20M'de 0.122'den **0.041**'e indi. BPE'nin avantajı gerçek ve veriyle büyüyor, ama kontrol yapılmadan raporlansaydı yaklaşık üç kat abartılmış olacaktı.

Kalan avantajın en olası açıklaması bağlam uzunluğu: 256 token, BPE'de ~530 karaktere karşılık geliyor; model geriye doğru iki kat daha uzağı görüyor.

---

## Örnek Çıktılar

### Model Karşılaştırması

İki modele aynı başlangıç metni verildiğinde:

> **Başlangıç:** *Derviş Hasan birdenbire durdu.*
>
> **Ömer Seyfettin modeli:** Yine hatırladı. Beyaz yarım saat eser kalırlar, sakallı hepsini mana aldırdı. Karşısına çıktı. [...] Başını kaldırdı. Ortadaki yavaş yavaş yavaş yavaş gözlerinin şiştiği ağaçlarını uzattı. Bir delikanlık meçhul vardı.
>
> **Wikipedia modeli:** 2011-2013 sezonunda genel sezonu ligde grubuna geri dönme başlayan ligde mücadele etmiştir. 2023-22 sezonunda Veren, Premier League'de ilk grupta geçirdiği maçlarda da ligde mücadele etmiştir.

Edebi bir cümle, ansiklopedi modelinin eğitim verisinde neredeyse hiç geçmediği için model en tanıdık kalıplarından birine, bir futbol maddesine kaçıyor. Kulağa makul gelen ama tamamen uydurma bu "bilgiler", büyük dil modellerindeki halüsinasyonun küçük ölçekli bir örneği.

### Temperature Etkisi

Ömer Seyfettin modeli, başlangıç metni *"— Ne yapayım?"*:

| Temperature | Çıktı |
|---|---|
| 0.3 | — Hayır, benim yapacağım. — Hayır, benim geleceğim. — Hayır, bu adam ölümden kalenin başında bir şey değil. |
| 1.2 | Bu burada yaslanmıştı. Gözlerce şaşkın bir şey yedi; meşrum pek hazinimi Gördüler. |

Düşük temperature'da model en olası kelimeye ("Hayır") kilitlenip döngüye giriyor; yüksek temperature'da çeşitlilik artıyor ama yazım bozuluyor.

---

## Veri Hazırlama

Temizleme kuralları, veri incelenerek tespit edilen sorunlara göre belirlenmiştir.

- **Kayıp dipnotlar.** Ömer Seyfettin derleminin karakter frekanslarında 238 kez geçen bir `↑` işareti vardı. Bu, Vikikaynak'taki dipnot listesinin geri dönüş oku çıktı: Kelime açıklamaları ("kaftan", "süslü, mücevherli") ve kaynakça satırları hikâyelerin sonuna karışmıştı. Çözüm, "Dipnotlar" ya da "Kaynakça" başlığından sonrasını tamamen kesmekti.
- **Ham veriyi saklamak.** İlk sürüm temizlenmiş metni kaydediyordu; her kural değişikliği 64 sayfanın yeniden indirilmesi demekti. Ham HTML'i saklayıp temizliği ayrı bir adıma taşımak, sonraki tüm denemeleri saniyelere indirdi.
- **973 karakterden 98'e.** Wikipedia'da Kiril, Yunan, Arap harfleri ve matematik sembolleri vardı. Karakter seviyesi bir model, birkaç kez geçen bir karakteri öğrenemez. İzin verilen karakter listesi dışındaki karakterlerin oranı %2'yi aşan paragraflar atıldı.
- **Şablon maddeler.** İncelenen Wikipedia maddelerinin **%67'si** 1000 karakterden kısaydı ("X, Y iline bağlı bir köydür"). Bunlar atılmasaydı model şablon ezberleyecekti. Atılmalarına rağmen Wikipedia modeli bu kalıbı yine de öğrendi: *"...köyün Türkiye'nin bağlı bir köy olarak 1989 yılında kurulmuştur."*

| | Ömer Seyfettin | Türkçe Wikipedia |
|---|---|---|
| Kaynak | Vikikaynak, MediaWiki API | `wikimedia/wikipedia`, 20231101.tr |
| Boyut | 64 hikâye, 677 bin karakter | 1M / 5M / 20M eğitim + 1M val |
| Karakter sözlüğü | 95 | 98 |
| Lisans | Kamu malı | CC BY-SA 4.0 |

---

## Model Mimarisi ve Tokenizasyon

Decoder-only Transformer ([`src/model.py`](src/model.py)): 6 katman, 6 attention head, 384 boyutlu gömme, 256 token bağlam. Karakter sürümü 10.8M, BPE-512 sürümü 11.1M parametre. AdamW (lr 3e-4), batch 64, bfloat16 karma hassasiyet, val loss'a göre erken durdurma. Eğitimler RTX 4060 Laptop GPU'da deney başına 8–42 dakika sürdü.

İki tokenizer da sıfırdan yazıldı:
- [`CharTokenizer`](src/tokenizer.py): Her karakter bir token; sözlükte olmayan karakterler atlanır.
- [`BPETokenizer`](src/bpe_tokenizer.py): Metni önce kelimelere böler, birleştirmeleri kelime frekansları üzerinden öğrenir. Bu, birleştirmelerin kelime sınırını aşmasını önlüyor ve eğitimi 20M karakterde dakikalar seviyesine indiriyor.

Aynı algoritma, farklı veriyle farklı parçalar öğreniyor:

| Kelime | Ömer Seyfettin BPE'si | Wikipedia BPE'si |
|---|---|---|
| geliyorum | g · el · iyor · um | **gel** · iy · or · um |
| Türkiye'nin | – | **Türk** · iye · **'nin** |
| Erken öğrenilen tam kelime | `' adam'` | `' olan'` |

---

## Tarayıcıda Çıkarım (Canlı Demo)

Demo, statik bir web sayfası olarak yayınlanmaktadır. Model, kullanıcının tarayıcısında [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) ile çalışır; hiçbir metin sunucuya gönderilmez.

**Tasarım gerekçesi.** İlk plan bir Gradio uygulamasıydı ([`app.py`](app.py), yerelde çalışıyor). Ancak Hugging Face'in ücretsiz katmanında Gradio uygulaması barındırmak artık mümkün değil. Modeli tarayıcıya taşımak hem bu engeli kaldırdı hem de projeye bir model dağıtımı aşaması ekledi.

**Sağdan doldurma.** ONNX modeli sabit 256 uzunlukla çalışıyor; kısa girdiler sağdan sıfırla dolduruluyor ve sadece son gerçek pozisyonun çıktısı okunuyor. Bu, causal mask sayesinde güvenli: bir pozisyon kendisinden sonrasını göremez. Bu özellik hem bir birim testiyle ([`test_causal_mask`](tests/test_model.py)) hem de dışa aktarılan ONNX modeli üzerinde (fark ~4e-6) doğrulandı.

**int8 quantization.** Ağırlıklar 32 bitten 8 bite indirildi. Kalite kaybı, iki sürüm val setinin aynı parçaları üzerinde ölçülerek kontrol edildi:

| Model | Boyut | Kalite kaybı | Tarayıcıda hız |
|---|---|---|---|
| Ömer Seyfettin | 53.5 → **13.7 MB** | +0.09% | 6.2 → **7.2** token/sn |
| Wikipedia | 54.8 → **14.0 MB** | +0.01% | 4.9 → **9.6** token/sn |

Tarayıcıdaki tokenizer'lar Python sürümlerinin JavaScript'e birebir çevirisi ([`web/app.js`](web/app.js)) ve aynı sözlük dosyalarını kullanıyor.

---

## Kurulum ve Kullanım

```bash
git clone https://github.com/ozlemharmanci/mini-gpt-tr.git
cd mini-gpt-tr
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # GPU yoksa: .../whl/cpu
pip install -r requirements.txt
```

| Amaç | Komut |
|---|---|
| Ömer Seyfettin verisi | `python -m scripts.fetch_data` |
| Tokenizer'lar | `python -m src.tokenizer` · `python -m src.bpe_tokenizer` |
| Wikipedia verisi (~340 MB) | `python -m scripts.fetch_wiki` · `python -m scripts.build_wiki_tokenizers` |
| Eğitim | `python -m src.train --name dropout03 --dropout 0.3` |
| Tüm Wikipedia deneyleri | `.\scripts\run_wiki_experiments.ps1` · `.\scripts\run_control_experiments.ps1` |
| Grafikler | `python -m scripts.plot_loss` · `python -m scripts.plot_scaling` |
| Metin üretme | `python -m src.generate --ckpt experiments/dropout03/best.pt --prompt "Derviş Hasan"` |
| Yerel arayüz | `python app.py` |
| Testler | `python -m pytest -v` |

Eğitilmiş ağırlıklar: [huggingface.co/ozlemharmanci/mini-gpt-tr](https://huggingface.co/ozlemharmanci/mini-gpt-tr). Her deneyin eğitim logu ve özeti `experiments/` klasöründe yer almaktadır.

### Proje Yapısı

```
src/          model, tokenizer'lar, veri, eğitim, üretim
scripts/      veri hatları, deney scriptleri, grafikler, ONNX, yükleme
tests/        14 birim testi (her push'ta GitHub Actions ile çalışır)
web/          tarayıcı demosu
experiments/  deney logları ve özetleri
```

---

## Kısıtlar

- **Her deney tek seed ile çalıştırıldı.** 0.01–0.03 mertebesindeki farklar rastlantı sınırında olabilir. Ana bulguyu destekleyen şey tek bir farkın büyüklüğü değil, üç veri boyutunda tutarlı bir eğilim ve iki derlemde tekrarlanan sonuç.
- **Tek bir BPE sözlük boyutu (512) denendi.** Daha büyük sözlüklerle kesişme noktası değişebilir.
- **20M deneylerindeki modeller henüz yakınsamamıştı.** Daha uzun eğitimde mutlak değerler değişir; eğilimin korunup korunmadığı açık bir soru.
- **Ölçek küçük.** Sonuçlar ~10M parametre ve ≤20M karakter için geçerli; büyük modellere doğrudan genellenemez.
- **Wikipedia ve Ömer Seyfettin sonuçları mutlak değer olarak karşılaştırılmamalı;** derlemler farklı.

## Gelecek Çalışmalar

- Birden fazla seed ile güven aralıklarının hesaplanması
- 2048 ve 8192 token'lık BPE sözlükleriyle kesişme noktasının yeniden incelenmesi
- Türkçe morfolojisine duyarlı tokenizer'larla karşılaştırma
- Tarayıcıda KV cache ile üretim hızının artırılması

---

## Teşekkür ve Lisans

Model mimarisi ve eğitim döngüsü, Andrej Karpathy'nin [nanoGPT](https://github.com/karpathy/nanoGPT) projesinden ve "Let's build GPT" anlatımından esinlenmiştir. Veri hatları, BPE tokenizer, deney tasarımı, ölçeklendirme ve kontrol deneyleri, tarayıcı demosu ve quantization bu projeye aittir.

Kod ve model ağırlıkları [MIT](LICENSE) lisanslıdır. Ömer Seyfettin metinleri kamu malıdır ([Vikikaynak](https://tr.wikisource.org)); Wikipedia içeriği [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) lisanslıdır.

**Özlem Harmancı** · [GitHub](https://github.com/ozlemharmanci) · [Hugging Face](https://huggingface.co/ozlemharmanci)