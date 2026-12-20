const REPO = "https://huggingface.co/ozlemharmanci/mini-gpt-tr/resolve/main";
const BLOCK = 256;

const MODELS = {
  seyfettin: { label: "Ömer Seyfettin (hikâye)", dir: "seyfettin-char", vocab: "vocab.json", type: "char", length: 300 },
  wiki:      { label: "Wikipedia (ansiklopedi)", dir: "wiki-bpe-20m",   vocab: "vocab_bpe.json", type: "bpe", length: 150 },
};

const EXAMPLES = [
  ["Derviş Hasan birdenbire durdu.", "seyfettin"],
  ["— Ne yapayım?", "seyfettin"],
  ["İstanbul,", "wiki"],
  ["Osmanlı İmparatorluğu", "wiki"],
];

// Çok çekirdek kullanımı sadece "cross-origin isolated" sayfalarda mümkün
ort.env.wasm.numThreads = self.crossOriginIsolated ? navigator.hardwareConcurrency : 1;

// ---------------- Tokenizer'lar (Python sürümlerinin birebir karşılığı) ----------------

class CharTokenizer {
  constructor(chars) {
    this.chars = chars;
    this.stoi = new Map(chars.map((c, i) => [c, i]));
    this.vocabSize = chars.length;
  }
  encode(text) {
    return Array.from(text).filter(c => this.stoi.has(c)).map(c => this.stoi.get(c));
  }
  decode(ids) {
    return ids.map(i => this.chars[i]).join("");
  }
}

const PRETOKENIZE = / ?\S+|\s+/gu;

class BPETokenizer {
  constructor({ chars, merges }) {
    this.chars = chars;
    this.stoi = new Map(chars.map((c, i) => [c, i]));
    this.rank = new Map();
    this.vocab = chars.slice();
    merges.forEach(([a, b], i) => {
      this.rank.set(a + "," + b, i);
      this.vocab.push(this.vocab[a] + this.vocab[b]);
    });
    this.vocabSize = this.vocab.length;
    this.cache = new Map();
  }
  encodeWord(word) {
    if (this.cache.has(word)) return this.cache.get(word);
    let ids = Array.from(word).filter(c => this.stoi.has(c)).map(c => this.stoi.get(c));
    while (ids.length >= 2) {
      // En erken öğrenilmiş çifti bul
      let best = null, bestRank = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.rank.get(ids[i] + "," + ids[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = [ids[i], ids[i + 1]]; }
      }
      if (best === null) break;
      const newId = this.chars.length + bestRank;
      const out = [];
      for (let i = 0; i < ids.length; ) {
        if (i < ids.length - 1 && ids[i] === best[0] && ids[i + 1] === best[1]) { out.push(newId); i += 2; }
        else { out.push(ids[i]); i += 1; }
      }
      ids = out;
    }
    this.cache.set(word, ids);
    return ids;
  }
  encode(text) {
    return (text.match(PRETOKENIZE) || []).flatMap(w => this.encodeWord(w));
  }
  decode(ids) {
    return ids.map(i => this.vocab[i]).join("");
  }
}

// ---------------- Model yükleme ----------------

const $ = id => document.getElementById(id);
const setStatus = text => { $("status").textContent = text; };
const loaded = {};

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} — ${url}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received, total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) { bytes.set(c, offset); offset += c.length; }
  return bytes;
}

async function loadModel(key) {
  if (loaded[key]) return loaded[key];
  const m = MODELS[key];

  setStatus("Sözlük indiriliyor...");
  const vocab = await (await fetch(`${REPO}/${m.dir}/${m.vocab}`)).json();
  const tok = m.type === "char" ? new CharTokenizer(vocab) : new BPETokenizer(vocab);

    const bytes = await fetchWithProgress(`${REPO}/${m.dir}/model.int8.onnx`, (got, total) => {
    const mb = x => (x / 1e6).toFixed(1);
    setStatus(`Model indiriliyor: ${mb(got)}${total ? " / " + mb(total) : ""} MB`);
  });

  setStatus("Model hazırlanıyor...");
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  loaded[key] = { tok, session };
  return loaded[key];
}

// ---------------- Örnekleme ----------------

// Seed verildiğinde tekrar üretilebilir sonuçlar için basit bir rastgele sayı üreteci
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sample(logits, temperature, rand) {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const probs = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    probs[i] = Math.exp((logits[i] - max) / temperature);   // softmax (sayısal olarak kararlı)
    sum += probs[i];
  }
  let r = rand() * sum;
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i];
    if (r <= 0) return i;
  }
  return probs.length - 1;
}

// ---------------- Üretim ----------------

let stopRequested = false;

async function generate() {
  const key = document.querySelector("input[name=model]:checked").value;
  const prompt = $("prompt").value;
  const length = Number($("length").value);
  const temperature = Number($("temperature").value);
  const seed = Number($("seed").value);

  $("run").disabled = true;
  stopRequested = false;
  try {
    const { tok, session } = await loadModel(key);
    const V = tok.vocabSize;
    const rand = seed >= 0 ? mulberry32(seed) : Math.random;

    const ctx = tok.encode(prompt);
    if (ctx.length === 0) ctx.push(...tok.encode("\n"));

    const input = new BigInt64Array(BLOCK);
    const generated = [];
    const t0 = performance.now();

    for (let step = 0; step < length && !stopRequested; step++) {
      // Son BLOCK token'ı al, sağını 0 ile doldur (causal mask sayesinde tahmini etkilemez)
      const window = ctx.slice(-BLOCK);
      input.fill(0n);
      window.forEach((v, i) => { input[i] = BigInt(v); });

      const out = await session.run({ idx: new ort.Tensor("int64", input, [1, BLOCK]) });
      const pos = window.length - 1;
      const row = out.logits.data.subarray(pos * V, (pos + 1) * V);

      const next = sample(row, temperature, rand);
      ctx.push(next);
      generated.push(next);

      $("output").textContent = prompt + tok.decode(generated);
      const sec = (performance.now() - t0) / 1000;
      setStatus(`${step + 1} / ${length} token · ${((step + 1) / sec).toFixed(1)} token/sn`);
    }
    if (stopRequested) setStatus($("status").textContent + " · durduruldu");
  } catch (err) {
    setStatus("Hata: " + err.message);
    console.error(err);
  } finally {
    $("run").disabled = false;
  }
}

// ---------------- Arayüz ----------------

function selectModel(key) {
  document.querySelector(`input[value=${key}]`).checked = true;
  $("length").value = MODELS[key].length;
  $("lengthVal").textContent = MODELS[key].length;
}

for (const [key, m] of Object.entries(MODELS)) {
  const label = document.createElement("label");
  label.innerHTML = `<input type="radio" name="model" value="${key}"> ${m.label}`;
  label.querySelector("input").addEventListener("change", () => selectModel(key));
  $("models").appendChild(label);
}

for (const [text, key] of EXAMPLES) {
  const b = document.createElement("button");
  b.textContent = text;
  b.addEventListener("click", () => { $("prompt").value = text; selectModel(key); });
  $("examples").appendChild(b);
}

$("length").addEventListener("input", e => { $("lengthVal").textContent = e.target.value; });
$("temperature").addEventListener("input", e => { $("tempVal").textContent = e.target.value; });
$("tempVal").textContent = $("temperature").value;
$("run").addEventListener("click", generate);
$("stop").addEventListener("click", () => { stopRequested = true; });
selectModel("seyfettin");