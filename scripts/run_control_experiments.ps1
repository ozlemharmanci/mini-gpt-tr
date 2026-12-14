# Hesaplama eşitlemeli kontrol: karakter modelleri 2 kat adımla
# (BPE 2,08 karakter/token olduğu için 5000 BPE adımı ≈ 10.000 karakter adımı)
$sizes = @("5M", "20M")

foreach ($size in $sizes) {
    $name = "wiki_char_${size}_10k"
    if (Test-Path "experiments\$name\summary.json") {
        Write-Host "Atlandi: $name" -ForegroundColor Yellow
        continue
    }
    Write-Host "`n========== $name ==========" -ForegroundColor Cyan
    python -m src.train `
        --name $name `
        --tokenizer char `
        --vocab "data/wiki/vocab_char.json" `
        --train_data "data/wiki/train_$size.txt" `
        --val_data "data/wiki/val.txt" `
        --max_steps 10000
}

Write-Host "`nKontrol deneyleri tamamlandi." -ForegroundColor Green