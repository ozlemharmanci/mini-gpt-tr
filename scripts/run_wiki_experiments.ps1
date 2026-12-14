# Wikipedia ölçeklendirme deneyi: 3 veri boyutu x 2 tokenizer = 6 eğitim
$sizes = @("1M", "5M", "20M")
$tokenizers = @("char", "bpe")

foreach ($size in $sizes) {
    foreach ($tok in $tokenizers) {
        $name = "wiki_${tok}_${size}"

        if (Test-Path "experiments\$name\summary.json") {
            Write-Host "Atlandı (zaten tamamlanmış): $name" -ForegroundColor Yellow
            continue
        }

        Write-Host "`n========== $name ==========" -ForegroundColor Cyan
        python -m src.train `
            --name $name `
            --tokenizer $tok `
            --vocab "data/wiki/vocab_$tok.json" `
            --train_data "data/wiki/train_$size.txt" `
            --val_data "data/wiki/val.txt"
    }
}

Write-Host "`nTüm deneyler tamamlandı." -ForegroundColor Green