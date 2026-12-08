# Detekcija sarkazma uz pomoć konteksta korišćenjem BERT i RoBERTa modela

Projekat poredi transformer modele za prepoznavanje sarkazma u Reddit komentarima.
Model ne gleda samo komentar, nego i komentar na koji je on odgovor (roditeljski komentar), jer se sarkazam često vidi tek iz konteksta.

| `--model` | Model sa HuggingFace-a | Reprezentacija rečenice |
|---|---|---|
| `roberta` | `roberta-base` | prosek svih tokena (mean pooling) |
| `bert` | `bert-base-uncased` | pooler izlaz `[CLS]` tokena i token type ID-ovi koji razdvajaju komentar od konteksta |
| `deberta` | `microsoft/deberta-v3-base` | mean pooling |
| `roberta-large` | `roberta-large` | mean pooling |

U radu se porede `roberta` i `bert`. Druga dva modela su tu za dalje eksperimente.
Na izlaz enkodera se dodaju dropout i linearni sloj sa 2 izlaza (sarkazam ili ne).
Ceo rad je u [`docs/`](docs/).

## Baza podataka

Korišćena je baza [SARC](https://www.kaggle.com/datasets/danofer/sarcasm) sa oko milion Reddit komentara.
`data/sarcasm_balanced.csv` je njen balansiran podskup od 252 706 primera (posle čišćenja 251 433). Kolone u bazi:

- `label`: 1 ako je komentar sarkastičan, 0 ako nije
- `comment`: komentar koji se klasifikuje
- `parent_comment`: komentar na koji se odgovara (kontekst)

Labele su dobijene automatski: komentar je sarkastičan ako ga je autor završio sa `/s`.
Pre treniranja se baza čisti (`clean_data` u `src/data.py`), a to se može isključiti opcijom `--no-clean`:

- izbacuju se prazni komentari i duplikati
- izbacuju se komentari tipa *"You forgot the"* (1 168 komentara, oko 0,5% baze). U originalu je to bilo *"You forgot the /s"*, pa je scraper takav komentar označio kao sarkastičan, a zatim je `/s` izbrisan iz teksta. Svi takvi primeri imaju labelu 1, a nisu sarkazam.

Podaci se dele stratifikovano: 80% trening (201 146), 10% validacija (25 143) i 10% test (25 144).

## Pokretanje

```bash
pip install -r requirements.txt

# treniranje (cuva najbolji model u checkpoints/<model>.pt i na kraju ga evaluira na test skupu)
python src/train.py --model roberta
python src/train.py --model bert

# isti model bez konteksta, za poredjenje koliko kontekst pomaze
python src/train.py --model roberta --no-context

# evaluacija sacuvanog modela
python src/evaluate.py --checkpoint checkpoints/roberta.pt

# predikcija za jedan komentar
python src/predict.py --checkpoint checkpoints/roberta.pt \
    --comment "Oh great, another Monday." --parent "Back to work tomorrow!"
```

Podrazumevani hiperparametri: 4 epohe, batch 32, AdamW sa learning rate-om 2e-5 (linearni warmup tokom
prvih 10% koraka, pa linearno opadanje), dropout 0.1 i early stopping sa patience 2.
U radu su korišćeni 6 epoha, learning rate 3e-5 i dropout 0.5, ali se model tada preučavao već posle druge epohe.
Maksimalna dužina je 256 tokena, jer 99% parova (komentar, kontekst) ima manje od oko 250 tokena.
Svi parametri se mogu promeniti, a spisak je u `python src/train.py --help`.
Za brzu proveru da sve radi pokreni `--limit 200 --epochs 1`.

Za treniranje je praktično potreban GPU (na primer Google Colab). Na GPU-u se automatski koristi mixed precision.
Za brže eksperimente na manjem delu baze koristi `--limit`, na primer `--limit 64000`.

## Rezultati

Tačnost na test skupu očišćene baze (25 144 primera), 2 epohe, ostala podešavanja podrazumevana:

| Model | Sa kontekstom | Bez konteksta |
|---|---|---|
| RoBERTa, mean pooling | 78,0% (F1 0,780) | 76,8% (F1 0,768) |
| BERT, `[CLS]` | 76,5% (F1 0,764) | 75,6% (F1 0,756) |

Tačnost starih modela na test skupu (pre čišćenja baze):

| Model | Ulaz | Baza | Tačnost | F1 (macro) |
|---|---|---|---|---|
| RoBERTa, mean pooling | par (komentar, kontekst), 512 tokena | 32 219 primera | 72,3% | 0,720 |
| BERT, `[CLS]` | komentar i kontekst spojeni u jedan tekst, 128 tokena | test skup podskupa od 64 439 primera | 78,3% | 0,782 |
| LSTM nad zamrznutim BERT embedinzima | spojen tekst, 32 tokena | 22 743 primera (5-fold CV) | 65,1% | |

Ovi modeli su trenirani na manjim podskupovima iste baze i pod različitim uslovima (različiti hiperparametri), pa ih ne treba direktno porediti.

## Struktura

```
src/
  data.py      ucitavanje i ciscenje baze, podela, tokenizacija parova (komentar, kontekst)
  model.py     SarcasmClassifier (mean / CLS pooling) i spisak modela
  train.py     treniranje + evaluacija na test skupu
  evaluate.py  evaluacija sacuvanog modela
  predict.py   predikcija za jedan komentar
data/          baza
docs/          rad
```
