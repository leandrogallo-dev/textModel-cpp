from pathlib import Path
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_PATH = BASE_DIR / "tokenizer.json"
BIN_PATH = BASE_DIR / "wikipedia_es.bin"
TEMP_TXT = BASE_DIR / "temp_wiki.txt"

N_ART = 40000
VOCAB = 8192 # igual a vocab_size en model.h

print("Descargando artículos a disco...")
ds = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)

with open(TEMP_TXT, "w", encoding="utf-8") as f:
    for i, fila in enumerate(ds):
        if i >= N_ART:
            break
        texto = fila["text"].replace("\n", " ")
        f.write(texto + "\n")
        if (i + 1) % 2000 == 0:
            print(f"Descargados {i + 1} artículos...")

# entrenar el BPE leyendo directo desde el archivo
print("Entrenando tokenizer...")
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=VOCAB,
    special_tokens=["<|eot|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=True,
)
tok.train([str(TEMP_TXT)], trainer)
tok.save(str(TOKENIZER_PATH))
print("vocab:", tok.get_vocab_size())

# 3. crea el .bin en lotes pequeños (para no tener RAM overflow)
print("Tokenizando y generando .bin...")
eot = tok.token_to_id("<|eot|>")
total = 0
max_id = 0
buf = []
BATCH_SIZE = 256 # para evitar el memory overfloat

with open(TEMP_TXT, "r", encoding="utf-8") as f_in, open(BIN_PATH, "wb") as f_out:
    lote = []
    for linea in f_in:
        lote.append(linea.strip())
        if len(lote) == BATCH_SIZE:
            for enc in tok.encode_batch(lote):
                buf.extend(enc.ids)
                buf.append(eot)
            lote.clear()

            if len(buf) >= 1_000_000:
                arr = np.array(buf, dtype=np.uint16)
                max_id = max(max_id, int(arr.max()))
                arr.tofile(f_out)
                total += len(buf)
                buf.clear()

    # procesa lo que quede del ultimo lote
    if lote:
        for enc in tok.encode_batch(lote):
            buf.extend(enc.ids)
            buf.append(eot)
    if buf:
        arr = np.array(buf, dtype=np.uint16)
        max_id = max(max_id, int(arr.max()))
        arr.tofile(f_out)
        total += len(buf)

# borrar el archivo temporal para no ocupar espacio
TEMP_TXT.unlink(missing_ok=True)

print("tokens:", total)
print("max id:", max_id, "(tiene que ser <", VOCAB, ")")