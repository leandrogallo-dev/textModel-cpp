import sys
from tokenizers import Tokenizer

tok = Tokenizer.from_file("dataset/tokenizer.json")
texto = open(sys.argv[1], encoding="utf-8").read()
print(" ".join(map(str, tok.encode(texto).ids)))