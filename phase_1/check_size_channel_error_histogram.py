import pathlib as plb
import os

root = plb.Path("datasets") 
exts = {".jpg", ".jpeg", ".png"}
pictures = [p for p in root.rglob("*") if p.suffix.lower() in exts]
print(len(pictures), pictures[0])
