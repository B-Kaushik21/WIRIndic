# build_charlist.py
chars = set()

with open("train/train_labels.txt", encoding="utf-8") as f:
    for line in f:
        for ch in line.strip():
            chars.add(ch)

chars = sorted(chars)

print("Characters used in dataset:", len(chars))
print(chars)

with open("data/telugu_charlist.txt", "w", encoding="utf-8") as f:
    for c in chars:
        f.write(c + "\n")
