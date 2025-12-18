
with open("TinyStories-train.txt") as fin, open("TinyStories-train.clean.txt", "w") as fout:
    for line in fin:
        line = line.strip()
        if line and line != "<|endoftext|>":
            fout.write(line + "\n")
            