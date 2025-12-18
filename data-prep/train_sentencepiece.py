import sentencepiece as spm

PAD_ID = 0
EOS_ID = 2
VOCAB_SIZE = 15000

def trainSPM(pad_id, bos_id, eos_id, unk_id, train_data, vocab_size, model_prefix, input_sentence_size):
    spm.SentencePieceTrainer.Train(
        input=train_data,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="unigram",   # probabilistic subword encoding
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        unk_id=unk_id,
        input_sentence_size=input_sentence_size,
        shuffle_input_sentence=True,        # sample randomly
        train_extremely_large_corpus=True,  # reduces memory pressure by streaming sentences instead of storing in RAM
    )

def main():
    ##################
    # Config Variables
    ##################
    pad_id = PAD_ID  # ID used for padding shorter sequences
    bos_id = 1  # ID assigned to beginning-of-sequence token
    eos_id = EOS_ID  # ID assigned to end-of-sequence token
    unk_id = 3  # ID for unknown tokens
    train_data = "TinyStories-train.clean.txt"
    model_prefix = "tokenizer/spm"    # prefix for the .vocab and .model files
    vocab_size = VOCAB_SIZE   # total number of tokens in the vocabulary
    input_sentence_size = 500000    # sample up to 500,000 sentences

    ####################
    # Train the SentencePiece model
    ####################
    trainSPM(pad_id, bos_id, eos_id, unk_id, train_data, vocab_size, model_prefix, input_sentence_size)


if __name__ == "__main__":
    main()