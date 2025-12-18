import tensorflow as tf
from keras_hub.tokenizers import SentencePieceTokenizer
import numpy as np


def getTrainTokenizer():
    with open("tokenizer/spm.model", "rb") as f:
        spm_proto = f.read()

    tokenizer = SentencePieceTokenizer(
        proto=spm_proto,
        add_bos=True,
        add_eos=True,
    )

    return tokenizer


def printDS(ds):
    tokenizer = getTrainTokenizer()
    for i, (x, y) in enumerate(ds.take(3)):
        tokens = x[0].numpy().tolist()

        text = tokenizer.detokenize(tokens)

        print(f"\n--- Story {i} ---")
        print(text)


def find_max_token_length(txt_path):
    ds = tf.data.TextLineDataset(txt_path)
    tokenizer = getTrainTokenizer()

    max_len = 0

    for line in ds:
        tokens = tokenizer(line)
        length = tokens.shape[0]

        if length > max_len:
            max_len = length

    print(f"Max token length: {max_len}")


def buildDataset(
    batch_size=32,
    seq_len=296,
    pad_id=0,
    drop_remainder=True,
):
    path = "TinyStories-train.clean.txt"
    ds = tf.data.TextLineDataset(path)

    tokenizer = getTrainTokenizer()

    pad_id = tf.constant(pad_id, dtype=tf.int32)

    target_len = seq_len + 1  # this is necessary for causal shifting later on

    def tokenize_line(text):
        t = tokenizer(text)
        return tf.cast(t, tf.int32)

    ds = ds.map(tokenize_line, num_parallel_calls=tf.data.AUTOTUNE)

    # Drop stories that exceed target_len
    ds = ds.filter(lambda t: tf.shape(t)[0] <= target_len)

    # Pad shorter stories to target_len.
    def pad_to_target(t):
        pad_amt = target_len - tf.shape(t)[0]
        t = tf.pad(t, paddings=[[0, pad_amt]], constant_values=pad_id)
        t = tf.ensure_shape(t, [target_len])  # static shape hint
        return t

    ds = ds.map(pad_to_target, num_parallel_calls=tf.data.AUTOTUNE)

    '''
    Since my model does causal generation, this function creates an X (model input),
        and a Y (target output) to teach the model the sequencing of tokens.
    Sentences = {t0 -> t(n)}
    X = {t0 -> t(n-1)}
    Y = {t1 -> t(n)}
    Where t is the token position in the sequence
    target_len = {297 for t0 -> t(n)}
    True context_length = {296 for t0 -> t(n-1) or t1 -> t(n)}
    '''
    def causal_shift(block):
        x = block[:-1]
        y = block[1:]
        return x, y

    ds = ds.map(causal_shift, num_parallel_calls=tf.data.AUTOTUNE)

    # drop_remainder=True ensures that the last batch is dropped if it doesnt contain a number of examples
    #   equal to the batch size
    ds = ds.batch(batch_size, drop_remainder=drop_remainder)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    #printDS(ds) # print the first few lines of the dataset
    return ds


