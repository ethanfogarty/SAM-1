import tensorflow as tf
from tensorflow import keras
from train_sentencepiece import VOCAB_SIZE, PAD_ID
from tokenize_data import buildDataset
from sam import build_model

gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)


################
# Config variables for training
################
EPOCHS = 100
LR = 0.001
################
# Config variables for SAM model
################
MAX_LEN = 296   # max context length
D_MODEL = 256   # size of token embedding vector
N_LAYERS = 2    # number of transformer blocks
N_HEADS = 4     # number of attention heads
FF_DIM = 1024


# --------------------
# Loss masking (ignore PAD tokens in y_true)
# --------------------
sce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")

def masked_loss(y_true, y_pred):
    # y_true: [B, T], y_pred: [B, T, V]
    loss = sce(y_true, y_pred)  # [B, T]
    mask = tf.cast(tf.not_equal(y_true, PAD_ID), loss.dtype)  # 1 for real tokens, 0 for pad
    loss = loss * mask
    return tf.reduce_sum(loss) / tf.reduce_sum(mask)

def masked_accuracy(y_true, y_pred):
    y_hat = tf.argmax(y_pred, axis=-1, output_type=y_true.dtype)  # [B, T]
    match = tf.cast(tf.equal(y_true, y_hat), tf.float32)
    mask = tf.cast(tf.not_equal(y_true, PAD_ID), tf.float32)
    return tf.reduce_sum(match * mask) / tf.reduce_sum(mask)



def main():
    ds = buildDataset(pad_id=PAD_ID)    # build the dataset with uniform sequence length for optimization
    model = build_model(
        vocab_size=VOCAB_SIZE,
        max_len=MAX_LEN,
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        ff_dim=FF_DIM,
    )

    # Build weights by running one dummy forward pass & show summary
    dummy = tf.zeros((1, MAX_LEN))
    model(dummy, training=False)
    model.summary()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LR),
        loss=masked_loss,
        metrics=[masked_accuracy],
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor='loss',
        patience=12,
        min_delta=0.05,
        restore_best_weights=True,
        verbose=1
    )

    #model.fit(ds, epochs=EPOCHS, steps_per_epoch=1000, callbacks=[early_stop])
    model.fit(ds, epochs=EPOCHS, steps_per_epoch=106)

    model.export("models/sam_2l4h/1")
    model.save("models/sam_2l4h/1/sam.keras")

    #print("\n=== SAMPLE GENERATION ===")
    #out = model.serveTextTopP(tf.constant("Once, "))
    #print(out["text"].numpy().decode())


if __name__ == '__main__':
    main()
