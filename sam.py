import tensorflow as tf
from tensorflow import keras
from keras import layers
from train_sentencepiece import EOS_ID, PAD_ID, VOCAB_SIZE



# --------------------
# Layers
# --------------------
@keras.utils.register_keras_serializable()
class TokenAndPosEmbedding(layers.Layer):
    def __init__(self, max_len, vocab_size, d_model, **kwargs):
        super().__init__(**kwargs)
        self.max_len = int(max_len)
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)

        # mask_zero=True lets Keras track padding mask from token IDs
        self.token_emb = layers.Embedding(self.vocab_size, self.d_model, mask_zero=True)
        self.pos_emb = layers.Embedding(self.max_len, self.d_model)

    def call(self, x):
        t = tf.shape(x)[1]
        positions = tf.range(t)
        x = self.token_emb(x)              # [B, T, D]
        return x + self.pos_emb(positions) # [T, D] broadcasts over batch

    def compute_mask(self, x, mask=None):
        return self.token_emb.compute_mask(x)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "max_len": self.max_len,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
        })
        return cfg


@keras.utils.register_keras_serializable()
class TransformerBlock(layers.Layer):
    def __init__(self, d_model, n_heads, ff_dim, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.ff_dim = int(ff_dim)

        self.mha = layers.MultiHeadAttention(
            num_heads=self.n_heads,
            key_dim=self.d_model // self.n_heads,   # size per attention head
        )
        self.ffn = keras.Sequential([
            layers.Dense(self.ff_dim, activation="relu"),
            layers.Dense(self.d_model),
        ])
        self.ln1 = layers.LayerNormalization(epsilon=1e-5)
        self.ln2 = layers.LayerNormalization(epsilon=1e-5)

    def call(self, x, mask=None, training=False):
        # mask: [B, T] -> attention_mask: [B, 1, T] (broadcasts across query length)
        attn_mask = mask[:, tf.newaxis, :] if mask is not None else None

        attn_out = self.mha(
            query=x, value=x, key=x,
            attention_mask=attn_mask,
            use_causal_mask=True,
            training=training,
        )
        x = self.ln1(x + attn_out)

        ffn_out = self.ffn(x, training=training)
        x = self.ln2(x + ffn_out)
        return x

    def compute_mask(self, inputs, mask=None):
        return mask

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "ff_dim": self.ff_dim,
        })
        return cfg


# --------------------
# Model
# --------------------
@keras.utils.register_keras_serializable()
class SAM(keras.Model):
    def __init__(
        self,
        vocab_size=0,
        max_len=0,
        d_model=0,
        n_layers=0,
        n_heads=0,
        ff_dim=0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.ff_dim = int(ff_dim)

        self.embed = TokenAndPosEmbedding(self.max_len, self.vocab_size, self.d_model)
        self.blocks = [
            TransformerBlock(self.d_model, self.n_heads, self.ff_dim)
            for _ in range(self.n_layers)
        ]
        self.lm_head = layers.Dense(self.vocab_size)  # logits

    def call(self, ids, training=False):    # fit() does call(.... training=True)
        # ids: [B, T] int32 token ids
        mask = tf.not_equal(ids, PAD_ID)
        x = self.embed(ids)
        for blk in self.blocks:
            x = blk(x, mask=mask, training=training)
        return self.lm_head(x)  # [B, T, V]

    def get_config(self):
        base = super().get_config()
        base.update({
            "vocab_size": self.vocab_size,
            "max_len": self.max_len,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "ff_dim": self.ff_dim,
        })
        return base

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def build_model(
    vocab_size=0,
    max_len=0,
    d_model=0,
    n_layers=0,
    n_heads=0,
    ff_dim=0,
):
    # Factory function
    return SAM(
        vocab_size=vocab_size,
        max_len=max_len,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        ff_dim=ff_dim,
        name="sam",
    )