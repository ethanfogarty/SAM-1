import tensorflow as tf
from tensorflow import keras
from keras import layers
from keras_hub.tokenizers import SentencePieceTokenizer
import sam

with open("tokenizer/spm.model", "rb") as f:
    SPM_PROTO = f.read()

SAM = keras.models.load_model("models/sam_2l4h/1/sam.keras", compile=False)


@keras.utils.register_keras_serializable()
class EncapsulateSAM(keras.Model):
    def __init__(
            self,
            inference_tokenizer=None,
            sam=None,
            **kwargs
    ):
        super().__init__(**kwargs)

        if inference_tokenizer is None:
            self.inference_tokenizer = SentencePieceTokenizer(
                proto=SPM_PROTO,
                add_bos=False,
                add_eos=False,
            )
        elif isinstance(inference_tokenizer, dict):
            self.inference_tokenizer = keras.layers.deserialize(inference_tokenizer)
        else:
            self.inference_tokenizer = inference_tokenizer

        if sam is None:
            self.sam = SAM
        elif isinstance(sam, dict):
            self.sam = keras.layers.deserialize(sam)
        else:
            self.sam = sam

    def call(
            self,
            prompt,
            training=False,
            max_new_tokens=100,
            temperature=0.7,
            top_k=50,
            top_p=0.9,
    ):
        ids = self.tokenizePrompt(prompt)
        ids_out = self.generateTopP(ids, max_new_tokens, temperature, top_k, top_p)
        out = self.detokenizePrompt(ids_out)
        return out[0]

    def tokenizePrompt(self, prompt):
        prompt = tf.convert_to_tensor(prompt, dtype=tf.string)

        # If scalar string, make it a batch of 1
        if prompt.shape.rank == 0:
            prompt = prompt[tf.newaxis]

        ids = self.inference_tokenizer(prompt)
        if isinstance(ids, (list, tuple)):
            ids = tf.ragged.constant(ids, dtype=tf.int32)
        ids = ids.to_tensor(default_value=0)  # 0 for PAD_ID
        return ids

    def detokenizePrompt(self, ids_out):
        return self.inference_tokenizer.detokenize(ids_out)

    def generateTopP(
            self,
            prompt_ids,
            max_new_tokens=100,
            temperature=1.0,
            top_k=50,
            top_p=0.9,
    ):
        prompt_ids = tf.cast(prompt_ids, tf.int32)
        batch = tf.shape(prompt_ids)[0]
        finished = tf.zeros([batch], dtype=tf.bool)
        step = tf.constant(0)

        def cond(step, ids, finished):
            return tf.logical_and(
                step < tf.cast(max_new_tokens, tf.int32),
                tf.logical_not(tf.reduce_all(finished)),
            )

        def body(step, ids, finished):
            ids_trim = ids[:, -296:]    #-max_len
            logits = self.sam(ids_trim)[:, -1, :]  # [B, V]

            # temperature
            temp = tf.cast(temperature, tf.float32)
            logits = tf.where(tf.equal(temp, 1.0), logits, logits / temp)

            # top-k filter
            k = tf.cast(top_k, tf.int32)

            def applyTopK():
                values, _ = tf.math.top_k(logits, k=k)
                min_values = values[:, -1, tf.newaxis]
                return tf.where(logits < min_values, tf.fill(tf.shape(logits), -1e10), logits)

            logits_k = tf.cond(tf.greater(k, 0), applyTopK, lambda: logits)

            # top-p filter
            p = tf.cast(top_p, tf.float32)

            def applyTopP():
                sorted_logits = tf.sort(logits_k, direction="DESCENDING", axis=-1)
                sorted_probs = tf.nn.softmax(sorted_logits, axis=-1)
                cumprobs = tf.cumsum(sorted_probs, axis=-1)

                cutoff = cumprobs > p
                cutoff = tf.concat([tf.zeros_like(cutoff[:, :1]), cutoff[:, 1:]], axis=1)
                sorted_logits_masked = tf.where(cutoff, tf.fill(tf.shape(sorted_logits), -1e10), sorted_logits)
                thresh = tf.reduce_min(sorted_logits_masked, axis=-1, keepdims=True)

                return tf.where(logits_k < thresh, tf.fill(tf.shape(logits_k), -1e10), logits_k)

            logits_f = tf.cond(tf.less(p, 1.0), applyTopP, lambda: logits_k)

            # sample
            next_id = tf.random.categorical(logits_f, num_samples=1)[:, 0]
            next_id = tf.cast(next_id, tf.int32)

            # force EOS forever once finished
            next_id = tf.where(finished, tf.fill(tf.shape(next_id), 2), next_id)    # 2 for EOS_ID

            ids = tf.concat([ids, next_id[:, None]], axis=1)
            finished = tf.logical_or(finished, tf.equal(next_id, 2))    # 2 for EOS_ID
            return step + 1, ids, finished

        _, out_ids, _ = tf.while_loop(
            cond,
            body,
            [step, prompt_ids, finished],
            shape_invariants=[
                step.shape,
                tf.TensorShape([None, None]),
                tf.TensorShape([None]),
            ],
        )
        return out_ids

    def get_config(self):
        base = super().get_config()
        base.update({
            "inference_tokenizer": keras.layers.serialize(self.inference_tokenizer),
            "sam": keras.layers.serialize(self.sam),
        })
        return base

    @classmethod
    def from_config(cls, config):
        return cls(**config)



def encapSamTest():
    encap_sam = keras.models.load_model("models/sam/1/encap_sam.keras", compile=False)

    out = encap_sam(tf.constant("There was a house in the "))
    print(out)


def main():
    encap_sam = EncapsulateSAM()

    encap_sam.save("models/sam_2l4h/1/encap_sam.keras")

    #encapSamTest()


if __name__ == "__main__":
    main()