import tensorflow as tf
from tensorflow import keras
import sam  # This is needed to prevent an error where SAM function cannot be located during model reloading
from encapsulate_sam import EncapsulateSAM

encap_sam = keras.models.load_model("models/sam_2l4h/1/encap_sam.keras", compile=False)


print("\n=== SAMPLE GENERATION ===")
out = encap_sam(
    prompt=tf.constant("There was a house in the "),
    temperature=tf.constant(0.7),
    top_p=tf.constant(0.97),
    top_k=tf.constant(500),
)
print(out)
