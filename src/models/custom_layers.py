"""Custom Keras layers for Deep Learning architectures."""
import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="CreditCardFraud")
class PositionEmbedding(layers.Layer):
    """Learned positional embedding added to feature embeddings in Transformer."""

    def __init__(self, length: int, dim: int, **kwargs):
        super().__init__(**kwargs)
        self.length = length
        self.dim = dim
        self.emb = layers.Embedding(input_dim=length, output_dim=dim)

    def build(self, input_shape):
        self.emb.build((self.length,))
        super().build(input_shape)

    def call(self, x):
        return x + self.emb(tf.range(self.length))

    def get_config(self):
        config = super().get_config()
        config.update({
            "length": self.length,
            "dim": self.dim
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
