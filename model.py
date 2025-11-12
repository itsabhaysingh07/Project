import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import register_keras_serializable

# Define Capsule Network
@register_keras_serializable()
class CapsuleLayer(layers.Layer):
    def __init__(self, num_capsules, dim_capsule, **kwargs):
        super(CapsuleLayer, self).__init__(**kwargs)
        self.num_capsules = num_capsules
        self.dim_capsule = dim_capsule

    def build(self, input_shape):
        self.W = self.add_weight(
            shape=[input_shape[-1], self.num_capsules * self.dim_capsule],
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        u_hat = tf.matmul(inputs, self.W)
        u_hat = tf.reshape(u_hat, (-1, self.num_capsules, self.dim_capsule))
        return tf.keras.activations.sigmoid(u_hat)

    def get_config(self):
        config = super(CapsuleLayer, self).get_config()
        config.update({
            "num_capsules": self.num_capsules,
            "dim_capsule": self.dim_capsule,
        })
        return config

def create_capsule_network(input_shape=(128, 128, 3)):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    capsules = CapsuleLayer(num_capsules=10, dim_capsule=16)(x)
    
    capsule_output = layers.Flatten()(capsules)
    final_output = layers.Dense(1, activation='sigmoid')(capsule_output)
    
    model = models.Model(inputs, final_output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def setup_data_generators(data_dir, target_size=(128, 128), batch_size=32):
    datagen = ImageDataGenerator(
        rescale=1.0/255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True
    )
    
    train_generator = datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='training'
    )
    
    val_generator = datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='validation'
    )
    
    return train_generator, val_generator

def train_model(model, train_generator, val_generator, epochs=50):
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            )
        ]
    )
    return history

def save_model(model, filepath='model.keras'):
    model.save(filepath)
    print(f"Model saved to {filepath}")

def load_model(filepath='model.keras'):
    return tf.keras.models.load_model(
        filepath,
        custom_objects={'CapsuleLayer': CapsuleLayer}
    )

def predict_image(model, image_path):
    img = Image.open(image_path).resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    return float(prediction[0][0])  # Return probability of being fake 