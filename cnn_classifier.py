"""
cnn_classifier.py — Loads trained MobileNet model and classifies leaf images.
The model file (crop_disease_model.h5) is trained on Google Colab and downloaded.
"""

import os
import numpy as np
from PIL import Image

# Suppress TensorFlow warnings (noisy on CPU-only machines)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf


# The deployed model has 8 outputs. Keep this order aligned with the
# ImageDataGenerator class indices used during training.
CLASS_NAMES = [
    "corn_common_rust",
    "corn_northern_leaf_blight",
    "healthy",
    "potato_early_blight",
    "potato_late_blight",
    "tomato_early_blight",
    "tomato_late_blight",
    "tomato_leaf_mold",
]

IMG_SIZE = 128  # Must match training size


class CropDiseaseClassifier:
    """
    Loads the trained CNN model and classifies leaf images.
    Returns disease label, confidence, and alternative predictions.
    """

    def __init__(self, model_path=None):
        if model_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))

            # Prefer the clean native Keras format; the legacy H5 file is
            # retained only as a compatibility fallback.
            expected_path = os.path.join(script_dir, "models", "crop_disease_model.weights.h5")
            legacy_path = os.path.join(script_dir, "models", "crop_disease_model.keras")
            
            if not os.path.exists(expected_path):
                expected_path = legacy_path

            if not os.path.exists(expected_path):
                raise FileNotFoundError(
                    f"Model file not found in {script_dir}/models\n"
                    "Please upload crop_disease_model.weights.h5."
                )
            else:
                model_path = expected_path

        print(f"[CNN] Loading model from: {model_path}")
        if model_path.endswith(".weights.h5"):
            base_model = tf.keras.applications.MobileNetV2(
                input_shape=(IMG_SIZE, IMG_SIZE, 3),
                include_top=False,
                weights=None,
            )
            base_model.trainable = True
            inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
            x = base_model(inputs, training=False)
            x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
            x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
            x = tf.keras.layers.Dense(128, activation="relu", name="dense")(x)
            x = tf.keras.layers.Dropout(0.2, name="dropout_1")(x)
            outputs = tf.keras.layers.Dense(
                len(CLASS_NAMES), activation="softmax", name="dense_1"
            )(x)
            self.model = tf.keras.Model(inputs=inputs, outputs=outputs)
            self.model.load_weights(model_path)
        else:
            self.model = tf.keras.models.load_model(model_path)

        print(f"[CNN] Model loaded successfully. Input shape: {self.model.input_shape}")
        model_outputs = int(self.model.output_shape[-1])
        if model_outputs != len(CLASS_NAMES):
            raise ValueError(
                f"Model has {model_outputs} outputs but CLASS_NAMES contains "
                f"{len(CLASS_NAMES)} labels."
            )

    def preprocess_image(self, image_path):
        """
        Load and preprocess a leaf image for the CNN.
        Resizes to 128x128 and normalizes pixel values to [0, 1].
        """
        img = Image.open(image_path).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0  # Normalize to [0, 1]
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        return img_array

    def predict(self, image_path, confidence_threshold=0.65):
        """
        Classify a leaf image.

        Args:
            image_path: path to the leaf photograph
            confidence_threshold: below this, flag as low confidence

        Returns:
            dict with keys:
                - disease: predicted disease label
                - confidence: float 0-1
                - is_confident: bool
                - alternatives: list of (disease, confidence) if low confidence
                - all_predictions: list of (disease, confidence) sorted by confidence
        """
        img_array = self.preprocess_image(image_path)
        predictions = self.model.predict(img_array, verbose=0)[0]

        # Get sorted indices by confidence (highest first)
        sorted_indices = np.argsort(predictions)[::-1]

        top_disease = CLASS_NAMES[sorted_indices[0]]
        top_confidence = float(predictions[sorted_indices[0]])

        is_confident = top_confidence >= confidence_threshold

        # Get top 3 alternatives if low confidence
        alternatives = []
        if not is_confident:
            for i in range(1, min(3, len(sorted_indices))):
                idx = sorted_indices[i]
                alternatives.append({
                    "disease": CLASS_NAMES[idx],
                    "confidence": float(predictions[idx]),
                })

        # All predictions for debugging/display
        all_predictions = []
        for idx in sorted_indices:
            all_predictions.append({
                "disease": CLASS_NAMES[idx],
                "confidence": float(predictions[idx]),
            })

        return {
            "disease": top_disease,
            "confidence": top_confidence,
            "is_confident": is_confident,
            "alternatives": alternatives,
            "all_predictions": all_predictions,
        }


def test_classifier():
    """Quick test — requires the model file to exist."""
    print("=" * 60)
    print("TESTING CNN CLASSIFIER")
    print("=" * 60)

    try:
        classifier = CropDiseaseClassifier()
        print("[CNN] Model loaded successfully!")
        print(f"[CNN] Classes: {CLASS_NAMES}")
        print(f"[CNN] Number of classes: {len(CLASS_NAMES)}")
        print("\nTo test with a real image, run:")
        print('  result = classifier.predict("path/to/leaf_image.jpg")')
        print('  print(result)')
    except FileNotFoundError as e:
        print(f"[CNN] {e}")
        print("\nThis is expected if you haven't trained the model yet.")
        print("Run the Colab notebook first!")


if __name__ == "__main__":
    test_classifier()
