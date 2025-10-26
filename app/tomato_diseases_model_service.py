import base64
import json
from fastapi import UploadFile
import numpy as np
from io import BytesIO
from PIL import Image
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from .config import settings
from .logging_config import logging

logger = logging.getLogger(__name__)


class TomatoDiseasesModelService:
    def __init__(self, model_path: str, class_indices_path: str):
        self.model_path = model_path
        self.class_indices_path = class_indices_path
        self.model = None
        self.classes = None

    # -----------------------
    # Chargement du modèle
    # -----------------------
    def load_model(self):
        try:
            self.load_class_indices()
            self.model = load_model(self.model_path)
            logger.info("✅ Modèle chargé avec succès.")
        except Exception as e:
            logger.exception("❌ Erreur lors du chargement du modèle: %s", e)
            raise e

    # -----------------------
    # Chargement du fichier des classes
    # -----------------------
    def load_class_indices(self):
        try:
            with open(self.class_indices_path, "r") as f:
                self.classes = {int(k): v for k, v in json.load(f).items()}
            logger.info("✅ Fichier class_indices chargé avec succès.")
        except Exception as e:
            logger.exception("❌ Erreur lors du chargement des classes: %s", e)
            raise e

    # -----------------------
    # Chargement image base64
    # -----------------------
    def load_base64_image(self, base64_string: str):
        if "," in base64_string:
            base64_string = base64_string.split(",")[1]
        img_bytes = base64.b64decode(base64_string)
        return Image.open(BytesIO(img_bytes)).convert("RGB")

    # -----------------------
    # Prétraitement image
    # -----------------------
    def get_img_array(self, img: Image.Image, target_size=(224, 224)):
        img = img.resize(target_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0
        return img_array

    # -----------------------
    # Prédiction à partir d'une image base64
    # -----------------------
    def predict_with_base64_img(self, base64_string: str):
        try:
            img = self.load_base64_image(base64_string)
            img_array = self.get_img_array(img)
            return self.predict(img_array)
        except Exception as e:
            logger.exception("❌ Erreur lors de la prédiction (base64): %s", e)
            raise e

    # -----------------------
    # Prédiction à partir d'un chemin d'image
    # -----------------------
    def predict_with_img_path(self, img_path: str):
        try:
            img = image.load_img(img_path, target_size=(224, 224))
            img_array = self.get_img_array(img)
            return self.predict(img_array)
        except Exception as e:
            logger.exception("❌ Erreur lors de la prédiction (chemin): %s", e)
            raise e

    # -----------------------
    # Prédit la classe à partir d'un fichier uploadé via FastAPI (UploadFile).
    # -----------------------
    def predict_with_upload_file(self, img_file: UploadFile):
        try:
            # Lire le contenu binaire du fichier
            img_bytes = img_file.file.read()

            # Charger dans PIL.Image
            img = Image.open(BytesIO(img_bytes)).convert("RGB")

            # Prétraitement pour le modèle
            img_array = self.get_img_array(img)

            # Prédiction
            return self.predict(img_array)

        except Exception as e:
            logger.exception("❌ Erreur lors de la prédiction (UploadFile): %s", e)
            raise e

    def _files_to_batch_array(self, img_files: list[UploadFile]):
        """
        Méthode interne : convertit une liste de fichiers UploadFile en un batch numpy prêt pour le modèle.
        """
        img_arrays = []
        for img_file in img_files:
            img_bytes = img_file.file.read()
            img = Image.open(BytesIO(img_bytes)).convert("RGB")
            img_array = self.get_img_array(img)  # shape (1, 224, 224, 3)
            img_arrays.append(img_array[0])  # retirer la dimension batch temporaire
        return np.stack(img_arrays, axis=0)  # shape (batch_size, 224, 224, 3)

    def predict_with_upload_files_global(self, img_files: list[UploadFile]):
        """
        Prédit plusieurs images d'une même plante et calcule une prédiction globale.
        Retourne :
            - les prédictions individuelles
            - la prédiction globale (moyenne des probabilités)
        """
        try:
            # Préparer le batch numpy
            batch_array = self._files_to_batch_array(img_files)

            # Prédiction du batch
            predictions = self.model.predict(batch_array, verbose=0)

            # Prédictions individuelles
            individual_results = []
            for pred in predictions:
                class_idx = int(np.argmax(pred))
                confidence = float(pred[class_idx])
                class_name = self.classes[class_idx]
                individual_results.append(
                    {
                        "class_name": class_name,
                        "confidence": confidence,
                        "all_probabilities": pred.tolist(),
                    }
                )

            # Prédiction globale (moyenne des probabilités)
            mean_probs = np.mean(predictions, axis=0)
            global_class_idx = int(np.argmax(mean_probs))
            global_confidence = float(mean_probs[global_class_idx])
            global_class_name = self.classes[global_class_idx]
            global_result = {
                "class_name": global_class_name,
                "confidence": global_confidence,
                "all_probabilities": mean_probs.tolist(),
            }

            return {
                "individual_predictions": individual_results,
                "global_prediction": global_result,
            }

        except Exception as e:
            logger.exception("❌ Erreur lors de la prédiction multiple globale: %s", e)
            raise e

    # -----------------------
    # Méthode interne de prédiction
    # -----------------------
    def predict(self, img_array):
        if self.model is None:
            raise RuntimeError(
                "Le modèle n'est pas chargé. Appelle load_model() avant."
            )
        if self.classes is None:
            raise RuntimeError(
                "Les classes ne sont pas chargées. Appelle load_class_indices() avant."
            )

        predictions = self.model.predict(img_array, verbose=0)
        class_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][class_idx])
        class_name = self.classes[class_idx]
        return {
            "class_name": class_name,
            "confidence": confidence,
            "all_probabilities": predictions.tolist(),
        }


tomato_diseases_model_service = TomatoDiseasesModelService(
    "models/tomato_disease_detector_final.keras",
    "models/models_classes_indices/tomato_classe_indices.json",
)
