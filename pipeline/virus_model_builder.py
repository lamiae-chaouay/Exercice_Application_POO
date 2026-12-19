# pipeline/virus_model_builder.py
from core.dataset import Dataset
from pipeline.evaluator import Evaluator
from pipeline.virus_diagnosis_system import VirusDiagnosisSystem
from app.clinical_predictor import ClinicalPredictor
from utils.preprocessing import DataPreprocessor


class VirusModelBuilder:
    """Builder : construit étape par étape un VirusDiagnosisSystem.

    Ordre imposé :
        1. load_data(filepath)
        2. split_data(test_size)
        3. set_model(model)
        4. train()
        5. evaluate()
        6. set_predictor(seuil)
        7. build()

    Chaque méthode retourne `self` pour permettre le chaînage.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Remet le builder à zéro pour construire un nouveau système."""
        self._dataset = None
        self._X_train = self._X_test = None
        self._y_train = self._y_test = None
        self._model = None
        self._trained = False
        self._accuracy = None
        self._predictor = None
        return self

    # ---------- Étapes ----------
    def load_data(self, filepath: str):
        self._dataset = Dataset(filepath)  # charge + nettoie
        return self

    def split_data(self, test_size: float = 0.2):
        self._require(self._dataset, "load_data()")
        if not 0.0 <= test_size < 1.0:
            raise ValueError("❌ test_size doit être dans [0, 1[.")
        if test_size == 0:  # pas d'évaluation : on entraîne sur tout
            self._X_train, self._y_train = self._dataset.get_features_and_target()
            self._X_test = self._y_test = None
            return self
        df = self._dataset.df
        self._X_train, self._X_test, self._y_train, self._y_test = DataPreprocessor().split(
            df, Dataset.FEATURES, Dataset.TARGET, test_size=test_size
        )
        return self

    def set_model(self, model):
        """Accepte n'importe quel BaseModel (fit/predict) : polymorphisme."""
        self._model = model
        self._trained = False
        return self

    def train(self):
        self._require(self._model, "set_model()")
        self._require(self._X_train, "split_data()")
        self._model.fit(self._X_train, self._y_train)
        self._trained = True
        return self

    def evaluate(self):
        self._require(self._trained or None, "train()")
        if self._X_test is not None and len(self._X_test) > 0:
            self._accuracy = Evaluator(self._model).evaluate(self._X_test, self._y_test)
        return self

    def set_predictor(self, seuil: float = 0.5):
        self._require(self._trained or None, "train()")
        self._predictor = ClinicalPredictor(self._model, seuil)
        return self

    # ---------- Produit final ----------
    def build(self) -> VirusDiagnosisSystem:
        self._require(self._trained or None, "train()")
        if self._predictor is None:
            self.set_predictor()  # valeur par défaut
        system = VirusDiagnosisSystem(
            model=self._model,
            predictor=self._predictor,
            accuracy=self._accuracy,
            dataset_info={
                "train": len(self._X_train),
                "test": 0 if self._X_test is None else len(self._X_test),
            },
        )
        self.reset()
        return system

    @staticmethod
    def _require(value, step: str):
        if value is None:
            raise RuntimeError(f"❌ Étape manquante : appelle d'abord {step}.")
