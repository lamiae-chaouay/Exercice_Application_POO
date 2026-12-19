# pipeline/virus_diagnosis_system.py
from app.clinical_predictor import ClinicalPredictor


class VirusDiagnosisSystem:
    """Produit final du Builder : un système de diagnostic complet et prêt à l'emploi.

    Il regroupe le modèle entraîné, le prédicteur clinique et les résultats
    d'évaluation. Il est construit par VirusModelBuilder (jamais à la main).
    """

    def __init__(self, model, predictor: ClinicalPredictor, accuracy=None, dataset_info=None):
        self.model = model
        self.predictor = predictor
        self.accuracy = accuracy
        self.dataset_info = dataset_info or {}

    def diagnose(self, patient_data: dict) -> str:
        return self.predictor.diagnose(patient_data)

    def diagnose_detail(self, patient_data: dict) -> dict:
        return self.predictor.diagnose_detail(patient_data)

    def get_model(self):
        return self.model

    def summary(self) -> str:
        acc = f"{self.accuracy:.2%}" if self.accuracy is not None else "non évaluée"
        return (
            f"VirusDiagnosisSystem(modèle={type(self.model).__name__}, "
            f"seuil={self.predictor.seuil}, précision={acc}, "
            f"données={self.dataset_info})"
        )
