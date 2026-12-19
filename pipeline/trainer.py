from pipeline.virus_model_builder import VirusModelBuilder


class Trainer:
    def __init__(self, model, test_size: float = 0.2, seuil: float = 0.5):
        self.model = model  # N'importe quel modèle avec fit() et predict()
        self.test_size = test_size
        self.seuil = seuil
        self.system = None

    def train(self, filepath):
        """Construit le pipeline complet via le Builder."""
        self.system = (
            VirusModelBuilder()
            .load_data(filepath)
            .split_data(self.test_size)
            .set_model(self.model)
            .train()
            .evaluate()
            .set_predictor(self.seuil)
            .build()
        )
        print("✅ Modèle entraîné avec succès.")
        return self.system

    def get_model(self):
        return self.model
