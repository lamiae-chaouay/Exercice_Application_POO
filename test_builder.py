from pipeline.virus_model_builder import VirusModelBuilder
from core.logistic_regression import LogisticRegression

systeme = (
    VirusModelBuilder()
    .load_data("data/patient_data.csv")
    .split_data(0.2)
    .set_model(LogisticRegression())
    .train()
    .evaluate()
    .set_predictor(0.5)
    .build()
)

print(systeme.summary())

print(systeme.diagnose({"age": 65, "temperature": 39.2, "cough": 1, "fatigue": 1}))
