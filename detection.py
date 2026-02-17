from keras.models import model_from_json

class AccidentDetectionModel:
    def __init__(self, model_json_file, model_weights_file):
        # Load model architecture
        with open(model_json_file, "r") as json_file:
            self.model = model_from_json(json_file.read())

        # Load weights
        self.model.load_weights(model_weights_file)

    def predict_accident_prob(self, img):
        """
        IMPORTANT:
        Model raw output meaning:
        raw ≈ 1.0  -> NO ACCIDENT
        raw ≈ 0.0  -> ACCIDENT

        We convert it so that:
        accident_prob ≈ 1.0 -> ACCIDENT
        accident_prob ≈ 0.0 -> NO ACCIDENT
        """
        preds = self.model.predict(img)
        raw_output = float(preds[0][0])

        accident_prob = 1.0 - raw_output
        return accident_prob
