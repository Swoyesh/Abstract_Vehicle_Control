import joblib
from pathlib import Path

# Name of the saved pipeline and label encoder
PIPELINE_FILENAME = "command_normalization.pkl"
LABEL_ENCODER_FILENAME = "label_encoder.pkl"

def load_normalization_model():
    """
    Load the XGBoost + TF-IDF normalization pipeline and LabelEncoder from .pkl files.
    """
    model_path = Path(__file__).parent / "model" / PIPELINE_FILENAME
    le_path = Path(__file__).parent / "model" / LABEL_ENCODER_FILENAME
    model_path = model_path.resolve()
    le_path = le_path.resolve()

    print(f"Loading pipeline from {model_path}...")
    pipeline = joblib.load(model_path)
    print(f"Loading LabelEncoder from {le_path}...")
    le = joblib.load(le_path)
    print("Pipeline and LabelEncoder loaded successfully ✅")
    return pipeline, le

def normalize_command(raw_command: str, pipeline, le):
    """
    Takes a single command like 'head-east' and returns normalized output.
    Example:
        Input:  'head-east'
        Output: 'move-forward-180'
    """
    result_int = pipeline.predict([raw_command])[0]  # predict returns integer
    result_str = le.inverse_transform([result_int])[0]  # decode to string
    return result_str

def batch_normalize(commands, pipeline, le):
    """
    Takes a list of commands and returns a list of normalized outputs.
    Example:
        ['head-east', 'turn-left']
        → ['move-forward-180', 'move-left-0']
    """
    results_int = pipeline.predict(commands)
    results_str = le.inverse_transform(results_int)
    return results_str.tolist()

if __name__ == "__main__":
    pipeline, le = load_normalization_model()

    test_inputs = [
        "head-east",
        "turn-left",
        "forward",
        "head-south"
    ]

    command = "head-north"

    print("Single command output type:", type(normalize_command(command, pipeline, le)))
    print("Single command normalized:", normalize_command(command, pipeline, le))

    print("\n🔍 Normalizing batch commands:")
    normalized = batch_normalize(test_inputs, pipeline, le)

    for inp, out in zip(test_inputs, normalized):
        print(f"{inp}  →  {out}")
