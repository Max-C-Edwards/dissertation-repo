from pathlib import Path

#the folder this file is in, so paths work wherever the program is run from
BASE_DIRECTORY = Path(__file__).parent

TRAINING_UNVERIFIED = BASE_DIRECTORY / "CSV_Files_training_unverified"
TRAINING_VERIFIED = BASE_DIRECTORY / "CSV_Files_training_verified"
UNSEEN_DATASETS = BASE_DIRECTORY / "CSV_Files_unseen_dataset"
OUTCOMES = BASE_DIRECTORY / "File_of_outcomes"
SAVED_MODELS = BASE_DIRECTORY / "saved_models"

WINDOW_SIZE = 15            #trading days per autoencoder window
NUMBER_OF_FEATURES = 14     #features produced by the preprocessor per day
WINDOW_INPUT_SIZE = WINDOW_SIZE * NUMBER_OF_FEATURES   #210 values per flattened window
