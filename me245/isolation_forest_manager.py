from sklearn.ensemble import IsolationForest
from machine_learning_model import MachineLearningModel
import joblib



class IsolationForestManager(MachineLearningModel):
    def __init__(self, contamination_input):
        # Contamination is the expected % of anomalies (0.01 = 1% is passed in by ui_controller)
        """
        Initialize the Isolation Forest model.

        :param contamination_input: Proportion of outliers expected in the data (0 < contamination <= 0.5).
        The model is set up with:
        n_estimators = 200: Number of base estimators (trees) in the ensemble.
        n_jobs = -1: uses all available cores.
        Every other parameter (e.g. max_samples, random_state, bootstrap) is left at scikit-learn's default.
        """
        super().__init__()
        self.model_name  = "Isolation Forest"
        self.isolation_forest = IsolationForest(n_estimators = 200, contamination=contamination_input, n_jobs=-1, random_state = self.model_seed)
    
    def training_loop(self,train):
        #Each time .fit() is called completely overwrites its previous training each time it is called so it needs to train all in one go
        self.isolation_forest.fit(train) #O(nlogn) time complexity for training
    
    def prediction(self,unseen_data):
        #For each observation, tells whether or not (+1 or -1) it should be considered as an inlier according to the fitted model.
        label = self.isolation_forest.predict(unseen_data)
        #The anomaly score of the input samples. The lower, the more abnormal. Negative scores represent outliers, positive scores represent inliers.
        score = self.isolation_forest.decision_function(unseen_data)#the list of decision function scores, one per day
        return label, score
    
    def save(self, path):
        path.parent.mkdir(parents=True,exist_ok=True)
        path = path.with_suffix(".joblib")
        joblib.dump(self.isolation_forest, path)
    
    def load(self, path):
        path.parent.mkdir(parents=True,exist_ok=True)
        self.isolation_forest = joblib.load(path)