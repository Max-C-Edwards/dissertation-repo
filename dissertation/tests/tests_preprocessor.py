import numpy as np
import pandas as pd
import config
from preprocessor import Preprocessor

#passed
def test_create_sequences_shape():
    #arrange:: fake preprocessed data, 100 days of 14 features
    fake_data = pd.DataFrame(np.random.rand(100,config.NUMBER_OF_FEATURES))
    
    #act: build the windows
    sequences = Preprocessor().create_sequences(fake_data)
    
    #assert: one window per start position, each 15 days x 14 features
    assert sequences.shape == (100 - config.WINDOW_SIZE, config.WINDOW_SIZE,config.NUMBER_OF_FEATURES)

#
def test_zero_volume_features_are_finite():
    np.random.seed(0)
    fakedata = pd.DataFrame({
        'date' : pd.date_range("2020-01-01", periods = 400),# 400 days of data (more than a year of data) (it represents the periods, which is how many dates)
        'open' : np.random.randint(1,1000, 400), #START,END,SIZE
        'high': np.random.randint(1,1000,400),
        'low' : np.random.randint(1,1000,400),
        'close' : np.random.randint(1,1000,400),
        'adjclose' : np.random.randint(1,1000,400),
        'volume' : np.random.randint(1,1000,400)
    })
    
    #test if it handles volume = 0
    
    fakedata.loc[100:110,'volume'] = 0
    
    result = Preprocessor().machine_learning_data_extraction(fakedata)
    
    #asserts that all values within the df are finite and are not infinite due to division by 0
    assert np.isfinite(result.to_numpy()).all()