import numpy as np
import pandas as pd
from data_loader import DataLoader
import pytest

def make_fake_ohlcv():
    np.random.seed(0)
    fakedata = pd.DataFrame({
        'date' : pd.date_range("2020-01-01", periods = 4000),# 4000 days of data (more than a year of data) (it represents the periods, which is how many dates)
        'open' : np.random.randint(1,1000, 4000), #START,END,SIZE
        'high': np.random.randint(1,1000,4000),
        'low' : np.random.randint(1,1000,4000),
        'close' : np.random.randint(1,1000,4000),
        'adjclose' : np.random.randint(1,1000,4000),
        'volume' : np.random.randint(1,1000,4000)
    })
    return fakedata
def test_missing_column_is_rejected(tmp_path):
    
    fake_data = make_fake_ohlcv()
    
    fake_data = fake_data.drop(columns = ['date'])
    
    path = (tmp_path) / "fake.csv"
    
    fake_data.to_csv(path, index = False)
    
    result = DataLoader().clean_valid_dataset(path)
    
    #not allows for False or none
    assert not result
    
def test_too_few_rows(tmp_path):
    
    fake_data = make_fake_ohlcv()
    
    fake_data = fake_data.head(400)
    
    path = (tmp_path) / "fake.csv"
        
    fake_data.to_csv(path, index = False)
        
    result = DataLoader().clean_valid_dataset(path)
    
    assert not result
    
def test_valid_messy_file(tmp_path):
    
    fake_data = make_fake_ohlcv()
    
    fake_data['date'] = fake_data['date'].iloc[::-1].reset_index(drop = True) # flipped a row
    
    fake_data = pd.concat([fake_data, fake_data[2:10]]).reset_index(drop = True) #adding duplicate rows
    
    fake_data = fake_data.rename(columns = {'open' : 'Open'})
    
    path = (tmp_path) / "fake.csv"
                
    fake_data.to_csv(path, index = False)
        
    result = DataLoader().clean_valid_dataset(path, save_to_file = True)
    
    saved = pd.read_csv(path)
    
    assert result is not None
    assert 'open' in saved
    assert len(saved) == 4000
    assert pd.to_datetime(saved['date']).is_monotonic_increasing
    