import pandas as pd

def remove_wrist_offset(Data):
    """
    Normalizes hand landmark data by subtracting the wrist (index 0) coordinates 
    from all other landmarks, effectively making the wrist the origin (0,0,0).
    Drops the wrist columns afterwards.
    """
    Data = Data.copy()
    for joint in ['x', 'y', 'z']:
        for i in range(1, 21):
            Data[f'{joint}{i}'] = Data[f'{joint}{i}'] - Data[f'{joint}0']
    Data = Data.drop(columns=['x0', 'y0', 'z0'])
    return Data
