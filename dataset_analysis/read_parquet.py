import pandas as pd; 
df = pd.read_parquet(r'c:\Users\Lenovo\Desktop\VLA论文\lerobot\dataset_analysis\ElectricalBox\meta\episodes\chunk-000\file-000.parquet'); 
print('COLUMNS:', df.columns.tolist())
print('HEAD:', df.head().to_string())
print('INFO:', df.info())
