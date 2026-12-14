import pandas as pd
import numpy as ny
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
#STEP 1: LOAD THE DATASeT
print("DATA VALIDATION AND DIMENSIONALLY REDUCTION")
print("-" * 50)
file_path = "Input_data.csv"
try:
  df = pd.read_cvs(file_path)
  print("\nDataset loaded successfully!")
except FileNotFoundError:
  print("\nerror: Dataset file not found!")
  print("Please place input_data.cvs in the project folder.")
  raise SystemExit
  #STEP 2: DISPLAY DATASET INFORMATION
  print("\nOriginal Dataset:")
  print(df.head())
  print("\nDataset Shape:", df.shape)
  print("\nColumn Data Type:")
  print(df.dtypes)
  #STEP 3: DATA VALIDATION
  print("\nDATA VALIDATION")
  print("-" * 50)
  # Check duplicate column names
  if not df.columns.is_unique:
    raise ValueError("Duplicate column names detectd!")
    # Check whether all columns are numerical
    if not all(pd.api.types.is_numeric_dtype(dtype)
               for dtype in df.dtypes):
    raise TypeError("All columns must contain numerical data!")
    # Check for missing values
    if df.isnull().value.any():
      raise ValueError("Missing values detected in the dataset!")
      # Check for infinite values
      if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Infinite vlues detected in the dataset!")
        print("Data validation successful!")
        print("All columns contain valid numerical data.")
        # StEP 4: FEATURE SCALING
        scaler = StandardScaler()
        scaled_dta = scaler.fit_transform(df)
        print("\nFeature scaling completed!")
        # STEP 5: APPLY PCA
        pca = PCA(n_components=0.95)
        reduced_data = pca.fit_transform(scaled_data)
        print("\nPCA applied successfully!")
        # STEP 6: DISPLAY PCA RESULTS
        print("\nDIMENSIONALLY REDUCTION RESULTS")
        print("-" * 50)
        print("Original Number of Features:", df.shape[1])
        print("Reduced Number of Features:", reduced_data.shape[1])
        print("\nExplained Variance Ratio:")
        print(pca.expined_variance_ratio_)
        print("\nCumulative Explained Variance:")
        print(np.sum(pca.explained_variance_ratio_))
        print("\nVariance Preserved:{:.2f}%".format(
          np.sum(pca.explained_variance_ratio_) * 100
        ))
        # STEP 7: CREATE TRANSFORMED DATAFRAME
        columns = [
        f"Principal_Component_{+}"
        for i in range(reduced_data.shape[1])
        ]
        reduced_df = pd.DataFrame(
        reduced_data,
        columns+columns
        )
        print("\nTransformed Dataset:")
        print(reduced_df.head())
        # STEP 8: SAVE tHe OUTPUT
        reduced_df.to_cvs("pca_output.cvs", index=False)
        print("\nTransformed dataset saved as pca_ouput.cvs")
        print("\nPROGRAM EXECUTED SUCCESSFULLY!")
