import pandas as pd
import numpy as np

def remove_collinear_features (x, threshold):
       """
       Objective: Remove collinear features in a dataframe with a correlation coefficient greater than the threshold. Removing collinear features can help a model to generalize and improves the interpretability of the model.

       Inputs: threshold: any features with correlations greater than this value are removed

       Output: only the non-highly-collinear features
       """
       y = x['class'] 
       x = x.drop(columns =['class']) 
       # Calculate the correlation matrix 
       corr_matrix = x.corr () 
       iters = range(len(corr_matrix.columns) - 1) 
       drop_cols = []
       # Iterate through the correlation matrix and compare correlations 
       for i in iters: 
            for j in range (i) : 
                item = corr_matrix.iloc[j: (j+1), (i+1): (i+2)] 
                col = item.columns 
                row = item.index
                val = abs(item.values)
                # If correlation exceeds the threshold 
                if val >= threshold:
                    # Print the correlated features and the correlation value 
                    # print(col.values[0], "/", row.values[0], "|", round(val[0][0], 2))
                    drop_cols.append(col.values[0])

       # Drop one of each pair of correlated columns 
       drops = set(drop_cols) 
       x = x.drop(columns = drops) 
       x ['class' ] = y
       return x