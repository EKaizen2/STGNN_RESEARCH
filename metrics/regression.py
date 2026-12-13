from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from numpy import sqrt as np_sqrt
import numpy as np


def mse(y_true, y_pred, multioutput='raw_values'):
	return mean_squared_error(y_true, y_pred, multioutput=multioutput)


def rmse(y_true, y_pred, multioutput='raw_values'):
	return np_sqrt(mse(y_true, y_pred, multioutput=multioutput))
	

def smape(y_true, y_pred):
    """
    Symmetric Mean Absolute Percentage Error (sMAPE) in percent.
    sMAPE = 100 * mean(2*|y_true - y_pred| / (|y_true| + |y_pred| + eps))
    """
    epsilon = 1e-8
    num = 2.0 * np.abs(y_true - y_pred)
    den = np.abs(y_true) + np.abs(y_pred) + epsilon
    return np.mean(num / den) * 100.0
	

def mae(y_true, y_pred, multioutput='uniform_average'):
	return mean_absolute_error(y_true, y_pred, multioutput=multioutput)
	
	
def mean_squared_log_error(y_true, y_pred):
	pass
	

def mean_median_absolute_error(y_true, y_pred):
	pass
	

def r2(y_true, y_pred):
	return r2_score(y_true, y_pred)
