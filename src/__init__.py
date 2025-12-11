"""
Hotel Cancellations Prediction Project

A data analytics project for predicting hotel booking cancellations
using machine learning classification models.
"""

__version__ = "1.0.0"
__author__ = "jotrinhCL"

from . import utils
from . import data_preprocessing
from . import model_training

__all__ = ['utils', 'data_preprocessing', 'model_training']
