"""
Data preprocessing module for Hotel Cancellations prediction project.

This module handles data cleaning, feature engineering, and preparation
for machine learning models.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


class HotelDataPreprocessor:
    """
    Preprocessor for hotel booking data.
    
    Handles missing values, feature encoding, feature engineering,
    and data scaling for machine learning models.
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Input dataframe
            
        Returns:
        --------
        pandas.DataFrame
            Dataframe with missing values handled
        """
        df = df.copy()
        
        # Fill missing children with 0
        if 'children' in df.columns:
            df['children'] = df['children'].fillna(0)
        
        # Fill missing country with 'Unknown'
        if 'country' in df.columns:
            df['country'] = df['country'].fillna('Unknown')
        
        # Fill missing agent and company with 0 (indicating no agent/company)
        if 'agent' in df.columns:
            df['agent'] = df['agent'].fillna(0)
        if 'company' in df.columns:
            df['company'] = df['company'].fillna(0)
            
        return df
    
    def engineer_features(self, df):
        """
        Create new features from existing ones.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Input dataframe
            
        Returns:
        --------
        pandas.DataFrame
            Dataframe with engineered features
        """
        df = df.copy()
        
        # Total guests
        if all(col in df.columns for col in ['adults', 'children', 'babies']):
            df['total_guests'] = df['adults'] + df['children'] + df['babies']
        
        # Has children flag
        if 'children' in df.columns and 'babies' in df.columns:
            df['has_children'] = ((df['children'] > 0) | (df['babies'] > 0)).astype(int)
        
        # Room type match (if reserved and assigned room types are the same)
        if 'reserved_room_type' in df.columns and 'assigned_room_type' in df.columns:
            df['room_type_match'] = (df['reserved_room_type'] == df['assigned_room_type']).astype(int)
        
        # Cancellation rate by lead time buckets
        if 'lead_time' in df.columns:
            df['lead_time_bucket'] = pd.cut(
                df['lead_time'], 
                bins=[0, 7, 30, 90, 365, np.inf],
                labels=['0-7days', '7-30days', '30-90days', '90-365days', '365+days']
            )
        
        # Arrival date features
        if 'arrival_date_month' in df.columns:
            month_map = {
                'January': 1, 'February': 2, 'March': 3, 'April': 4,
                'May': 5, 'June': 6, 'July': 7, 'August': 8,
                'September': 9, 'October': 10, 'November': 11, 'December': 12
            }
            df['arrival_month_num'] = df['arrival_date_month'].map(month_map)
            
            # Season
            df['season'] = pd.cut(
                df['arrival_month_num'],
                bins=[0, 3, 6, 9, 12],
                labels=['Winter', 'Spring', 'Summer', 'Fall']
            )
        
        # Weekend vs weekday
        if 'stays_in_weekend_nights' in df.columns and 'stays_in_week_nights' in df.columns:
            df['total_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']
            df['weekend_ratio'] = df['stays_in_weekend_nights'] / (df['total_nights'] + 1)
        
        return df
    
    def encode_categorical_features(self, df, fit=True):
        """
        Encode categorical features using label encoding.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Input dataframe
        fit : bool
            Whether to fit the encoders (True for training data)
            
        Returns:
        --------
        pandas.DataFrame
            Dataframe with encoded categorical features
        """
        df = df.copy()
        
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    # Handle unseen categories
                    df[col] = df[col].apply(
                        lambda x: le.transform([str(x)])[0] if str(x) in le.classes_ else -1
                    )
        
        return df
    
    def prepare_features(self, df, target_col='is_canceled', test_size=0.2, random_state=42):
        """
        Complete preprocessing pipeline: prepare features and split data.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Input dataframe
        target_col : str
            Name of the target column
        test_size : float
            Proportion of data for testing
        random_state : int
            Random state for reproducibility
            
        Returns:
        --------
        tuple
            (X_train, X_test, y_train, y_test, feature_names)
        """
        df = df.copy()
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Engineer features
        df = self.engineer_features(df)
        
        # Drop columns that shouldn't be used for prediction
        cols_to_drop = [
            'reservation_status', 'reservation_status_date',  # Data leakage
            'arrival_date_year'  # May not generalize
        ]
        df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
        
        # Separate target and features
        y = df[target_col]
        X = df.drop(columns=[target_col])
        
        # Encode categorical features
        X = self.encode_categorical_features(X, fit=True)
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale numerical features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to dataframes
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=self.feature_names)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=self.feature_names)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, self.feature_names
    
    def transform_new_data(self, df):
        """
        Transform new data using fitted preprocessor.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            New data to transform
            
        Returns:
        --------
        pandas.DataFrame
            Transformed data
        """
        df = df.copy()
        
        # Apply same preprocessing steps
        df = self.handle_missing_values(df)
        df = self.engineer_features(df)
        df = self.encode_categorical_features(df, fit=False)
        
        # Scale
        df_scaled = self.scaler.transform(df)
        df_scaled = pd.DataFrame(df_scaled, columns=self.feature_names)
        
        return df_scaled


def get_basic_statistics(df):
    """
    Generate basic statistics for the dataset.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
        
    Returns:
    --------
    dict
        Dictionary containing various statistics
    """
    stats = {
        'shape': df.shape,
        'missing_values': df.isnull().sum().to_dict(),
        'dtypes': df.dtypes.to_dict(),
        'numeric_summary': df.describe().to_dict(),
    }
    
    if 'is_canceled' in df.columns:
        stats['target_distribution'] = df['is_canceled'].value_counts().to_dict()
        stats['cancellation_rate'] = df['is_canceled'].mean()
    
    return stats
