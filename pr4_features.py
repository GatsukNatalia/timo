"""Детерминированная очистка и новые признаки для модели ПР4."""
import numpy as np

def add_features(X):
    z=X.copy()
    z['Age']=z['Age'].replace(0,np.nan)
    for c in ('MonthClaimed','DayOfWeekClaimed'):
        z[c]=z[c].replace('0',np.nan)
    z['is_policyholder_at_fault']=(z['Fault']=='Policy Holder').astype(int)
    z['is_full_coverage']=(z['BasePolicy']=='All Perils').astype(int)
    z['is_rural_accident']=(z['AccidentArea']=='Rural').astype(int)
    z['is_new_vehicle']=(z['AgeOfVehicle']=='new').astype(int)
    z['has_previous_claims']=(z['PastNumberOfClaims'].notna() & (z['PastNumberOfClaims']!='none')).astype(int)
    return z
