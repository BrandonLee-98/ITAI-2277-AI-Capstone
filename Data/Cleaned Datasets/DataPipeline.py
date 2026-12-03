import os
import json
import joblib
import pandas as pd
import numpy as np

class DataPipeline:
    FEATURE_NAMES = [
        'sqft',
        'occupants',
        'pct_area_100yr_flood',
        'twia_mandatory',
        'water_mud_flag',
        'houston_cpi_food_scalar',
        'effective_tax_rate_pct',
        'five_year_pop_growth_pct'
    ]

    DEFAULT_TAX_RATES = {
        'Harris': 2.15,
        'Fort Bend': 2.25,
        'Galveston': 2.05,
        'Brazoria': 2.10
    }

    def __init__(self, model_path='xgboost_cost_model.joblib', feature_store_path='master_living_costs_clustered.csv', config_path=None):
        self.model_path = model_path
        self.feature_store_path = feature_store_path
        self.config_path = config_path
        self.model = None
        self.feature_store = None
        self._load_assets()

    def _load_assets(self):
        if not os.path.exists(self.feature_store_path):
            raise FileNotFoundError(f"Feature store not found at {self.feature_store_path}")

        df_raw = pd.read_csv(self.feature_store_path)
        df_raw['zip_code'] = df_raw['zip_code'].astype(int)

        # Deduplicate ZIP entries to guarantee strict 1-to-1 index matching
        df_clean = df_raw.drop_duplicates(subset=['zip_code'], keep='first').copy()

        # Set zip_code index for direct O(1) hash table lookups
        self.feature_store = df_clean.set_index('zip_code')

        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
            except Exception as e:
                print(f"[Warning] Could not load model: {e}")

    def lookup_zip_features(self, zip_code: int):
        """Fetches ZIP features in O(1) time using indexed memory lookup."""
        try:
            return self.feature_store.loc[int(zip_code)]
        except KeyError:
            # Clean 404-style error handling for API
            raise ValueError(f"ZIP code {zip_code} not found in Houston MSA feature store.")

    def predict_zip(self, zip_code: int, sqft: int = 1800, occupants: int = 3, effective_tax_rate_pct: float = None):
        # 1. API Input Validation & Bounds Checking
        if sqft < 100 or sqft > 20000:
            raise ValueError("Square footage must be between 100 and 20,000.")
        if occupants < 1 or occupants > 20:
            raise ValueError("Occupant count must be between 1 and 20.")

        zip_data = self.lookup_zip_features(zip_code)

        if effective_tax_rate_pct is None:
            county = zip_data.get('county_name', 'Harris')
            effective_tax_rate_pct = self.DEFAULT_TAX_RATES.get(county, 2.15)

        features_dict = {
            'sqft': sqft,
            'occupants': occupants,
            'pct_area_100yr_flood': float(zip_data.get('pct_area_100yr_flood', 0.0)),
            'twia_mandatory': int(zip_data.get('twia_mandatory', 0)),
            'water_mud_flag': int(zip_data.get('water_mud_flag', 0)),
            'houston_cpi_food_scalar': float(zip_data.get('houston_cpi_food_scalar', 1.0)),
            'effective_tax_rate_pct': float(effective_tax_rate_pct),
            'five_year_pop_growth_pct': float(zip_data.get('five_year_pop_growth_pct', 0.0))
        }

        X_in = pd.DataFrame([features_dict])[self.FEATURE_NAMES]
        
        variable_utility_usage = (sqft * 0.15) + (occupants * 50.0)

        # 2. Multi-Output Extraction & Graceful Fallback
        if self.model is not None:
            try:
                preds = self.model.predict(X_in)[0]
                if isinstance(preds, (np.ndarray, list)):
                    # Explicitly extract all 5 target outputs from the retrained model
                    est_food = float(preds[0])
                    est_elec = float(preds[1]) if len(preds) > 1 else 0.0
                    est_water = float(preds[2]) if len(preds) > 2 else 0.0
                    est_gas = float(preds[3]) if len(preds) > 3 else 0.0
                    est_hoa = float(preds[4]) if len(preds) > 4 else 50.0
                    
                    est_base_utilities = est_elec + est_water + est_gas
                    est_living_cost = est_food + est_base_utilities + est_hoa + variable_utility_usage
                else:
                    est_living_cost = float(preds)
                    est_food = float(zip_data.get('adj_monthly_food_cost_moderate', 1500.0))
                    est_base_utilities = 43.95
                    est_hoa = 50.0
            except Exception as e:
                # API Fallback if tensor shape mismatches
                est_food = float(zip_data.get('adj_monthly_food_cost_moderate', 1500.0))
                est_base_utilities = 43.95
                est_hoa = float(zip_data.get('est_hoa_monthly', 50.0))
                est_living_cost = est_food + est_base_utilities + est_hoa + variable_utility_usage
        else:
            # API Fallback if model binary is missing
            est_food = float(zip_data.get('adj_monthly_food_cost_moderate', 1500.0))
            est_base_utilities = 43.95
            est_hoa = float(zip_data.get('est_hoa_monthly', 50.0))
            est_living_cost = est_food + est_base_utilities + est_hoa + variable_utility_usage

        flood_pct = round(float(zip_data.get('pct_area_100yr_flood', 0.0)), 1)

        # 3. Standardized JSON Output
        return {
            'zip_code': int(zip_code),
            'city_name': str(zip_data.get('city_name', '')),
            'county_name': str(zip_data.get('county_name', '')),
            'archetype': str(zip_data.get('cluster_archetype_name', 'N/A')),
            'risk_profile': {
                'flood_risk_100yr_pct': flood_pct,
                'twia_windstorm_mandatory': bool(zip_data.get('twia_mandatory', 0)),
                'water_mud_district': bool(zip_data.get('water_mud_flag', 0))
            },
            'predictions': {
                'estimated_monthly_food_cost': round(est_food, 2),
                'estimated_base_utility_cost': round(est_base_utilities, 2),
                'estimated_monthly_hoa_cost': round(est_hoa, 2),
                'estimated_total_non_mortgage_cost': round(est_living_cost, 2)
            }
        }

    def match_budget(self, max_monthly_budget: float, sqft: int = 1800, occupants: int = 3, county_filter: list = None, top_n: int = 10):
        # 1. API Bounds Validation
        if max_monthly_budget < 0:
            raise ValueError("Budget cannot be negative.")
        
        results = []
        for z in self.feature_store.index:
            zip_info = self.lookup_zip_features(z)
            if county_filter and zip_info.get('county_name') not in county_filter:
                continue
                
            pred_res = self.predict_zip(z, sqft=sqft, occupants=occupants)
            total_cost = pred_res['predictions']['estimated_total_non_mortgage_cost']

            if total_cost <= max_monthly_budget:
                flood_pct = round(float(zip_info.get('pct_area_100yr_flood', 0.0)), 1)

                results.append({
                    'zip_code': z,
                    'city': zip_info.get('city_name'),
                    'county': zip_info.get('county_name'),
                    'archetype': zip_info.get('cluster_archetype_name'),
                    'total_non_mortgage_cost': total_cost,
                    'budget_surplus': round(max_monthly_budget - total_cost, 2),
                    'flood_risk_pct': flood_pct,
                    'mud_district': bool(zip_info.get('water_mud_flag', 0))
                })
        
        ranked_df = pd.DataFrame(results)
        if not ranked_df.empty:
            ranked_df = ranked_df.sort_values(by='total_non_mortgage_cost', ascending=True).head(top_n)
        return ranked_df
