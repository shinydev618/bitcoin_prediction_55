import time
import json
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, List, Optional

import bittensor as bt
import pandas as pd
from tensorflow import keras

from precog.protocol import Challenge
from precog.utils.cm_data import CMData
from precog.utils.timestamp import to_datetime, to_str, get_before


class CustomMiner:
    def __init__(self, model_path: str = "model.h5", prices_file: str = "btc_prices.json"):
        """Initialize the custom miner with a trained model and price data file"""
        self.model_path = model_path
        self.prices_file = prices_file
        self.model = None
        self.cm = CMData()
        
        # Load the model
        self._load_model()
        
    def _load_model(self):
        """Load the trained model from h5 file"""
        try:
            self.model = keras.models.load_model(self.model_path)
            bt.logging.info(f"✅ Model loaded successfully from {self.model_path}")
        except Exception as e:
            bt.logging.error(f"❌ Failed to load model from {self.model_path}: {e}")
            raise
    
    def _load_prices_from_json(self) -> List[dict]:
        """Load BTC prices from JSON file"""
        try:
            with open(self.prices_file, 'r') as f:
                prices = json.load(f)
            bt.logging.debug(f"Loaded {len(prices)} price records from {self.prices_file}")
            return prices
        except FileNotFoundError:
            bt.logging.warning(f"Price file {self.prices_file} not found. Creating empty list.")
            return []
        except Exception as e:
            bt.logging.error(f"Error loading prices from {self.prices_file}: {e}")
            return []
    
    def _get_60_prices_before_timestamp(self, request_timestamp: str) -> Optional[np.ndarray]:
        """Get 60 most recent BTC prices from JSON file up to the request timestamp"""
        try:
            # Parse the request timestamp
            request_time = to_datetime(request_timestamp)
            
            # Load prices from JSON
            all_prices = self._load_prices_from_json()
            
            if not all_prices:
                bt.logging.warning("No price data available in JSON file")
                return None
            
            # Convert prices to DataFrame for easier filtering
            df = pd.DataFrame(all_prices)
            df['datetime'] = pd.to_datetime(df['iso_timestamp'])
            
            # Filter prices up to the request timestamp
            filtered_prices = df[df['datetime'] <= request_time].sort_values('datetime')
            
            bt.logging.info(f"Found {len(filtered_prices)} prices up to request time")
             
            # Take the last 60 prices
            last_60_prices = filtered_prices.tail(60)['price'].values
            
            # Ensure we have exactly 60 prices
            if len(last_60_prices) == 60:
                bt.logging.info(f"✅ Successfully retrieved 60 prices from JSON file")
                return last_60_prices.astype(np.float32)
            else:
                bt.logging.warning(f"Only {len(last_60_prices)} prices found, using current BTC price as fallback...")
                return self._get_current_btc_price_fallback()
                
        except Exception as e:
            bt.logging.error(f"Error getting 60 prices from JSON: {e}")
            return self._get_current_btc_price_fallback()
    
    def _get_current_btc_price_fallback(self) -> np.ndarray:
        """Emergency fallback: Get current BTC price and create 60 identical prices"""
        try:
            bt.logging.info("Getting current BTC price as emergency fallback...")
            
            # Get current timestamp
            current_time = datetime.utcnow()
            
            # Query CM API for current BTC price
            price_data = self.cm.get_CM_ReferenceRate(
                assets="BTC",
                start=None,
                end=to_str(current_time),
                frequency="1s",
                limit_per_asset=1,
                paging_from="end",
                use_cache=False,
            )
            
            # Get current price
            current_btc_price = float(price_data["ReferenceRateUSD"].iloc[-1])
            
            bt.logging.info(f"✅ Current BTC price: ${current_btc_price:,.2f}")
            
            # Create array of 60 identical prices
            prices = np.full(60, current_btc_price, dtype=np.float32)
            
            return prices
                
        except Exception as e:
            bt.logging.error(f"Error getting current BTC price: {e}")
            # Return default price if everything fails
            return np.full(60, 50000.0, dtype=np.float32)
    
    def _get_current_btc_price_fallback_with_interval(self) -> Tuple[float, Tuple[float, float]]:
        """Get current BTC price with interval as fallback"""
        try:
            # Get current timestamp
            current_time = datetime.utcnow()
            
            # Query CM API for current BTC price
            price_data = self.cm.get_CM_ReferenceRate(
                assets="BTC",
                start=None,
                end=to_str(current_time),
                frequency="1s",
                limit_per_asset=1,
                paging_from="end",
                use_cache=False,
            )
            
            # Get current price
            current_btc_price = float(price_data["ReferenceRateUSD"].iloc[-1])
            
            bt.logging.info(f"✅ Using current BTC price as fallback: ${current_btc_price:,.2f}")
            
            # Calculate interval using base miner logic
            current_timestamp = current_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            interval = self._calculate_prediction_interval(current_timestamp, current_btc_price)
            
            return float(current_btc_price), (float(interval[0]), float(interval[1]))
                
        except Exception as e:
            bt.logging.error(f"Error getting current BTC price with interval: {e}")
            # Return default values if everything fails
            return 50000.0, (49000.0, 51000.0)
    
    def _calculate_prediction_interval(self, timestamp: str, predicted_price: float) -> Tuple[float, float]:
        """Calculate prediction interval using base miner's logic but with predicted price"""
        try:
            current_time = datetime.utcnow()
            
            # Query CM API for current BTC price
            price_data = self.cm.get_CM_ReferenceRate(
                assets="BTC",
                start=None,
                end=to_str(current_time),
                frequency="1s",
                limit_per_asset=1,
                paging_from="end",
                use_cache=False,
            )
            
            # Get current price
            current_btc_price = float(price_data["ReferenceRateUSD"].iloc[-1])
            bt.logging.info(f"✅ Current BTC price: ${current_btc_price:,.2f}")

            # Set the time range to be 24 hours
            # Ensure both timestamps are correctly typed and set to UTC
            start_time = get_before(timestamp, days=1, minutes=0, seconds=0)
            end_time = to_datetime(timestamp)

            # Query CM API for sample standard deviation of the 1s residuals
            historical_price_data: pd.DataFrame = self.cm.get_CM_ReferenceRate(
                assets="BTC", start=to_str(start_time), end=to_str(end_time), frequency="1s"
            )
            residuals: pd.Series = historical_price_data["ReferenceRateUSD"].diff()
            sample_std_dev: float = float(residuals.std())

            # We have the standard deviation of the 1s residuals
            # We are forecasting forward 60m, which is 3600s
            # We must scale the 1s sample standard deviation to reflect a 3600s forecast
            # Make reasonable assumptions that the 1s residuals are uncorrelated and normally distributed
            # To do this naively, we multiply the std dev by the square root of the number of time steps
            time_steps: int = 3600
            naive_forecast_std_dev: float = sample_std_dev * (time_steps**0.5)

            # For a 90% prediction interval, we use the coefficient 1.64
            # Make reasonable assumptions that the 1s residuals are uncorrelated and normally distributed
            coefficient: float = 1.2
            
            bt.logging.info(f"   - Interval Width: ${coefficient * naive_forecast_std_dev:.2f}")

            # Calculate the lower bound and upper bound using predicted_price instead of point_estimate
            lower_bound: float = current_btc_price - coefficient * naive_forecast_std_dev
            upper_bound: float = current_btc_price + coefficient * naive_forecast_std_dev

            # Return the naive prediction interval for our forecast
            return float(lower_bound), float(upper_bound)
            
        except Exception as e:
            bt.logging.error(f"Error calculating prediction interval: {e}")
            # Return fallback interval
            return float(predicted_price - 1000.0), float(predicted_price + 1000.0)
    
    def _prepare_model_input(self, prices: np.ndarray) -> np.ndarray:
        """Prepare input data for the model"""
        # Normalize the prices (you may need to adjust this based on your model's training)
        # For now, using simple min-max normalization
        min_price = np.min(prices)
        max_price = np.max(prices)
        
        if max_price > min_price:
            normalized_prices = (prices - min_price) / (max_price - min_price)
        else:
            normalized_prices = prices / 100000.0  # Simple scaling if all prices are the same
        
        # Reshape for model input (assuming model expects shape (60, 1) or (1, 60))
        # Adjust this based on your model's expected input shape
        model_input = normalized_prices.reshape(1, -1)
        
        return model_input
    
    def predict_price(self, request_timestamp: str) -> Tuple[float, Tuple[float, float]]:
        """Make price prediction using the model"""
        try:
            # Get 60 historical prices
            historical_prices = self._get_60_prices_before_timestamp(request_timestamp)
            
            # DEBUG: Stop here to check historical_prices
            # print("=" * 50)
            # print("DEBUG: Historical Prices Data")
            # print("=" * 50)
            # print(f"historical_prices: {historical_prices}")
            # print(f"Min: {np.min(historical_prices) if historical_prices is not None else 'None'}")
            # print(f"Max: {np.max(historical_prices) if historical_prices is not None else 'None'}")
            # print("=" * 50)
            
            # Uncomment the line below to stop execution here
            # import pdb; pdb.set_trace()
            
            if historical_prices is None:
                bt.logging.error("Failed to get historical prices")
                return 50000.0, (49000.0, 51000.0)
            
            # Prepare input for model
            model_input = self._prepare_model_input(historical_prices)
            
            # DEBUG: Log model_input data
            # print("=" * 50)
            # print("DEBUG: Model Input Data")
            # print("=" * 50)
            # print(f"Type: {type(model_input)}")
            # print(f"Shape: {model_input.shape}")
            # print(f"Data type: {model_input.dtype}")
            # print(f"Min value: {np.min(model_input)}")
            # print(f"Max value: {np.max(model_input)}")
            # print(f"Mean value: {np.mean(model_input)}")
            # print(f"First 5 values: {model_input.flatten()[:5]}")
            # print(f"Last 5 values: {model_input.flatten()[-5:]}")
            # print(f"All values: {model_input.flatten()}")
            # print("=" * 50)
            
            # Make prediction
            try:
                prediction = self.model.predict(model_input, verbose=0)
            except Exception as e:
                bt.logging.error(f"Model prediction failed: {e}")
                return self._get_current_btc_price_fallback_with_interval()
            
            # Convert prediction back to price scale
            # The model returns a normalized value, so we need to denormalize it
            predicted_price = float(prediction[0][0])
            
            # Denormalize using the same min-max scaling used in normalization
            min_price = np.min(historical_prices)
            max_price = np.max(historical_prices)
            
            if max_price > min_price:
                real_price = predicted_price * (max_price - min_price) + min_price
            else:
                real_price = predicted_price * 100000.0  # Use the same scaling factor as normalization
            
            # Validate the prediction
            if not np.isfinite(real_price) or real_price <= 0:
                bt.logging.error(f"Invalid prediction value: {real_price}")
                return self._get_current_btc_price_fallback_with_interval()
            
            # Calculate prediction interval using base miner's logic
            prediction_interval = self._calculate_prediction_interval(request_timestamp, real_price)
            
            bt.logging.info(f"Model prediction: ${real_price:.2f} | Interval: ({prediction_interval[0]:.2f}, {prediction_interval[1]:.2f})")
            
            return real_price, prediction_interval
            
        except Exception as e:
            bt.logging.error(f"Error in prediction: {e}")
            # Return current BTC price as fallback
            return self._get_current_btc_price_fallback_with_interval()


def forward(synapse: Challenge, custom_miner: CustomMiner) -> Challenge:
    """Forward function for the custom miner"""
    total_start_time = time.perf_counter()
    
    bt.logging.info(
        f"👈 Received prediction request from: {synapse.dendrite.hotkey} for timestamp: {synapse.timestamp}"
    )
    
    # Make prediction using custom model
    prediction_start = time.perf_counter()
    predicted_price, prediction_interval = custom_miner.predict_price(synapse.timestamp)
    
    prediction_time = time.perf_counter() - prediction_start
    bt.logging.debug(f"⏱️ Model prediction took: {prediction_time:.3f} seconds")
    
    # Set the response
    synapse.prediction = predicted_price
    synapse.interval = list(prediction_interval)  # Convert tuple to list for Pydantic
    
    total_time = time.perf_counter() - total_start_time
    bt.logging.debug(f"⏱️ Total forward call took: {total_time:.3f} seconds")
    
    if synapse.prediction is not None:
        bt.logging.success(f"Predicted price: {synapse.prediction} | Predicted Interval: {synapse.interval}")
    else:
        bt.logging.info("No prediction for this request.")
    
    return synapse


# Example usage
if __name__ == "__main__":
    # Initialize the custom miner
    miner = CustomMiner(model_path="precog/miners/model.h5", prices_file="btc_prices.json")
    
    # Test prediction
    # test_timestamp = "2025-08-04T09:29:23.000Z"
    # price, interval = miner.predict_price(test_timestamp)
    # print(f"Test prediction for {test_timestamp}: ${price:.2f} | Interval: ({interval[0]:.2f}, {interval[1]:.2f})") 