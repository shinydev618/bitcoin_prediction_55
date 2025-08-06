import time
import json
from datetime import datetime
from precog.utils.cm_data import CMData
from precog.utils.timestamp import to_str, to_datetime


def get_btc_price():
    """Fetch and display current BTC price"""
    try:
        # Initialize CMData (you may need to set your API key)
        cm = CMData()
        
        # Get current timestamp
        current_time = datetime.utcnow()
        
        # Query CM API for current BTC price
        price_data = cm.get_CM_ReferenceRate(
            assets="BTC",
            start=None,
            end=to_str(current_time),
            frequency="1s",
            limit_per_asset=1,
            paging_from="end",
            use_cache=False,
        )
        
        # Get current price
        btc_price = float(price_data["ReferenceRateUSD"].iloc[-1])
        
        # Display with timestamp
        timestamp = current_time.strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"[{timestamp}] BTC Price: ${btc_price:,.2f}")
        
        # Return price data for saving
        return {
            "timestamp": timestamp,
            "price": btc_price,
            "iso_timestamp": current_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        }
        
    except Exception as e:
        timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"[{timestamp}] Error fetching BTC price: {e}")
        return None


def save_prices_to_json(prices, filename="btc_prices.json"):
    """Save price data to JSON file"""
    try:
        with open(filename, 'w') as f:
            json.dump(prices, f, indent=2)
        print(f"Prices saved to {filename}")
    except Exception as e:
        print(f"Error saving to JSON: {e}")


def main():
    print("Starting BTC Price Monitor - Press Ctrl+C to stop")
    print("=" * 50)
    
    # Initialize price storage
    prices = []
    
    # Get initial price
    price_data = get_btc_price()
    if price_data:
        prices.append(price_data)
    
    # Run every minute
    try:
        while True:
            # Wait 60 seconds (1 minute)
            time.sleep(60)
            price_data = get_btc_price()
            if price_data:
                prices.append(price_data)
                # Save to JSON file after each update
                save_prices_to_json(prices)
    except KeyboardInterrupt:
        print("\nStopping BTC Price Monitor...")
        # Final save
        if prices:
            save_prices_to_json(prices)
            print(f"Total prices recorded: {len(prices)}")


if __name__ == "__main__":
    main() 