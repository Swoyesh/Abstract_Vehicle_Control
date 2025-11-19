"""
Diagnostic script to check DurationCalculator class methods
Run this in your NLP_modeling directory
"""

import sys
import os

# Add the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

try:
    from speed_duration_mapping.duration_mapper import DurationCalculator
    
    print("✅ DurationCalculator imported successfully")
    print("\n📋 Available methods in DurationCalculator:")
    
    calc = DurationCalculator()
    
    # List all methods
    methods = [method for method in dir(calc) if not method.startswith('_')]
    for method in methods:
        print(f"  - {method}")
    
    # Check specific methods
    print("\n🔍 Checking specific methods:")
    print(f"  - has parse_duration: {hasattr(calc, 'parse_duration')}")
    print(f"  - has parse_distance: {hasattr(calc, 'parse_distance')}")
    print(f"  - has calculate_duration: {hasattr(calc, 'calculate_duration')}")
    print(f"  - has get_speed_mps: {hasattr(calc, 'get_speed_mps')}")
    
    # Try to call parse_duration
    print("\n🧪 Testing parse_duration method:")
    try:
        result = calc.parse_duration("10s")
        print(f"  ✅ parse_duration('10s') = {result}")
    except AttributeError as e:
        print(f"  ❌ AttributeError: {e}")
    except Exception as e:
        print(f"  ⚠️ Other error: {e}")
    
    # Print the file location
    import inspect
    print(f"\n📁 DurationCalculator loaded from: {inspect.getfile(DurationCalculator)}")
    
except ImportError as e:
    print(f"❌ Failed to import DurationCalculator: {e}")
except Exception as e:
    print(f"❌ Unexpected error: {e}")
    import traceback
    traceback.print_exc()