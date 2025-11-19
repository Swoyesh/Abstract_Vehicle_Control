from object_distance_detection.o_d_d import objectDetectionProcessor
import time

def test_object_detection():
    """Test the object detection processor"""
    processor = objectDetectionProcessor()
    
    # Test Case 1: Direct command (no detection needed)
    print("\n" + "🧪 TEST 1: Direct Command" + "\n")
    test_tokens_1 = {
        "plan": [
            {
                'action': 'move',
                'direction': 'left',
                'distance': '10',
                'duration': '',
                'speed': 'medium',
                'destination': ''
            }
        ]
    }
    result_1 = processor.process_tokens(test_tokens_1)
    print(f"Result: {result_1}\n")
    
    time.sleep(1)
    
    # Test Case 2: Object-based command (needs detection)
    print("\n" + "🧪 TEST 2: Object-Based Command" + "\n")
    test_tokens_2 = {
        "plan": [
            {
                'action': 'move',
                'direction': '',
                'distance': '',
                'duration': '',
                'speed': 'slow',
                'destination': 'bottle'
            }
        ]
    }

    result_2 = processor.process_tokens(test_tokens_2)
    print(f"Result: {result_2}\n")
    
    time.sleep(1)
    
    # Test Case 3: Partial command
    print("\n" + "🧪 TEST 3: Partial Command (has direction, needs distance)" + "\n")
    test_tokens_3 = {
        "plan": [
            {
                'action': 'approach',
                'direction': 'forward',
                'distance': '',
                'duration': '',
                'speed': 'fast',
                'destination': 'person'
            }
        ]
    }
    result_3 = processor.process_tokens(test_tokens_3)
    print(f"Result: {result_3}\n")
    
    processor.close()


if __name__ == "__main__":
    print("="*60)
    print("OBJECT DETECTION MODULE - TESTING")
    print("="*60)
    test_object_detection()