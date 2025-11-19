from normalization_module.normalization import load_normalization_model, normalize_command
from object_distance_detection.o_d_d import objectDetectionProcessor
from speed_duration_mapping.speed_mapper import SpeedMapper
from speed_duration_mapping.duration_mapper import DurationCalculator

class TokenAssembler:
    def __init__(self, plan_list):
        self.plan_list = plan_list
        self.tokenizer, self.model = load_normalization_model()

    def assemble(self):
        tokens_list = []
        for intent_dict in self.plan_list:
            final_tokens = {}
            processor = objectDetectionProcessor()
            final_intent_dict = processor.process_tokens(intent_dict)

            print("\n\n final dict:" + str(final_intent_dict))
    
            action = final_intent_dict.get("action", "<none>")
            direction = final_intent_dict.get("direction", "<none>")
            combined = f"{action}-{direction}"

            print("\n\n combined:" + combined)
    
            normalized_command = normalize_command(combined, self.tokenizer, self.model)
            normalized_parts = normalized_command.split("-")

            print("\n\n parts:" + str(normalized_parts))
    
            action = normalized_parts[0] if len(normalized_parts) > 0 else action
            direction = normalized_parts[1] if len(normalized_parts) > 1 else direction
            degree = normalized_parts[2] if len(normalized_parts) > 2 else "0"
    
            sm = SpeedMapper()
            speed_val = {'speed': intent_dict.get('speed', '<none>'), 'number': None}
            rpm = sm.speed_normalization(sm.naming_normalization(speed_val))
    
            calc = DurationCalculator()
            distance = calc.parse_distance(final_intent_dict.get("distance", "<none>"))
            duration_str = final_intent_dict.get("duration", "<none>")
            duration = calc.parse_duration(duration_str)
    
            if not duration and distance and rpm:
                duration, mps = calc.calculate_duration(distance, rpm)
            else:
                mps = calc.get_speed_mps(rpm)
    
            final_tokens = {
                'action': action,
                'direction': direction,
                'duration': duration,
                'distance': distance,
                'speed_rpm': rpm,
                'speed_mps': mps,
                'destination': final_intent_dict.get('destination', "<none>"),
                'degree': degree
            }
    
            tokens_list.append(final_tokens)

        return tokens_list
    
if __name__ == "__main__":
    t_assemble = TokenAssembler(plan_list = [
        {"action": "move", "direction": "south", "distance": "<none>", "destination": "<none>", "duration": "2min", "speed": "slow"},
    ])
    tokens = t_assemble.assemble()
    print(tokens)