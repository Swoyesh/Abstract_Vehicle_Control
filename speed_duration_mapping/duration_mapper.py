import re
from speed_duration_mapping.speed_mapper import SpeedMapper

class DurationCalculator:
    """
    Calculates duration (in seconds) for a given distance and speed.
    Supports auto-conversion between duration, distance, and RPM-based speed.
    """

    def __init__(self):
        self.rpm_to_mps = {
            100: 0.6, 
            200: 1.2, 
            300: 1.8   
        }

    def get_speed_mps(self, rpm: int):
        """Return equivalent meters per second for a given RPM."""
        return self.rpm_to_mps.get(rpm, 0.4)

    def parse_distance(self, distance_input):
        """
        Extract numeric distance from various input formats.
        
        Args:
            distance_input: Can be string like "10m", float like 0.2, int, or "<none>"
        
        Returns:
            float: distance in meters, or "<none>" if invalid
        """
        # Handle None or <none>
        if distance_input is None or distance_input == "<none>":
            return "<none>"
        
        # Handle numeric input (float or int) - from object detection
        if isinstance(distance_input, (int, float)):
            return float(distance_input)
        
        # Handle string input - from parsed commands
        if isinstance(distance_input, str):
            # Remove whitespace
            distance_input = distance_input.strip()
            
            # Check for empty string
            if not distance_input:
                return "<none>"
            
            # Match patterns like "10m", "10.5m", or just "10"
            match = re.match(r"(\d+(\.\d+)?)m?", distance_input)
            if match:
                return float(match.group(1))
        
        return "<none>"

    def parse_duration(self, duration_str: str):
        """Extract numeric duration from '40s' or '2min'."""
        if not duration_str or duration_str == "<none>":
            return "<none>"
        if "min" in duration_str:
            return float(duration_str.replace("min", "")) * 60
        if "s" in duration_str:
            return float(duration_str.replace("s", ""))
        return "<none>"

    def calculate_duration(self, distance_m: float, rpm: int):
        """Calculate time (in seconds) given distance (m) and speed (rpm)."""
        speed_mps = self.get_speed_mps(rpm)
        if not distance_m or speed_mps == 0:
            raise ValueError("Invalid distance or speed.")
        duration_s = distance_m / speed_mps
        return round(duration_s, 2), speed_mps