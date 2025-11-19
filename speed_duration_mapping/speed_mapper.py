class SpeedMapper:
    def __init__(self):
        # Speed in RPM
        self.speed_map = {
            "high": 300,
            "medium": 200,
            "low": 100
        }

    def naming_normalization(self, speed_val: dict):
        speed_str = speed_val["speed"].lower()

        if speed_str in ["fast", "high", "maximum"]:
            speed_val["speed"] = "high"
        elif speed_str in ["slow", "low", "minimum"]:
            speed_val["speed"] = "low"
        elif speed_str in ["medium", "normal"]:
            speed_val["speed"] = "medium"

        return speed_val

    def speed_normalization(self, speed_val: dict):
        speed_label = speed_val["speed"]
        if speed_label in self.speed_map:
            speed_val["number"] = self.speed_map[speed_label]
        else:
            speed_val["number"] = "<none>"

        return speed_val["number"]