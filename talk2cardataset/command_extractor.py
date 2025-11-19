import json

input_path = "train_commands.json"  # path to your file
output_path = "extracted_commands.txt"

commands = []

with open(input_path, 'r', encoding='utf-8') as file:
    for line in file:
        try:
            data = json.loads(line)
            for item in data.get("commands", []):
                cmd = item.get("command")
                if cmd:
                    commands.append(cmd)
        except json.JSONDecodeError:
            continue  # skip malformed lines

# Save to a text file (one command per line)
with open(output_path, 'w', encoding='utf-8') as f_out:
    for command in commands:
        f_out.write(command + '\n')

print(f"Extracted {len(commands)} commands to {output_path}")
