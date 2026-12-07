from src.utils import resolve_path, list_images, read_json_file, verify_checksum
from src.constants import INPUT_GATE_CONTRACT_PATH
c = read_json_file(str(INPUT_GATE_CONTRACT_PATH))
w = resolve_path(c["vehicle_gate"]["weights"])
print(w, w.exists())
verify_checksum(str(w), c["vehicle_gate"]["sha256"])
print(len(list_images(str(resolve_path("data/raw/data1a/validation/01-whole")))))   # expect 230