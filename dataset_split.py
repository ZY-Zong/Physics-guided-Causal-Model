# Ref: Metadrive - Scenario Description
# https://metadrive-simulator.readthedocs.io/en/latest/scenario_description.html?highlight=waymo

import os
import pickle
from pathlib import Path

import tqdm
import numpy as np

import metadrive.scenario.utils as sd_utils
from metadrive.engine.asset_loader import AssetLoader
from metadrive.scenario.scenario_description import ScenarioDescription as SD

## Specify data path and resolve it
waymo_data = '/data2/zhenyu/dataset/ScenarioNet/waymo'
dataset_path = waymo_data
new_dataset_path = "/data2/zhenyu/dataset/ScenarioNet/waymo-filtered"

new_dataset_path = Path(new_dataset_path).resolve()
if not os.path.isdir(new_dataset_path):
    os.makedirs(new_dataset_path)

print(f"Reading existing dataset at: {dataset_path}")
print(f"Will save new dataset at: {new_dataset_path}")
print("\n")

# Read data summary
scenario_summaries, scenario_ids, dataset_mapping = sd_utils.read_dataset_summary(dataset_path)

num_scenarios = len(scenario_ids)
print(f"Original data contains {num_scenarios} scenarios.")

# Define a filter function that return True if the scenario is accepted - Example:
def filter(scenario):
    # Get the number of traffic light
    num_tl = len(scenario[SD.DYNAMIC_MAP_STATES])
    # You can also get the number from metadata (recommended)
    num_tl_from_metadata = scenario[SD.METADATA][SD.SUMMARY.NUMBER_SUMMARY][SD.SUMMARY.NUM_TRAFFIC_LIGHTS]
    assert num_tl_from_metadata == num_tl
    print(f"We found {num_tl} traffic lights in scenario {scenario[SD.ID]}")
    has_traffic_light = num_tl > 0
    return has_traffic_light

# Filter-related parameters
split_percent = 0.1
new_num_scenarios = int(num_scenarios * split_percent)
np.random.seed(42)
accpted_scenario_indices = np.random.choice(num_scenarios, size=new_num_scenarios, replace=False)

# Iterate over all scenarios
remove_scenarios = []
new_mapping = {}
for i, file_name in enumerate(tqdm.tqdm(scenario_summaries.keys(), desc="Filter Scenarios"), start=0):
    abs_path = Path(dataset_path) / dataset_mapping[file_name] / file_name
    abs_path_to_file_dir = Path(dataset_path) / dataset_mapping[file_name]
    
    # Read in scenario object
    scenario = sd_utils.read_scenario_data(abs_path)
    
    # Filter
    if i not in accpted_scenario_indices:
        remove_scenarios.append(file_name)
    
    # Translate the relative path in mapping to the new location
    new_mapping[file_name] = os.path.relpath(abs_path_to_file_dir, new_dataset_path)
print("\n")

# Pop out filtered scenarios
for file in remove_scenarios:
    scenario_summaries.pop(file)
    new_mapping.pop(file)

summary_file_path = new_dataset_path / SD.DATASET.SUMMARY_FILE
with open(summary_file_path, "wb") as file:
    pickle.dump(scenario_summaries, file)
print(f"Summary file is saved at: {summary_file_path}")

mapping_file_path = new_dataset_path / SD.DATASET.MAPPING_FILE
with open(mapping_file_path, "wb") as file:
    pickle.dump(new_mapping, file)
print(f"Mapping file is saved at: {summary_file_path}")

# Verify
_, _, new_mapping = sd_utils.read_dataset_summary(new_dataset_path)
print(f"\nLet's verify if the new dataset is valid."
      f"\n{len(new_mapping)} scenarios are in the new dataset."
      f"\nThe new mapping:\n{new_mapping}")