#!/bin/bash

set -euo pipefail

CURRENT_DIR=$(pwd)
INPUT_DIR=$(realpath $CURRENT_DIR/contentvecjp/input)
YAML_CONFIG=$(realpath $INPUT_DIR/contentvec.yaml)
METADATA=$(realpath $INPUT_DIR/input_100/metadata)
LABEL_DIR=$(realpath $INPUT_DIR/input_100/label)
SPK2INFO=$(realpath $INPUT_DIR/input_100/metadata/spk2info.dict)

mkdir -pv $CURRENT_DIR/logs
RUN_LOG=$CURRENT_DIR/logs/log_run.log

# This script runs the training of the ContentVecJP model using the train_contentvec.py script.
# on single node, single GPU setup.
python -u train_contentvec.py -i $YAML_CONFIG \
    --override_config task.data="'$METADATA'" \
    task.label_dir="'$LABEL_DIR'" \
    task.spk2info="'$SPK2INFO'" \
    optimization.update_freq="36" \
    2>&1 | tee $RUN_LOG || exit 1
