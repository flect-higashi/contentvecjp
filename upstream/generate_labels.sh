#!/bin/bash
#!/bin/bash

set -euo pipefail

# global settings
## Set paths
CURRENT_DIR=$(pwd)
PROJ_ROOT=$(realpath $CURRENT_DIR/..)
JVS_ROOT=$PROJ_ROOT/jvs_ver1
JVS_CONVERTED_ROOT=$PROJ_ROOT/jvs
OUTDIR_TEACHER_LABEL=$CURRENT_DIR/teacher_labels
OUTDIR_JVS=$OUTDIR_TEACHER_LABEL/jvs
OUTDIR_REAZON=$OUTDIR_TEACHER_LABEL/reazonspeech
REAZON_ROOT=$PROJ_ROOT/ReazonSpeech

## set processing parameters
FEAT_TYPE=hubert-jp
LAYER_INDEX=7
NUM_RANK=40
NUM_CLUSTER=100
NUM_GPU=1

## set log file
mkdir -pv $CURRENT_DIR/logs/jvs
mkdir -pv $CURRENT_DIR/logs/reazonspeech
RUN_LOG_JVS=$CURRENT_DIR/logs/jvs/log_run.log
RUN_LOG_REAZON=$CURRENT_DIR/logs/reazonspeech/log_run.log
RUN_LOG_FINAL=$CURRENT_DIR/logs/log_run_final.log
COMPLETE_LOG=$CURRENT_DIR/logs/log_complete.log

# 0. downsample jvs
# Check if JVS_ROOT exists and is not empty
if [ ! -d "$JVS_ROOT" ]; then
    echo "Error: JVS_ROOT directory '$JVS_ROOT' does not exist."
    echo "Please download the JVS dataset first."
    exit 1
elif [ ! "$(ls -A $JVS_ROOT)" ]; then
    echo "Error: JVS_ROOT directory '$JVS_ROOT' is empty."
    echo "Please download the JVS dataset first."
    exit 1
else
    echo "JVS_ROOT directory found: $JVS_ROOT"
    echo "Contents: $(ls -1 $JVS_ROOT | head -5 | tr '\n' ' ')..."
fi
echo "Start process..." | tee $COMPLETE_LOG
cp -v modified_speech_resynthesis/*.py speech-resynthesis/
python jvs/downsample_sr.py --srcdir $JVS_ROOT --outdir $JVS_CONVERTED_ROOT --pad \
    2>&1 | tee $RUN_LOG_JVS || exit 1;
echo "Process 0 complete." | tee -a $COMPLETE_LOG

# 1. create tsv file for jvs dataset
python jvs/create_tsv_jvs.py --jvs_root $JVS_CONVERTED_ROOT --outdir $OUTDIR_JVS \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 1 complete." | tee -a $COMPLETE_LOG

# 2. Extract HuBERT features and create k-means labels
# Note that each part is done separately to reduce the memory usage
python dump_features.py \
    --root-dir $JVS_CONVERTED_ROOT \
    --train-tsv $OUTDIR_JVS/train.tsv \
    --valid-tsv $OUTDIR_JVS/valid.tsv \
    --feat-type  $FEAT_TYPE \
    --exp-dir $OUTDIR_JVS \
    --layer-index $LAYER_INDEX \
    --num-rank $NUM_RANK \
    --num-cluster $NUM_CLUSTER \
    --percent 0.1 \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 2-a complete." | tee -a $COMPLETE_LOG

python get_kmeans_label.py \
    --root-dir $JVS_CONVERTED_ROOT \
    --train-tsv $OUTDIR_JVS/train.tsv \
    --valid-tsv $OUTDIR_JVS/valid.tsv \
    --feat-type  $FEAT_TYPE \
    --exp-dir $OUTDIR_JVS \
    --layer-index $LAYER_INDEX \
    --num-rank $NUM_RANK \
    --num-cluster $NUM_CLUSTER \
    --percent 0.1 \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 2-b complete." | tee -a $COMPLETE_LOG

# 3. Prepare for training resynthesis model
#   a. Parse HuBERT codes into text files
python speech-resynthesis/scripts/parse_hubert_codes.py \
    --codes $OUTDIR_JVS/data/hubert-jp_${LAYER_INDEX}_${NUM_CLUSTER}/label/train.km \
    --manifest $OUTDIR_JVS/train.tsv \
    --outdir $OUTDIR_JVS/parsed_text \
    --tt 0.0 --cv 0.05 \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 3-a complete." | tee -a $COMPLETE_LOG

#   b. Compute F0 statistics and create train spk2info file
python jvs/create_contentvec_dict_jvs.py \
    -t $OUTDIR_JVS/train.tsv \
    --train_only \
    -i $JVS_CONVERTED_ROOT \
    -o $OUTDIR_JVS/spk2info_jvs.dict \
    --create_f0_stats --f0_stats_output $OUTDIR_JVS/f0_stats_jvs.th \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 3-b complete." | tee -a $COMPLETE_LOG

# 4. Train F0 VQ-VAE model
torchrun --nproc_per_node 1 speech-resynthesis/train_f0_vq.py \
    --checkpoint_path $OUTDIR_JVS/checkpoints/jvs_f0_vq \
    --config $OUTDIR_JVS/f0_jvs.json \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 4 complete." | tee -a $COMPLETE_LOG

# 5. Train resynthesis model using HuBERT features and F0 VQ labels
torchrun --nproc_per_node $NUM_GPU speech-resynthesis/train.py \
    --checkpoint_path $OUTDIR_JVS/checkpoints/jvs_${FEAT_TYPE} \
    --config $OUTDIR_JVS/${FEAT_TYPE}_jvs_${NUM_CLUSTER}_lut.json \
    --training_steps 460000 \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 5 complete." | tee -a $COMPLETE_LOG


# 6. Prepare for find best checkpoint
#   a. Create dev spk2info file
python jvs/create_contentvec_dict_jvs.py \
    -t $OUTDIR_JVS/valid.tsv \
    --train_only \
    --input $JVS_CONVERTED_ROOT \
    --output $OUTDIR_JVS/converted_audio/spk2info_jvs_dev.dict \
    --create_f0_stats --f0_stats_output $OUTDIR_JVS/converted_audio/f0_stats_jvs_dev.th \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 6-a complete." | tee -a $COMPLETE_LOG
#   b. Create conversion list and dict
python jvs/create_convert_list_jvs.py \
    --input_file $OUTDIR_JVS/parsed_text/train.txt \
    --output_file $OUTDIR_JVS/converted_audio/dev.txt \
    --source_dict $OUTDIR_JVS/spk2info_jvs.dict \
    --target_dict $OUTDIR_JVS/converted_audio/spk2info_jvs_dev.dict \
    --output_dict $OUTDIR_JVS/converted_audio/spk2info_infer.dict \
    --mapping_table $OUTDIR_JVS/converted_audio/mapping_table.txt \
    --num_speakers 5 \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 6-b complete." | tee -a $COMPLETE_LOG
#   c. Update path of spk2info files
python update_config.py \
    $OUTDIR_JVS/checkpoints/jvs_${FEAT_TYPE}/config.json \
    $OUTDIR_JVS/converted_audio/spk2info_infer.dict \
    --output_dir $OUTDIR_JVS/converted_audio \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 6-c complete." | tee -a $COMPLETE_LOG

# 7. Resynthesis (convert) audio to find best checkpoint using dev set
torchrun --nproc_per_node $NUM_GPU speech-resynthesis/resynthesis_audio.py \
    --input_code_file $OUTDIR_JVS/converted_audio/dev.txt \
    --checkpoint_file $OUTDIR_JVS/checkpoints/jvs_${FEAT_TYPE} \
    --config $OUTDIR_JVS/converted_audio/config.json \
    --run-all -n -1 \
    --output_dir $OUTDIR_JVS/converted_audio \
    --keep-path-jvs \
    --num-workers 1 \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 7 complete." | tee -a $COMPLETE_LOG

# 8. Find the best checkpoint using the converted audio
python jvs/find_best_ckpt_jvs.py \
    $OUTDIR_JVS/converted_audio \
    --speaker_dict $OUTDIR_JVS/converted_audio/spk2info_jvs_dev.dict \
    --mapping_table $OUTDIR_JVS/converted_audio/mapping_table.txt \
    --output $OUTDIR_JVS/converted_audio/best_ckpt.json \
    2>&1 | tee -a $RUN_LOG_JVS || exit 1;
echo "Process 8 complete." | tee -a $COMPLETE_LOG

BEST_CKPT=$(python -c "import json; print(json.load(open('$OUTDIR_JVS/converted_audio/best_ckpt.json'))['best_ckpt'])")

# 9. download reazonspeech dataset and save to $REAZON_ROOT
python reazonspeech/download_reazonspeech.py --orgaize --remove_cache \
    2>&1 | tee $RUN_LOG_REAZON || exit 1;
echo "Process 9 complete." | tee -a $COMPLETE_LOG

# 10. Prepare for find best speaker by converting ReazonSpeech to jvs speaker
#   a. select speakers for reazonspeech dataset
python reazonspeech/select_speakers_reazonspeech.py \
    --audio_root $REAZON_ROOT \
    --outdir $OUTDIR_REAZON/selected_speakers #\
    2>&1 | tee -a $RUN_LOG_REAZON || exit 1;
echo "Process 10-a complete." | tee -a $COMPLETE_LOG
#   b. Extract HuBERT features and create k-means labels for selected speakers
python dump_features.py \
    --root-dir $REAZON_ROOT \
    --train-tsv $OUTDIR_REAZON/selected_speakers/train_pre.tsv \
    --valid-tsv $OUTDIR_REAZON/selected_speakers/valid_pre.tsv \
    --feat-type  $FEAT_TYPE \
    --exp-dir $OUTDIR_REAZON/selected_speakers \
    --layer-index $LAYER_INDEX \
    --num-rank $NUM_RANK \
    --num-cluster $NUM_CLUSTER \
    --percent 0.1 \
    2>&1 | tee -a $RUN_LOG_REAZON || exit 1;
echo "Process 10-b-a complete." | tee -a $COMPLETE_LOG

python get_kmeans_label.py \
    --root-dir $REAZON_ROOT \
    --train-tsv $OUTDIR_REAZON/selected_speakers/train_pre.tsv \
    --valid-tsv $OUTDIR_REAZON/selected_speakers/valid_pre.tsv \
    --feat-type  $FEAT_TYPE \
    --exp-dir $OUTDIR_REAZON/selected_speakers \
    --layer-index $LAYER_INDEX \
    --num-rank $NUM_RANK \
    --num-cluster $NUM_CLUSTER \
    --percent 0.1 \
    2>&1 | tee -a $RUN_LOG_REAZON || exit 1;
echo "Process 10-b-b complete." | tee -a $COMPLETE_LOG
#   c. create spk2info and f0 files for reazonspeech dataset
python reazonspeech/create_contentvec_dict_reazonspeech.py \
    -t $OUTDIR_REAZON/selected_speakers/valid_pre.tsv --train_only \
    --output $OUTDIR_REAZON/selected_speakers/spk2info_dev_reazonspeech.dict \
    --create_f0_stats --f0_stats_output $OUTDIR_REAZON/selected_speakers/f0_stats_reazonspeech_dev.th \
    2>&1 | tee -a $RUN_LOG_REAZON || exit 1;
echo "Process 10-c complete." | tee -a $COMPLETE_LOG
#   d. Parse HuBERT codes into text files
python speech-resynthesis/scripts/parse_hubert_codes.py \
    --codes $OUTDIR_REAZON/selected_speakers/data/${FEAT_TYPE}_${LAYER_INDEX}_${NUM_CLUSTER}/label/valid.km \
    --manifest $OUTDIR_REAZON/selected_speakers/valid_pre.tsv  \
    --outdir $OUTDIR_REAZON/selected_speakers/parsed_text \
    --tt 0.0 --cv 0.0 \
    2>&1 | tee -a $RUN_LOG_REAZON || exit 1;
echo "Process 10-d complete." | tee -a $COMPLETE_LOG
#  e. Create conversion list and dict from reazonspeech to jvs
python reazonspeech/convert_jvs_reazonspeech.py \
    --jvs_txt $OUTDIR_JVS/parsed_text/train.txt \
    --reazonspeech_txt $OUTDIR_REAZON/selected_speakers/parsed_text/train.txt \
    --source_dict $OUTDIR_REAZON/selected_speakers/spk2info_dev_reazonspeech.dict \
    --target_dict $OUTDIR_JVS/spk2info_jvs.dict \
    --output $OUTDIR_REAZON/selected_speakers/dict_dir \
    2>&1 | tee -a $RUN_LOG_REAZON || exit 1;
echo "Process 10-e complete." | tee -a $COMPLETE_LOG
#  f. Update path of spk2info files
python update_config.py \
    $OUTDIR_REAZON/config.json \
    $OUTDIR_REAZON/selected_speakers/dict_dir \
    --f0_path $OUTDIR_REAZON/selected_speakers/f0_stats_reazonspeech_dev.th \
    2>&1 | tee -a $RUN_LOG_REAZON || exit 1;
echo "Process 10-f complete." | tee -a $COMPLETE_LOG

# 11. Again, resynthesis (convert) audio using the best checkpoint
for d in "$OUTDIR_REAZON/selected_speakers/dict_dir"/*/; do
    [[ -d "$d" ]] || continue
    id="${d%/}"; id="${id##*/}"
    [[ "$id" =~ ^[0-9]+$|^jvs[0-9]{3}$ ]] || continue
    torchrun --nproc_per_node $NUM_GPU speech-resynthesis/resynthesis_audio.py \
        --input_code_file "$OUTDIR_REAZON/selected_speakers/parsed_text/train.txt" \
        --checkpoint_file "$OUTDIR_JVS/checkpoints/jvs_${FEAT_TYPE}/$BEST_CKPT" \
        --config "$OUTDIR_REAZON/selected_speakers/dict_dir/$id/config.json" \
        -n -1 \
        --output_dir "$OUTDIR_REAZON/selected_speakers/dict_dir/$id" \
        --num-workers 1 \
        2>&1 | tee -a $RUN_LOG_REAZON || exit 1;
done
echo "Process 11 complete." | tee -a $COMPLETE_LOG

# 12. Find the best speaker
python jvs/find_best_ckpt_jvs.py \
    $OUTDIR_REAZON/selected_speakers/dict_dir \
    --speaker_dict $OUTDIR_JVS/spk2info_jvs.dict \
    --output $OUTDIR_REAZON/selected_speakers/best_speaker.json \
    2>&1 | tee -a $RUN_LOG_REAZON || exit 1;
echo "Process 12 complete." | tee -a $COMPLETE_LOG
BEST_SPEAKER=$(python -c "import json; print(json.load(open('$OUTDIR_REAZON/selected_speakers/best_speaker.json'))['best_ckpt'])")


####
#### Now, process all ReazonSpeech data with the best speaker and best checkpoint
####
#
ALL_DATA=$OUTDIR_REAZON/all_data
# 13. Create tsv file for all data
python reazonspeech/create_tsv_reazonspeech.py \
    --reazonspeech_root $REAZON_ROOT \
    --outdir $ALL_DATA \
    2>&1 | tee $RUN_LOG_FINAL || exit 1;
echo "Process 13 complete." | tee -a $COMPLETE_LOG
# 14. Extract HuBERT features and create k-means labels for all data
python dump_features.py \
    --root-dir $REAZON_ROOT \
    --train-tsv $ALL_DATA/train.tsv \
    --valid-tsv $ALL_DATA/valid.tsv \
    --feat-type  $FEAT_TYPE \
    --exp-dir $ALL_DATA \
    --layer-index $LAYER_INDEX \
    --num-rank $NUM_RANK \
    --num-cluster $NUM_CLUSTER \
    --percent 0.1 \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 14-a complete." | tee -a $COMPLETE_LOG

python get_kmeans_label.py \
    --root-dir $REAZON_ROOT \
    --train-tsv $ALL_DATA/train.tsv \
    --valid-tsv $ALL_DATA/valid.tsv \
    --feat-type  $FEAT_TYPE \
    --exp-dir $ALL_DATA \
    --layer-index $LAYER_INDEX \
    --num-rank $NUM_RANK \
    --num-cluster $NUM_CLUSTER \
    --percent 0.1 \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 14-b complete." | tee -a $COMPLETE_LOG

# 15. Prepare for inference for all data
#   a. Parse HuBERT codes into text files for all data
python speech-resynthesis/scripts/parse_hubert_codes.py \
    --codes $ALL_DATA/data/${FEAT_TYPE}_${LAYER_INDEX}_${NUM_CLUSTER}/label/train.km \
    --manifest $ALL_DATA/train.tsv \
    --outdir $ALL_DATA/parsed_text \
    --tt 0.0 --cv 0.0 \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
cat $ALL_DATA/parsed_text/train.txt >> $ALL_DATA/parsed_text/dev.txt
python speech-resynthesis/scripts/parse_hubert_codes.py \
    --codes $ALL_DATA/data/${FEAT_TYPE}_${LAYER_INDEX}_${NUM_CLUSTER}/label/valid.km \
    --manifest $ALL_DATA/valid.tsv \
    --outdir $ALL_DATA/parsed_text \
    --tt 0.0 --cv 0.0 \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo >> $ALL_DATA/parsed_text/dev.txt
cat $ALL_DATA/parsed_text/train.txt >> $ALL_DATA/parsed_text/dev.txt
echo "Process 15-a complete." | tee -a $COMPLETE_LOG
#   b. Compute F0 statistics and create train spk2info file for all data
python reazonspeech/create_contentvec_dict_reazonspeech.py -t $ALL_DATA/train.tsv \
    -v $ALL_DATA/valid.tsv \
    -o $ALL_DATA/spk2info.dict \
    --create_f0_stats --f0_stats_output $ALL_DATA/f0_stats_reazonspeech.th \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 15-b complete." | tee -a $COMPLETE_LOG
#   c. Create conversion list and dict
python reazonspeech/create_all_convert_list_reazonspeech_jvs.py \
    --source_dict $ALL_DATA/spk2info.dict \
    --target_dict $OUTDIR_JVS/spk2info_jvs.dict \
    --target_id $BEST_SPEAKER \
    --output_dict $ALL_DATA/spk2info_infer_all.dict \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 15-c complete." | tee -a $COMPLETE_LOG

#  d. Update path of spk2info files
python update_config.py \
    $OUTDIR_REAZON/config.json \
    $ALL_DATA/spk2info_infer_all.dict \
    --output_dir $ALL_DATA \
    --f0_path $ALL_DATA/f0_stats_reazonspeech.th \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 15-d complete." | tee -a $COMPLETE_LOG

# 16. Finally, resynthesis (convert) audio for all data using the best checkpoint and the best speaker
# keep-path-libri option is used to keep the (LibriSpeech like) directory structure of ReazonSpeech dataset
torchrun --nproc_per_node $NUM_GPU speech-resynthesis/resynthesis_audio.py \
    --input_code_file $ALL_DATA/parsed_text/dev.txt \
    --checkpoint_file $OUTDIR_JVS/checkpoints/jvs_${FEAT_TYPE}/$BEST_CKPT \
    --config $ALL_DATA/config.json \
    -n -1 \
    --output_dir $ALL_DATA/converted_audio \
    --keep-path-libri \
    --num-workers 1 \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 16 complete." | tee -a $COMPLETE_LOG
# 17. Finally, Extract HuBERT features from converted audio and create k-means labels
python reazonspeech/create_tsv_reazonspeech.py \
    --reazonspeech_root $ALL_DATA/converted_audio \
    --outdir $ALL_DATA/converted_audio \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 17 complete." | tee -a $COMPLETE_LOG

# 18. Extract HuBERT features and create k-means labels for converted audio
python -u dump_features.py \
    --root-dir $ALL_DATA/converted_audio \
    --train-tsv $ALL_DATA/converted_audio/train.tsv \
    --valid-tsv $ALL_DATA/converted_audio/valid.tsv \
    --feat-type  $FEAT_TYPE \
    --exp-dir $ALL_DATA/converted_audio \
    --layer-index $LAYER_INDEX \
    --num-rank $NUM_RANK \
    --num-cluster $NUM_CLUSTER \
    --percent 0.1 \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 18-a complete." | tee -a $COMPLETE_LOG
python -u get_kmeans_label.py \
    --root-dir $ALL_DATA/converted_audio \
    --train-tsv $ALL_DATA/converted_audio/train.tsv \
    --valid-tsv $ALL_DATA/converted_audio/valid.tsv \
    --feat-type  $FEAT_TYPE \
    --exp-dir $ALL_DATA/converted_audio \
    --layer-index $LAYER_INDEX \
    --num-rank $NUM_RANK \
    --num-cluster $NUM_CLUSTER \
    --percent 0.1 \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 18-b complete." | tee -a $COMPLETE_LOG

#19. Create input directory for pretraining
mkdir -pv pretraining/input_$NUM_CLUSTER/label
cp -v $ALL_DATA/converted_audio/data/${FEAT_TYPE}_${LAYER_INDEX}_${NUM_CLUSTER}/label/*.km pretraining/input_$NUM_CLUSTER/label
for i in $(seq 0 $((NUM_CLUSTER - 1))); do
    echo "$i 1" >> pretraining/input_$NUM_CLUSTER/label/dict.km.txt
done
mkdir -pv pretraining/input_$NUM_CLUSTER/metadata
cp -v $ALL_DATA/spk2info.dict pretraining/input_$NUM_CLUSTER/metadata
sed "1s|.*|"$REAZON_ROOT"|" $ALL_DATA/converted_audio/train.tsv > pretraining/input_$NUM_CLUSTER/metadata/train.tsv
sed "1s|.*|"$REAZON_ROOT"|" $ALL_DATA/converted_audio/valid.tsv > pretraining/input_$NUM_CLUSTER/metadata/valid.tsv
cp -rv pretraining/input_$NUM_CLUSTER $PROJ_ROOT/contentvecjp/input/ \
    2>&1 | tee -a $RUN_LOG_FINAL || exit 1;
echo "Process 19 complete." | tee -a $COMPLETE_LOG
echo "All processes complete." | tee -a $COMPLETE_LOG
