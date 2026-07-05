#!/bin/bash
# Args: tag gpu port rank freeze seed
tag=$1; gpu=$2; port=$3; rank=$4; freeze=$5; seed=$6
docker exec gdn2-dev bash -lc "rm -rf /work/out/$tag; mkdir -p /work/out/$tag"
ENV=""; [ "$freeze" = "1" ] && ENV="-e GDN2_FREEZE_LAMBDA=1"
docker exec -d -e CUDA_VISIBLE_DEVICES=$gpu -e SLURM_NNODES=1 -e PYTHONPATH=/workspace/gdn2 \
  -e HF_HOME=/work/hf -e TRITON_CACHE_DIR=/work/triton -e WANDB_MODE=disabled -e TOKENIZERS_PARALLELISM=false \
  -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=$port $ENV \
  gdn2-dev bash -lc "cd /workspace/gdn2 && python -u pretrain.py \
    --use_stream_tok --corpus_name fineweb-edu-sample \
    --train_data_dir_raw /work/data/fwe --val_data_dir_raw /work/data/fwe --val_type val \
    --model_name gdn2_small --gdn2_rank $rank \
    --train_config tsz512x4k_15B --exp_name $tag \
    --output_root /work/out/$tag --interactive_job --debug \
    --learning_rate 4e-4 --micro_batch_size 8 --ga 1 --max_steps 30000 --warmup_steps 500 \
    --save_step_interval 999999 --eval_step_interval 999999 --seed $seed \
    --train_num_workers 2 --val_num_workers 1 > /work/out/$tag/train.log 2>&1"
echo "launched $tag (rank=$rank freeze=$freeze seed=$seed) gpu $gpu"
