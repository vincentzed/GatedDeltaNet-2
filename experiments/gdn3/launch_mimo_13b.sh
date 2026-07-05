#!/bin/bash
# Args: tag "gpus_csv" port rank freeze   (1.3B, 2B tokens, DP over given GPUs, matched to mega_none)
tag=$1; gpus=$2; port=$3; rank=$4; freeze=$5
N=$(echo $gpus | tr ',' '\n' | grep -c .)
GA=$(( 32 / (4*N) )); [ "$GA" -lt 1 ] && GA=1
STEPS=$(( 2000000000 / (4*N*4096) ))   # 2B real tokens (max_steps = micro-iters)
docker exec gdn2-dev bash -lc "rm -rf /work/out/$tag; mkdir -p /work/out/$tag"
ENV=""; [ "$freeze" = "1" ] && ENV="-e GDN2_FREEZE_LAMBDA=1"
docker exec -d -e CUDA_VISIBLE_DEVICES=$gpus -e SLURM_NNODES=1 -e PYTHONPATH=/workspace/gdn2 \
  -e HF_HOME=/work/hf -e TRITON_CACHE_DIR=/work/triton -e WANDB_MODE=disabled -e TOKENIZERS_PARALLELISM=false \
  -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=$port $ENV \
  gdn2-dev bash -lc "cd /workspace/gdn2 && python -u pretrain.py \
    --use_stream_tok --corpus_name fineweb-edu-sample \
    --train_data_dir_raw /work/data/fwe --val_data_dir_raw /work/data/fwe --val_type val \
    --model_name gdn2_1.3B --gdn2_rank $rank \
    --train_config tsz512x4k_15B --exp_name $tag \
    --output_root /work/out/$tag --interactive_job --debug \
    --learning_rate 4e-4 --micro_batch_size 4 --ga $GA --max_steps $STEPS --warmup_steps 400 \
    --save_step_interval 999999 --eval_step_interval 999999 --seed 3407 \
    --train_num_workers 3 --val_num_workers 1 > /work/out/$tag/train.log 2>&1"
echo "launched $tag rank=$rank freeze=$freeze on GPUs=$gpus N=$N GA=$GA STEPS=$STEPS (2B tok)"
