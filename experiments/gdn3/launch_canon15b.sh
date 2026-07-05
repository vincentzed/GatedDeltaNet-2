#!/bin/bash
# Canonical 15B-token 1.3B run, resumable. Args: tag gpus_csv port rank [fused]
# - train_config tsz512x4k_15B + "1.3B" in exp name => canonical: max_tokens 15e9,
#   global batch 512x4096, micro 4, GA 16 (DP8), warmup 1% tokens, cosine to lr/10.
# - NO max_steps/ga/micro overrides; canonical save_step_interval=1000 keeps ONE
#   rolling latest-model-ckpt.pth (disk-safe by design).
# - Re-running the same command auto-resumes (out_dir exists => args.resume=True).
tag=$1; gpus=$2; port=$3; rank=$4; fused=${5:-0}
N=$(echo $gpus | tr ',' '\n' | grep -c .)
docker exec gdn2-dev bash -lc "mkdir -p /work/out/$tag"
ENV=""; [ "$fused" = "1" ] && ENV="-e GDN2_MIMO_FUSED=1"
docker exec -d -e CUDA_VISIBLE_DEVICES=$gpus -e SLURM_NNODES=1 -e PYTHONPATH=/workspace/gdn2 \
  -e HF_HOME=/work/hf -e TRITON_CACHE_DIR=/work/triton -e WANDB_MODE=disabled -e TOKENIZERS_PARALLELISM=false \
  -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=$port $ENV \
  gdn2-dev bash -lc "cd /workspace/gdn2 && python -u pretrain.py \
    --use_stream_tok --corpus_name fineweb-edu-sample \
    --train_data_dir_raw /work/data/fwe --val_data_dir_raw /work/data/fwe --val_type val \
    --model_name gdn2_1.3B --gdn2_rank $rank \
    --train_config tsz512x4k_15B --exp_name $tag \
    --output_root /work/out/$tag --interactive_job --debug \
    --learning_rate 4e-4 --seed 3407 --actual_train_time 1440 \
    --train_num_workers 3 --val_num_workers 1 >> /work/out/$tag/train.log 2>&1"
echo "launched $tag rank=$rank fused=$fused on GPUs=$gpus N=$N (canonical 15B tokens, resumable)"
