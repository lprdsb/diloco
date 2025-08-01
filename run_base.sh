export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export no_proxy=127.0.0.1,localhost
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=127.0.0.1,localhost

source /opt/miniconda3/bin/activate OpenDiLoCo 
conda activate OpenDiLoCo

current_time=$(date "+%Y%m%d%H%M%S")
output_dir=output/${current_time}

mkdir -p ${output_dir}

torchrun --nproc_per_node=2 --master_addr 127.0.0.1 --master_port 10108 \
    train_fsdp.py \
    --sharding-strategy NO_SHARD \
    --per-device-train-batch-size 16 \
    --precision bf16-mixed \
    --total-batch-size 32 \
    --total-steps 88_000 \
    --project OpenDiLoCo \
    --lr 4e-4 \
    --path_model PrimeIntellect/llama-150m-fresh \
    --log-activations-steps 200 \
    --ckpt.interval 8000 \
    --ckpt.path 150_ckpt \
    > $output_dir/log 2>&1 &