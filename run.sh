export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export no_proxy=127.0.0.1,localhost
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=127.0.0.1,localhost

# export PEER=/ip4/127.0.0.1/tcp/30001/p2p/QmRovzP3WTZV4roVNtPLr5zS3rvsBh5yNAK1KkbuXaw7vc
# export WORLD_RANK=0

source /opt/miniconda3/bin/activate OpenDiLoCo 
conda activate OpenDiLoCo

./run_training.sh 1 2 auto \
    --sharding-strategy NO_SHARD \
    --per-device-train-batch-size 16 \
    --total-batch-size 32 \
    --precision bf16-mixed \
    --hv.local-steps 50 \
    --total-steps 88_000 \
    --project OpenDiLoCo \
    --hv.skip_load_from_peers \
    --lr 4e-4 \
    --path-model PrimeIntellect/llama-150m-fresh \
    --log-activations-steps 250 \
    --ckpt.interval 4975  \
    --ckpt.path 150_ckpt