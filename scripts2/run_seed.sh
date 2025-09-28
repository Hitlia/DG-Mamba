#!/bin/bash
RAW_DATA_DIR="/data/lixinying/seed/seed_reeg_8hz_5fb_50/"
SAVE_DIR="/home/lixinying/mamba_gcn/model_record/"
BATCH_SIZE=8

python train.py \
    --dataset 'seed' \
    --raw_data_dir $RAW_DATA_DIR \
    --sampling_freq 8 \
    --num_nodes 62 \
    --max_seq_len 60 \
    --resolution 80 \
    --input_dim 5 \
    --output_dim 3 \
    --preprocess reeg \
    --train_batch_size $BATCH_SIZE \
    --test_batch_size 8 \
    --num_workers 8 \
    --rand_seed 123 \
    --gpu_id 2 \
    --model_name 'graphs4mer' \
    --graph_learn_metric "self_attention" \
    --dropout 0.4 \
    --g_conv 'gine' \
    --num_gcn_layers 1 \
    --hidden_dim 128 \
    --temporal_model 's6_block' \
    --num_temporal_layers 4 \
    --state_dim 64 \
    --bidirectional False \
    --temporal_pool 'last' \
    --prune_method 'thresh_abs' \
    --thresh 0.1 \
    --knn 3 \
    --activation_fn 'leaky_relu' \
    --graph_pool 'mean' \
    --use_prior False \
    --residual_weight 0.6 \
    --regularizations 'feature_smoothing' 'degree' 'sparse' \
    --feature_smoothing_weight 0.2 \
    --degree_weight 0.2 \
    --sparse_weight 0.2 \
    --save_dir $SAVE_DIR \
    --metric_name 'auroc' \
    --eval_metrics 'F1' 'auroc' 'acc' \
    --metric_avg 'macro' \
    --lr_init 1e-4 \
    --l2_wd 5e-3 \
    --num_epochs 100 \
    --scheduler timm_cosine \
    --t_initial 100 \
    --warmup_t 5 \
    --optimizer adamw \
    --do_train True \
    --balanced_sampling True \
    --accumulate_grad_batches 1 \
    --gpus 1
