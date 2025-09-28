#!/bin/bash

RAW_DATA_DIR='/data/lixinying/tuh_reeg_8Hz/'
PREPROC_DIR='/data/lixinying/preprocessed_tuh_reeg_8Hz/'
SAVE_DIR="/home/lixinying/mamba_gcn/model_record/"
ADJ_MAT_DIR='/home/lixinying/mamba_gcn/data2/eeg_electrode_graph/adj_mx_3d.pkl'
BATCH_SIZE=8

python train.py \
    --dataset 'tuh' \
    --raw_data_dir $RAW_DATA_DIR \
    --preproc_dir $PREPROC_DIR \
    --max_seq_len 12 \
    --num_nodes 19 \
    --input_dim 4 \
    --output_dim 1 \
    --resolution 16 \
    --sampling_freq 8 \
    --gpu_id 1 \
    --train_batch_size $BATCH_SIZE \
    --test_batch_size $BATCH_SIZE \
    --num_workers 8 \
    --adj_mat_dir $ADJ_MAT_DIR \
    --model_name 's6' \
    --graph_learn_metric "self_attention" \
    --dropout 0.1 \
    --g_conv 'gine' \
    --num_gcn_layers 1 \
    --hidden_dim 128 \
    --num_temporal_layers 8 \
    --state_dim 64 \
    --bidirectional False \
    --temporal_model 's6_block' \
    --temporal_pool 'mean' \
    --graph_pool 'max' \
    --activation_fn 'leaky_relu' \
    --prune_method 'thresh_abs' \
    --thresh 0.1 \
    --use_prior False \
    --knn 2 \
    --residual_weight 0.6 \
    --regularizations 'feature_smoothing' 'degree' 'sparse' \
    --feature_smoothing_weight 0.05 \
    --degree_weight 0.05 \
    --sparse_weight 0.05 \
    --save_dir $SAVE_DIR \
    --metric_name 'auroc' \
    --eval_metrics 'F1' 'precision' 'recall' 'acc' 'auroc' \
    --metric_avg 'binary' \
    --lr_init 5e-4 \
    --l2_wd 5e-3 \
    --num_epochs 100 \
    --scheduler timm_cosine \
    --t_initial 100 \
    --warmup_t 5 \
    --optimizer adamw \
    --do_train False \
    --balanced_sampling True \
    --accumulate_grad_batches 1 \
    --gpus 1

