### 零、环境准备

1. 机器申请 [Ai-studio开发机器申请链接](https://github.com/PaddlePaddle/community/tree/master/pfcc/call-for-contributions#%E9%A3%9E%E6%A1%A8%E7%BA%BF%E4%B8%8A%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83ai-studio)

2. 编译Paddle
```shell
cmake ..  -GNinja -DPY_VERSION=3.8 -DON_INFER=ON -DWITH_TESTING=ON -DWITH_INFERENCE_API_TEST=OFF -DWITH_MKL=ON -DWITH_GPU=ON -DWITH_MKLDNN=ON -DWITH_CUSTOM_DEVICE=OFF -DWITH_DISTRIBUTE=OFF
```

### 一、参考学习文档

#### IR&Pass Infra 相关

- IR Infra 设计 https://github.com/PaddlePaddle/Paddle/issues/55205 以及关联链接

- Pass Infra 开发 https://github.com/PaddlePaddle/Paddle/pull/54738 以及 PR 描述关联链接

- DRR 开发 https://github.com/PaddlePaddle/Paddle/pull/55859

#### Phi 算子库及定义 Codegen 相关

- [飞桨高可复用算子库 PHI 设计文档](https://github.com/PaddlePaddle/docs/blob/develop/docs/design/phi/design_cn.md)
- [OpKernel 迁移指南](https://github.com/PaddlePaddle/docs/blob/develop/docs/design/phi/kernel_migrate_cn.md)
- [算子定义生成体系建设--静态图算子自动生成](https://github.com/PaddlePaddle/community/blob/master/pfcc/call-for-contributions/paddle_autogen_code.md)
- [算子定义生成体系建设--静态图算子自动生成-第二期](https://github.com/PaddlePaddle/community/blob/master/pfcc/call-for-contributions/paddle_autogen_code_2.md)

### 二、工作内容

#### Fuse kernel 迁移至 Phi 与新 IR Fuse op 定义自动生成 [@Xinyu302](https://github.com/Xinyu302)

| Op                                                    | 后端       | 所属pass                                 | PR链接                                            | 优先级 | 备注 |
| ----------------------------------------------------- | ---------- | ---------------------------------------- | ------------------------------------------------- | ------ | ---- |
| multihead_matmul                                      | gpu        | multihead_matmul_fuse_pass.cc            | https://github.com/PaddlePaddle/Paddle/pull/56846 | P0     | done |
| conv2d_fusion                                         | gpu        | conv_elementwise_add_act_fuse_pass.cc    |                                                   | P0     |      |
| skip_layernorm                                        | gpu        | embedding_eltwise_layernorm_fuse_pass.cc |                                                   | P0     |      |
| fused_multi_transformer                               | gpu        | fuse_multi_transformer_layer_pass.cc     |                                                   | P0     |      |
| multihead_matmul_roformer                             | TRT        | multihead_matmul_roformer_fuse_pass.cc   |                                                   | P0     |      |
| fused_embedding_eltwise_layernorm                     | gpu        | embedding_eltwise_layernorm_fuse_pass.cc |                                                   | P0     |      |
| fuse_eleadd_transpose                                 | TRT        | elementwiseadd_transpose_pass.cc         |                                                   |        |      |
| layernorm_shift_partition                             | TRT        | layernorm_shift_partition_fuse_pass.cc   |                                                   |        |      |
| fusion_transpose_flatten_concat                       | gpu        | transpose_flatten_concat_fuse_pass.cc    |                                                   |        |      |
| fusion_repeated_fc_relu                               | cpu        | repeated_fc_relu_fuse_pass.cc            |                                                   |        |      |
| layernorm_shift_partition                             | TRT        | layernorm_shift_partition_fuse_pass.cc   |                                                   |        |      |
| fused_adam                                            | gpu        | fuse_adamw_op_pass.cc                    |                                                   |        |      |
| fused_attention                                       | gpu        | fused_attention_pass.cc                  |                                                   |        |      |
| fused_bias_dropout_residual_layer_norm                | gpu        | preln_residual_bias_fuse_pass.cc         |                                                   |        |      |
| fused_batch_norm_act                                  | gpu        | fuse_bn_act_pass.cc                      |                                                   |        |      |
| fused_bn_add_activation                               | gpu        | fuse_bn_add_act_pass.cc                  |                                                   |        |      |
| fused_elemwise_activation                             | both       |                                          |                                                   |        |      |
| fused_embedding_fc_lstm                               | cpu        | embedding_fc_lstm_fuse_pass.cc           |                                                   |        |      |
| fused_embedding_seq_pool                              | cpu        |                                          |                                                   |        |      |
| fused_fc_elementwise_layernorm                        | gpu        | fc_elementwise_layernorm_fuse_pass.cc    |                                                   |        |      |
| fused_feedforward                                     | gpu        | fused_feedforward_pass.cc                |                                                   |        |      |
| fused_gate_attention                                  | gpu        |                                          |                                                   |        |      |
| fused_gemm_epilogue                                   | gpu        | fuse_gemm_epilogue_pass.cc               |                                                   |        |      |
| fused_multi_transformer_int8                          | gpu        | fuse_multi_transformer_layer_pass.cc     |                                                   |        |      |
| fused_seqpool_cvm                                     | both       |                                          |                                                   |        |      |
| conv2d_inception_fusion                               | gpu        |                                          |                                                   |        |      |
| fusion_group                                          | gpu        | fusion_group_pass.cc                     |                                                   |        |      |
| fusion_gru                                            | cpu,MKLDNN | fc_gru_fuse_pass.cc                      |                                                   |        |      |
| fusion_lstm                                           | cpu,MKLDNN | fc_lstm_fuse_pass.cc                     |                                                   |        |      |
| fusion_repeated_fc_relu                               | cpu        | repeated_fc_relu_fuse_pass.cc            |                                                   |        |      |
| fusion_seqconv_eltadd_relu                            | cpu        | seqconv_eltadd_relu_fuse_pass.cc         |                                                   |        |      |
| fusion_seqexpand_concat_fc                            | cpu        | seq_concat_fc_fuse_pass.cc               |                                                   |        |      |
| fusion_seqpool_concat                                 | cpu        | seqpool_concat_fuse_pass.cc              |                                                   |        |      |
| fusion_seqpool_cvm_concat                             | cpu        | seqpool_cvm_concat_fuse_pass.cc          |                                                   |        |      |
| fusion_squared_mat_sub                                | cpu        | squared_mat_sub_fuse_pass.cc             |                                                   |        |      |
| fusion_transpose_flatten_concat                       | gpu        | transpose_flatten_concat_fuse_pass.cc    |                                                   |        |      |
| resnet_unit                                           | gpu        |                                          |                                                   |        |      |
| self_dp_attention                                     | cpu        | self_attention_fuse_pass.cc              |                                                   |        |      |
| skip_layernorm                                        | gpu        | skip_layernorm_fuse_pass.cc              |                                                   |        |      |
| yolo_box_head                                         | gpu        | yolo_box_fuse_pass.cc                    |                                                   |        |      |
| yolo_box_post                                         | gpu        | yolo_box_fuse_pass.cc                    |                                                                                                  |        |      |


#### Pass 推全
1. TODO


#### 常量折叠 Pass 与新 IR Infra 关键机制设计与实现 [@zhangyuqin1998](https://github.com/zhangyuqin1998)
1. 根据常量折叠Pass的需求对新IR中Parameter的机制与管理方式重新进行设计（需要熟悉训练和推理场景下IR Program的加载、保存、执行等关键流程）
2. 设计机制支持Op在Pass阶段进行常量计算

#### 新IR Pass 推理单测基础设施搭建 [@Xinyu302](https://github.com/Xinyu302)
在Python端打通新IR跑模型推理的流程（包括：模型加载，模型转换为新IR，Pass优化，模型推理执行），并封装为通用接口用于后续Pass推全时进行模型的批量验证。

