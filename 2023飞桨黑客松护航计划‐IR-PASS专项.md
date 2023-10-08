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

编号 | Op | 后端 | 所属pass | PR
-- | -- | -- | -- | --
示例 | multihead_matmul | gpu | multihead_matmul_fuse_pass.cc | [PR#56846](https://github.com/PaddlePaddle/Paddle/pull/56846) 
示例 | conv2d_fusion | gpu | conv_elementwise_add_act_fuse_pass.cc |  
1 | fused_multi_transformer | gpu | fuse_multi_transformer_layer_pass.cc |  
2 | fused_multi_transformer_int8 | gpu | fuse_multi_transformer_layer_pass.cc |  
3 | fused_embedding_eltwise_layernorm | gpu | embedding_eltwise_layernorm_fuse_pass.cc |  
4 | fusion_transpose_flatten_concat | gpu | transpose_flatten_concat_fuse_pass.cc |  
5 | skip_layernorm | gpu | skip_layernorm_fuse_pass.cc |  
6 | fusion_transpose_flatten_concat | gpu | transpose_flatten_concat_fuse_pass.cc |  
7 | fc | cpu/gpu | fc_fuse_pass.cc |  
8 | fused_bias_dropout_residual_layer_norm | gpu | preln_residual_bias_fuse_pass.cc |  
9 | fused_bn_add_activation | gpu | fuse_bn_add_act_pass.cc |  
10 | fused_fc_elementwise_layernorm | gpu | fc_elementwise_layernorm_fuse_pass.cc |  
11 | fused_feedforward | gpu | fused_feedforward_pass.cc |  
12 | fused_attention | gpu | fused_attention_pass.cc |  
13 | self_dp_attention | cpu | self_attention_fuse_pass.cc |  
14 | fusion_repeated_fc_relu | cpu | repeated_fc_relu_fuse_pass.cc |  
15 | fusion_gru | cpu | fc_gru_fuse_pass.cc |  
16 | fusion_seqconv_eltadd_relu | cpu | seqconv_eltadd_relu_fuse_pass.cc |  
17 | fusion_seqexpand_concat_fc | cpu | seq_concat_fc_fuse_pass.cc |  
18 | fusion_squared_mat_sub | cpu | squared_mat_sub_fuse_pass.cc |  
19 | fusion_seqpool_concat | cpu | seqpool_concat_fuse_pass.cc |  
20 | fusion_seqpool_cvm_concat | cpu | seqpool_cvm_concat_fuse_pass.cc

#### Pass 推全
1. TODO

#### 常量折叠 Pass 与新 IR Infra 关键机制设计与实现 [@zhangyuqin1998](https://github.com/zhangyuqin1998)
1. 根据常量折叠Pass的需求对新IR中Parameter的机制与管理方式重新进行设计（需要熟悉训练和推理场景下IR Program的加载、保存、执行等关键流程）
2. 设计机制支持Op在Pass阶段进行常量计算
##### 推理流程梳理
###### 1. 准备工作
总的来说，深度学习模型是由网络结构+参数组成的。在 paddlepaddle 中，可以把网络和参数分别持久化在磁盘里。在推理场景中，我们需要把训练得到的网络和参数都加载到内存中，进行前向计算。这部分代码大体如下。
```PYTHON
# 加载网络结构
...
exe = static.Executor(place)
exe.run(static.default_startup_program())
prog = static.default_main_program()

# 加载参数
path = "./temp/model.pdparams"
state_dict_load = paddle.load(path)
prog.set_state_dict(state_dict_load)
```
正常的流程是先通过 default_startup_program 将 scope 等结构创建出来，再通过 set_state_dict() 加载参数。网络参数实际是个 dict。在 set_state_dict() 方法里根据这个 dict，调用 Variable 的 set_value() 方法将 value(Tensor/ndarray) 加载到 scope 里（默认使用 global_scope）。
###### 2. 执行器python前端
网络和参数都就绪之后，调用 Executor 的 run() 方法执行，这里以新执行器为例。新执行器会：
1. 创建 StandaloneExecutor实例
2. feed data
3. 调用 StandaloneExecutor::run
###### 3. 执行器c++后端
StandaloneExecutor 的构造函数依次做了几件重要的事情：
1. TranslateLegacyProgramToProgram，旧 IR 被翻译成新 IR
2. PdOpLowerToKernelPass，新 IR 绑定到 kernel
3. 创建 PassManager 并执行 pass
4. 创建 InterpreterCore，将 impl 构造为 NewIRInterpreter	**（直到这一步才用到 scope_，之前都没用到）**

其中真正负责执行的是 NewIRInterpreter。

**3.1 TranslateLegacyProgramToProgram**

1. GetParameterForSingleBlock
  a. 遍历 BlockDesc 的所有 OpDesc，再遍历每个 OpDesc 的所有 input_var_name
    ⅰ. 判断是否 is_parameter，判断是否 is_unseen_variable
    ⅱ. 如果同时 is_parameter 和 is_unseen_variable，就说明 need_get_parameter_op
    ⅲ. 如果 need_get_parameter_op，InsertGetParamaterOp。同时维护一个全局从 var_name 到 OpResult 的映射。调用 program_->SetParameter(var_name, nullptr)** 这里第二个参数为空，这也是常量折叠pass有问题的根本原因，因为ir翻译期间并没有引入scope，导致参数数据无法在此时被加载到program里**
2. TranslateBlock。根据不同的 op type 选择不同的 OpTranslateFn进行转换
3. SetParameterFromSingleBlock。如果 output 在 parameter_name_mappings_中已经存在了，说明这个 param 需要更新，说明 need_set_parameter_op

**3.2 PdOpLowerToKernelPass**

主要的处理逻辑是在 ProcessBlock() 方法中，遍历了 block 的每个 op，根据 OpYamlInfoParser 绑定 kernel 信息。

**3.3 NewIRInterpreter**

NewIRInterpreter 在构造函数中主要做了 BuildScope。scope 除了存储参数，还要存储中间的 tensor 数据。参数已经在之前被放入到 scope 里了，但 tensor 还没有，所以需要为这些 tensor 分配好内存，并用 scope 管理。

在执行 NewIRInterpreter::Run 时：
1. SolvePersisableVarNames。遍历所有 vars，把 Persisable 的 parameter 记录下来，parameter 不会被 gc 回收
2. BuildInstruction。遍历所有 op 然后 BuildPhiContext。从 scope 里拿到 var， 再根据 var 拿到 op 的输入和输出 tensor，放到 Context 里。这样 Kernel 在调用时就可以从 Context 里拿到 tensor 了。
3. PreAnalysis
4. TraceRunImpl 或 MultiThreadRunImpl，根据拓扑序和依赖关系调用 Instruction。
5. 根据 fetch list 获取返回值。

##### 新IR常量折叠问题分析
###### 1. 新 IR 常量折叠的主要改写逻辑
1. 根据 op 创建 temp_program
  a. 遍历 op 的 input value，拿到 param_name，再在原 program 中 GetParameter 获得 param。
  b. 在 temp_program 中 SetParameter 并构建 get_parameter_op
  c. 构建 output 类型
  d. 按照 op 构造临时 op，并添加 FetchOp
2. PdOpLowerToKernelPass，根据 temp_program 构造 kernel_program
3. 创建 InterpreterCore 并执行
4. 根据 fetch_list 取出 out_tensor
5. 根据 out_tensor 构造 pir::Parameter
6. 在 scope_ 中创建新 param_var，并把 out_tensor 赋值给 param_var
7. 在原 program 中 SetParameter
8. 插入 get_parameter_op 并替换子图

##### 2. 问题分析
可以看到，新IR常量折叠里主要存在两个问题：

问题一：需要从原 program 中获取 Parameter，但我们在 TranslateLegacyProgramToProgram 时，只记录了 param_name，并没有创建 Parameter 对象（见上面流程梳理3.1）。目前我们仍然是把 param 以 var 的形式存储在 scope 里了。而在 pass 阶段，并没有传入 scope，也就没法获得原 program 的参数。

问题二：需要单独构造出 temp program，并构造 InterpreterCore。其实可以直接调用 op 的 kernel。

##### 3. 解法
对于问题一，在 pass 阶段获取参数有两种做法：
* 把 scope 传入 TranslateLegacyProgramToProgram 阶段，这样可以从 scope 里拿到参数，创建 Parameter 对象，再通过 SetParameter 设置到 program 里。这样做的话，新 IR 体系下，就不需要把参数存储在 scope 里了。
* 把 scope 传入 PassManager，让 pass 在执行时也可以拿到参数。这样做就不需要在 program 的 Parameter 里维护 data 指针了。

_个人倾向于第二种解法_。从逻辑角度讲，既然我们认为 param 和 tensor 都是 variable，那么用同一种方式管理他们的数据才是更符合直觉的。都用 scope 来管理就足够了，没必要在 program 里的 Parameter 维护 data 指针。

对于问题二，其实我们在进入 pass 阶段前就已经完成 PdOpLowerToKernelPass 了，op 已经和 kernel 进行了绑定。我们完全可以_直接 SelectKernel 然后 BuildPhiContext，利用 kernel 和 scope 中的 param 完成计算_，并将计算结果作为新的 param 存储在 scope 里，之后和原来一样插入 get_parameter_op 并替换子图就 OK 了。（其实这个逻辑已经有类似的实现了，即 PhiKernelAdaptor。不过 PhiKernelAdaptor 要传入 program，然后顺序执行所有算子。我们的需求是只执行一个算子，所以不用传入整个 program，传入一个 op 就行了）


#### 新IR Pass 推理单测基础设施搭建 [@Xinyu302](https://github.com/Xinyu302)
在Python端打通新IR跑模型推理的流程（包括：模型加载，模型转换为新IR，Pass优化，模型推理执行），并封装为通用接口用于后续Pass推全时进行模型的批量验证。

