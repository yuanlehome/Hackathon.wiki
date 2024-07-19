Hackathon第7期的项目是参与paddle PIR相关工作，故先阅读下目前的代码加深下印象。

### 前言
PIR是paddle的中间表示层，它会在静态图上做关于图优化的工作，同时我们也会基于它做一些算子融合方面的工作

> PASS 是对 IR 进行优化的关键组件，而 DAG-to-DAG 的变换（将原图中的一个 DAG 子图替换成另一个 DAG 子图）是最常见的Pass类型。DAG-to-DAG 的变换可以划分为匹配和重写两个步骤：匹配是根据已知子图在 Program 中完全匹配到对应的目标子图，重写是将匹配到的图结构替换为新的子图。DRR ( Declarative Rewrite Rule ) 是来处理这种 DAG-to-DAG 类型的一套 PASS 组件。DRR 能降低 PASS 的开发成本，让开发者集中在对优化逻辑的处理上，而不需要关心底层 IR 的数据结构。开发者通过一套简洁易用的接口对目标子图和需要替换成的新子图进行模式声明后，DRR 就能自动的在 Program 中对原图进行匹配，并替换成新子图。

在hackathon第6期时我做过一些pass的开发工作，涉及了flash-attn等。其中用到了DRR开发flash-attn融合算子相关的工作。对于IR层进行算子融合来说，paddle使用一种三段式的方式进行开发：

- SourcePattern：用于描述在 Program 中待匹配的目标子图
- Constraints：用于指定SourcePattern匹配的限制条件（非必需）
- ResultPattern：用于描述需要替换为的模式子图 开发者只需要定义出SourcePattern, Constraints和ResultPattern即可实现一个完整的 PASS。

但在这之后并没有对DRR有一个深刻的认识，今天决定对DRR的源码进行阅读并加深理解。

### 目录结构
DRR下分别是include，src和README文件。

### include
#### drr_match_context.h:
```cpp
class MatchContext final {
 public:
  MatchContext(std::shared_ptr<const MatchContextImpl> impl);

  const pir::Value& Tensor(const std::string& tensor_name) const;

  template <typename T>
  TEST_API T Attr(const std::string& attr_name) const;

 private:
  std::shared_ptr<const MatchContextImpl> impl_;
};
```
在这个文件定义的类里完成了动态资源管理和上下文切换相关的工作：MatchContext 类负责在不同的编译阶段或执行阶段管理和提供张量、模型参数、配置等资源。在编译器或运行时系统中，MatchContext 提供了一个统一的接口来访问这些上下文中的资源。

#### drr_pattern_context.h
```cpp
class NormalAttribute {
 public:
  explicit NormalAttribute(const std::string& name) : attr_name_(name) {}

  const std::string& name() const { return attr_name_; }

 private:
  std::string attr_name_;
};

using AttrComputeFunc = std::function<std::any(const MatchContext&)>;

class ComputeAttribute {
 public:
  explicit ComputeAttribute(const AttrComputeFunc& attr_compute_func)
      : attr_compute_func_(attr_compute_func) {}

  const AttrComputeFunc& attr_compute_func() const {
    return attr_compute_func_;
  }

 private:
  AttrComputeFunc attr_compute_func_;
};
```
这里我们定义了两个类，分别是NormalAttribute和ComputeAttribute：NormalAttribute构建了普通属性，包含属性的名称，ComputeAttribute构建了存储一个函数对象，该函数用于计算属性值。计算属性可以根据上下文 (MatchContext) 动态生成值。

这里，attr_compute_func_的定义是：
```cpp
using AttrComputeFunc = std::function<std::any(const MatchContext&)>;
```
还记得MatchContext么，就是最初分析的class。它包含在std::function和std::any里。定义成了一个AttrComputeFunc。

- Constraint

这里的class，代表了DRR里的匹配逻辑。

- PostProcess
```cpp
class TEST_API DrrPatternContext {
 public:
  DrrPatternContext();
  ~DrrPatternContext() = default;

  drr::SourcePattern SourcePattern();

  std::shared_ptr<SourcePatternGraph> source_pattern_graph() const {
    return source_pattern_graph_;
  }

  std::vector<Constraint> constraints() const;

  std::vector<PostProcess> post_processes() const;

  std::shared_ptr<ResultPatternGraph> result_pattern_graph() const {
    return result_pattern_graph_;
  }
```
这里很明显，我们定义好source_pattern_graph，限制：constraints，后处理逻辑：post_processes。和转换好的图：result_pattern_graph。

- Op
这里定义了算子的逻辑，这个算子是每个图上算子的实际对应
```cpp
class Op {
 public:
  TEST_API const std::string& name() const { return op_type_name_; }

  TEST_API Tensor& operator()() const;
  TEST_API void operator()(const Tensor& arg, const Tensor* out) const;
  TEST_API Tensor& operator()(const Tensor& arg) const;
  TEST_API Tensor& operator()(const Tensor& arg0, const Tensor& arg1) const;
  TEST_API Tensor& operator()(const Tensor& arg0,
                              const Tensor& arg1,
                              const Tensor& arg2) const;
  TEST_API void operator()(const std::vector<const Tensor*>& args,
                           const std::vector<const Tensor*>& outputs) const;

  static const char* prefix;

 private:
  Op(const std::string& op_type_name,
     PatternGraph* pattern_graph,
     const std::unordered_map<std::string, Attribute>& attributes,
     const std::unordered_map<std::string, Attribute>& runtime_attributes = {})
      : op_type_name_(op_type_name),
        pattern_graph_(pattern_graph),
        attributes_(attributes),
        runtime_attributes_(runtime_attributes) {}

  std::string op_type_name_;
  PatternGraph* pattern_graph_{nullptr};
  std::unordered_map<std::string, Attribute> attributes_;
  std::unordered_map<std::string, Attribute> runtime_attributes_;

  thread_local static int64_t count;

  friend class DrrPatternContext;
  friend class OpCall;
};
```

Op的重载：
重载的 operator() 函数：这些函数允许以不同的方式调用操作符，处理不同数量的张量参数。

```cpp
TEST_API Tensor& operator()() const;
TEST_API void operator()(const Tensor& arg, const Tensor* out) const;
TEST_API Tensor& operator()(const Tensor& arg) const;
TEST_API Tensor& operator()(const Tensor& arg0, const Tensor& arg1) const;
TEST_API Tensor& operator()(const Tensor& arg0,
                            const Tensor& arg1,
                            const Tensor& arg2) const;
TEST_API void operator()(const std::vector<const Tensor*>& args,
                         const std::vector<const Tensor*>& outputs) const;
```

Op构造的定义
构造函数：
```cpp
Op(const std::string& op_type_name,
   PatternGraph* pattern_graph,
   const std::unordered_map<std::string, Attribute>& attributes,
   const std::unordered_map<std::string, Attribute>& runtime_attributes = {})
    : op_type_name_(op_type_name),
      pattern_graph_(pattern_graph),
      attributes_(attributes),
      runtime_attributes_(runtime_attributes) {}
```
私有构造函数，初始化操作符的名称、模式图、属性和运行时属性。

后续还定义了Tensor和OpCall

- ResultPattern
```cpp
class TEST_API ResultPattern {
 public:
  const drr::Op&
  Op(const std::string& op_type,
     const std::unordered_map<std::string, Attribute>& attributes = {},
     const std::unordered_map<std::string, Attribute>& runtime_attributes = {});

  drr::Tensor& Tensor(const std::string& name);

  // Represent the input tensor which is none.
  // Example:
  // instance_norm has follow input tensor : (x, scale, bias), scale and
  // bias are optional(means it may be none).
  // When scale is none, we can write a instance_norm op in drr as follow:
  // res.Op("instance_norm")(res.Tensor("x"), res.InputNoneTensor(),
  // res.Tensor("bias"));
  drr::Tensor& InputNoneTensor();

  // Represent the output tensor which is none.
  // Example:
  // reshape has follow output tensor : (out, xshape), xshape is optional(means
  // it may be none). We can write a reshape op in drr as follow:
  // res.Op("reshape")({res.Tensor("x")}, {res.Tensor("out"),
  // res.OutputNoneTensor()});
  drr::Tensor& OutputNoneTensor();

  Attribute StrAttr(const std::string& value) const;

  Attribute BoolAttr(bool value) const;

  Attribute Int32Attr(int32_t value) const;

  Attribute Int64Attr(int64_t value) const;

  Attribute Float32Attr(float value) const;

  Attribute VectorInt64Attr(const std::vector<int64_t>& value) const;

  Attribute VectorInt32Attr(const std::vector<int32_t>& value) const;

  Attribute VectorFloatAttr(const std::vector<float>& value) const;

  // {"bool", phi::DataType::BOOL},
  // {"uint8", phi::DataType::UINT8},
  // {"int8", phi::DataType::INT8},
  // {"uint16", phi::DataType::UINT16},
  // {"int16", phi::DataType::INT16},
  // {"uint32", phi::DataType::UINT32},
  // {"int32", phi::DataType::INT32},
  // {"uint64", phi::DataType::UINT64},
  // {"int64", phi::DataType::INT64},
  // {"float32", phi::DataType::FLOAT32},
  // {"complex64", phi::DataType::COMPLEX64},
  // {"complex128", phi::DataType::COMPLEX128},
  // {"Undefined", phi::DataType::UNDEFINED},
  // {"psting", phi::DataType::PSTRING},
  // {"float16", phi::DataType::FLOAT16},
  // {"bfloat16", phi::DataType::BFLOAT16},
  // {"float64", phi::DataType::FLOAT64}};
  Attribute DataTypeAttr(const std::string& value) const;

  // {"cpu", phi::CPUPlace{}},
  // {"gpu", phi::GPUPlace{}},
  // {"gpu_pinned", phi::GPUPinnedPlace{}},
  // {"xpu", phi::XPUPlace{}},
  // {"ipu", phi::IPUPlace{}},
  // {":", phi::CustomPlace{}},
  // {"undefined", phi::Place{}}};
  Attribute PlaceAttr(const std::string& value) const;

  // {"NHWC", phi::DataLayout::kNHWC},
  // {"NCHW", phi::DataLayout::kNCHW},
  // {"Undefined", phi::DataLayout::kAnyLayout},
  // {"ONEDNN", phi::DataLayout::ONEDNN},
  // {"SPARSE_COO", phi::DataLayout::SPARSE_COO},
  // {"SPARSE_CSR", phi::DataLayout::SPARSE_CSR},
  // {"NDHWC", phi::DataLayout::kNDHWC},
  // {"NCDHW", phi::DataLayout::kNCDHW},
  // {"PSTRING_UNION", phi::DataLayout::PSTRING_UNION},
  // {"STRIDED", phi::DataLayout::STRIDED}};
  Attribute DataLayoutAttr(const std::string& value) const;

  Attribute ComputeAttr(const AttrComputeFunc& attr_compute_func) const;

 private:
  friend class SourcePattern;

  explicit ResultPattern(DrrPatternContext* ctx) : ctx_(ctx) {}

  DrrPatternContext* ctx_{nullptr};
};
```
定义了Tensor，Op 各种 Attr。

- SourcePattern
定义了源pattern

#### drr_rewrite_pattern.h

定义了一些类似的重写逻辑

#### drr_pattern_base.h

最后三个文件总和成了pattern base这个文件

