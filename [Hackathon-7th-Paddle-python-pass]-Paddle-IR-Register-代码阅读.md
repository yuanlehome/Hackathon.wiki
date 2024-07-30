```cpp
core.register_pass(pass_type, helper.SerializeMultiPassDesc)
```
在注册时，我们把信息缓存在这里：
```python
message MultiPassDesc {
  optional string pass_type = 1;
  repeated PassDesc pass_descs = 2;
}
```
```python
message PassDesc {
  enum RoleType {
    kVariable = 0;
    kOperator = 1;
  }
  enum OperationType {
    kAdd = 0;
    kSub = 1;
    kMul = 2;
    kDiv = 3;
    kSize = 4;
    kMod = 5;
  }
  enum ConditionType {
    kEQ = 0;
    kNE = 1;
    kGT = 2;
    kGE = 3;
    kLT = 4;
    kLE = 5;
  }
  // Representation of attr in var or operator.
  message Attr {
    required RoleType role = 1;
    optional string var_name = 2;
    optional int32 op_index = 3;
    required string name = 4;
    optional string element_name = 5;
    optional int32 element_index = 6;
    optional OperationType operation = 7;
  }
  // The operation to be performed.
  message Operation {
    required OperationType type = 1;
    optional Attr attr = 2;
    optional OpDesc.Attr value = 3;
  }
  message VarMap {
    required string pattern_var = 1;
    required string replace_var = 2;
  }
  message AttrMap {
    required Attr pattern_attr = 1;
    required Attr replace_attr = 2;
    optional Operation operation = 3;
  }
  message AttrCondition {
    required Attr attr = 1;
    required ConditionType type = 2;
    optional Attr condition_attr = 3;
    optional OpDesc.Attr condition_value = 4;
    optional Operation operation = 5;
  }
  // A pair of subgraphs for matching and rewriting.
  repeated OpDesc pattern = 1;
  repeated OpDesc replace = 2;
  // Mapping vars between pattern and replace subgraphs.
  repeated VarMap var_maps = 3;
  // Mapping attrs of vars and ops between pattern and replace subgraphs.
  repeated AttrMap var_attr_maps = 4;
  repeated AttrMap op_attr_maps = 5;
  // Limit the attrs of vars and ops in pattern subgraph.
  repeated AttrCondition var_attr_conditions = 6;
  repeated AttrCondition op_attr_conditions = 7;
}
```
pass_type就是函数名字。
```cpp
m.def("register_pass", [](const std::string &pass_type, py::object callable) {
    PADDLE_ENFORCE_EQ(
        framework::ir::PassRegistry::Instance().Has(pass_type),
        false,
        platform::errors::AlreadyExists("Pass '%s' is registered more than "
                                        "once. Please use another name.",
                                        pass_type));
    callable.inc_ref();
    framework::ir::PassRegistry::Instance().Insert(
        pass_type, [pass_type, callable]() {
          py::gil_scoped_acquire guard;
          std::unique_ptr<framework::ir::Pass> pass(
              new framework::ir::GeneratePass(py::cast<std::string>(callable()),
                                              pass_type));
          return pass;
        });
  });
```
### 注册入口：
这段代码是旧IR注册pass的代码，它的传入是一个string表示的pass名称。和一个py::object代表的要注册的函数。
```python
m.def("register_pass", [](const std::string &pass_type, py::object callable)
```
回忆下之前写的ir.py代码阅读，这里注册的是helper.SerializeMultiPassDesc。在这里，这个函数的逻辑是：

- for pattern, replace in self._pass_pairs：遍历所有的转换规则对（pattern 和 replace）。
- pass_desc = multi_pass_desc.pass_descs.add()：在 multi_pass_desc 中添加一个新的 PassDesc 对象。
- self._func_to_program_desc(pattern, pass_desc.pattern)：将 pattern 转换为 ProgramDesc，并保存到 pass_desc.pattern 中。
- self._func_to_program_desc(replace, pass_desc.replace)：将 replace 转换为 ProgramDesc，并保存到 pass_desc.replace 中。
- self._convert_vars_to_pass_desc(pattern_vars, replace_vars, pass_desc)：将变量转换为 PassDesc。
- self._convert_ops_to_pass_desc(pattern_ops, replace_ops, pass_desc)：将操作（ops）转换为 PassDesc。

这个方法是为python方法增添一个引用计数。
```python
callable.inc_ref();
```
在这段代码里，我们使用Insert方法把定义好的IR插入到注册表里，并new framework::ir::GeneratePass(...) 创建一个新的 pass 对象，并使用 unique_ptr 来管理其生命周期。之后使用一个unique_ptr新建的framework::ir::Pass来对其进行管理。
```cpp
framework::ir::PassRegistry::Instance().Insert(
    pass_type, [pass_type, callable]() {
      py::gil_scoped_acquire guard;
      std::unique_ptr<framework::ir::Pass> pass(
          new framework::ir::GeneratePass(py::cast<std::string>(callable()),
                                          pass_type));
      return pass;
    });
```
### 需要关注的1. PassRegistry (fluid/framework/ir/pass.h)
让我们直接来分析下PassRegistry这个类。
```cpp
class PassRegistry {
 public:
  // 这里包含一个PassRegistry的单例模式。确保PassRegistry只有一个实例，pass都保存在唯一的全局哈希表里
  TEST_API static PassRegistry &Instance();

  // pass 用哈希表来保存，是否存在在map里用find来体现。
  bool Has(const std::string &pass_type) const {
    return map_.find(pass_type) != map_.end();
  }

  // 插入时也是给哈希表插入一个string 和 PassCreator
  void Insert(const std::string &pass_type, const PassCreator &pass_creator) {
    PADDLE_ENFORCE_NE(Has(pass_type),
                      true,
                      common::errors::AlreadyExists(
                          "Pass %s has been registered.", pass_type));
    map_.insert({pass_type, pass_creator});
  }

  std::unique_ptr<Pass> Get(const std::string &pass_type) const {
    if (pass_type == "tensorrt_subgraph_pass") {
      PADDLE_ENFORCE_EQ(Has(pass_type),
                        true,
                        common::errors::InvalidArgument(
                            "Pass %s has not been registered. Please "
                            "use the paddle inference library "
                            "compiled with tensorrt or disable "
                            "the tensorrt engine in inference configuration! ",
                            pass_type));
    } else {
      PADDLE_ENFORCE_EQ(Has(pass_type),
                        true,
                        common::errors::InvalidArgument(
                            "Pass %s has not been registered.", pass_type));
    }
    return map_.at(pass_type)();
  }

 private:
  PassRegistry() = default;
  std::unordered_map<std::string, PassCreator> map_;

  DISABLE_COPY_AND_ASSIGN(PassRegistry);
};
```
#### 之后分析下PassCreator是什么：
```cpp
using PassCreator = std::function<std::unique_ptr<Pass>()>;
```
这个using表示一个函数对象，能够创建并返回一个 std::unique_ptr<Pass>。在这里有个pass变量
#### Pass是什么：
```cpp
class Pass {
 public:
  Pass() = default;
  //析构流程
  virtual ~Pass() {
    for (auto &attr : attrs_) {
      if (attr_dels_.find(attr.first) != attr_dels_.end()) {
        attr_dels_[attr.first]();
      }
    }
    attrs_.clear();
    attr_dels_.clear();
  }

  std::string Type() const { return type_; }

  TEST_API Graph *Apply(Graph *graph) const;

  // Get a reference to the attributed previously set.
  template <typename AttrType>
  AttrType &Get(const std::string &attr_name) const {
    PADDLE_ENFORCE_NE(attrs_.find(attr_name),
                      attrs_.end(),
                      common::errors::InvalidArgument(
                          "Attribute %s not registered for pass.", attr_name));
    try {
      return *paddle::any_cast<AttrType *>(attrs_.at(attr_name));
    } catch (paddle::bad_any_cast &) {
      auto TypeToString = [](const std::type_info &info) -> std::string {
        if (std::type_index(info) == std::type_index(typeid(bool *))) {
          return "bool";
        } else if (std::type_index(info) == std::type_index(typeid(int *))) {
          return "int";
        } else if (std::type_index(info) ==
                   std::type_index(typeid(const int *))) {
          return "const int";
        } else if (std::type_index(info) ==
                   std::type_index(typeid(std::string *))) {
          return "std::string";
        }
        return info.name();
      };

      PADDLE_THROW(common::errors::InvalidArgument(
          "Invalid type for attritube %s, expected: %s, actual: %s.",
          attr_name,
          TypeToString(typeid(AttrType *)),
          TypeToString(attrs_.at(attr_name).type())));
    }
  }

  // 看看pass里是否有某个对象
  bool Has(const std::string &attr_name) const {
    return attrs_.count(attr_name) > 0;
  }

  //清除某个对象
  void Erase(const std::string &attr_name) {
    if (!Has(attr_name)) {
      return;
    }
    if (attr_dels_.find(attr_name) != attr_dels_.end()) {
      attr_dels_[attr_name]();
      attr_dels_.erase(attr_name);
    }
    attrs_.erase(attr_name);
  }

  // Set a pointer to the attribute. Pass takes ownership of the attribute.
  template <typename AttrType>
  void Set(const std::string &attr_name, AttrType *attr) {
    if (default_pass_attrs_.count(attr_name) == 0) {
      PADDLE_ENFORCE_EQ(
          attrs_.count(attr_name),
          0,
          common::errors::AlreadyExists("Attribute %s already set in the pass.",
                                        attr_name));
    } else {
      VLOG(3) << "Setting the attribute " << attr_name << " for the pass "
              << type_;
    }
    attrs_[attr_name] = attr;
    attr_dels_[attr_name] = [attr, attr_name]() {
      VLOG(8) << "deleting " << attr_name;
      delete attr;
    };
  }

  // Set a pointer to the attribute. Pass doesn't take ownership. Caller
  // should delete the attribute.
  template <typename AttrType>
  void SetNotOwned(const std::string &attr_name, AttrType *attr) {
    PADDLE_ENFORCE_EQ(attrs_.count(attr_name),
                      0,
                      common::errors::AlreadyExists(
                          "Attribute %s already set in the pass.", attr_name));
    attrs_[attr_name] = attr;
  }

  static void ApplyPassesToProgram(const std::vector<const Pass *> &passes,
                                   ProgramDesc *main_program,
                                   ProgramDesc *startup_program);

  virtual bool SupportApplyProgramViaGraph() const { return true; }

  static void AddSupportSubgraphPass(const std::string &pass_type);

 protected:
  virtual void ApplyImpl(Graph *graph UNUSED) const {
    PADDLE_THROW(common::errors::Unimplemented(
        "The virtual pass called is not implemented."));
  }

  virtual void ApplyImpl(ProgramDesc *main_program,
                         ProgramDesc *startup_program) const;

  static void ConvertToPrograms(ir::Graph *graph,
                                ProgramDesc *main_program,
                                ProgramDesc *startup_program);

  // Some Pass must be placed before this Pass, and some
  // Pass must be placed after this Pass.
  virtual void CheckPrevPass() const {}

 protected:
  void RegisterType(const std::string &type) { type_ = type; }

 private:
  template <typename PassType>
  friend struct PassRegistrar;

  void RegisterRequiredPassAttrs(const std::unordered_set<std::string> &attrs) {
    required_pass_attrs_.insert(attrs.begin(), attrs.end());
  }

  void RegisterRequiredGraphAttrs(
      const std::unordered_set<std::string> &attrs) {
    required_graph_attrs_.insert(attrs.begin(), attrs.end());
  }

  // Pass doesn't take ownership. PassRegistrar should delete default_attrs
  void RegisterDefaultPassAttrs(
      std::map<std::string, paddle::any> default_attr_values) {
    for (auto const &attr_name : default_attr_values) {
      default_pass_attrs_.insert(attr_name.first);
    }
    attrs_.insert(default_attr_values.begin(), default_attr_values.end());
  }

  mutable bool applied_{false};
  std::string type_;
  std::unordered_set<std::string> required_pass_attrs_;
  std::unordered_set<std::string> default_pass_attrs_;
  std::unordered_set<std::string> required_graph_attrs_;
  std::map<std::string, paddle::any> attrs_;
  std::map<std::string, std::function<void(void)>> attr_dels_;
};
```
#### 回到最开始的调用：
```cpp
//from
using PassCreator = std::function<std::unique_ptr<Pass>()>;
//know
[pass_type, callable]() {
      py::gil_scoped_acquire guard;
      std::unique_ptr<framework::ir::Pass> pass(
          new framework::ir::GeneratePass(py::cast<std::string>(callable()),
                                          pass_type));
      return pass;
```
我们现在可以知道，IR强制要求第二个位置返回的是一个可调用的unique_ptr。在这个调用里，我们通过Pass的构造函数构造了一个新的pass。
#### pass的构造函数
pass在这里其实是一个智能指针，我们调用了
```cpp
std::make_unique
```
继续关注GeneratePass
#### GeneratePass
```cpp
class GeneratePass : public Pass {
 public:
  // from binary_str
  explicit GeneratePass(const std::string& binary_str,
                        const std::string& pass_type = "");
  // from PassDesc/MultiPassDesc
  explicit GeneratePass(const proto::MultiPassDesc& multi_pass_desc,
                        const std::string& pass_type = "");

 protected:
  void ApplyImpl(Graph* graph) const override;

 private:
  GeneratePass() = delete;
  DISABLE_COPY_AND_ASSIGN(GeneratePass);
  // Verify desc
  void VerifyDesc() const;
  // Verify graph
  static bool VerifyGraph(const Graph& graph);

  proto::MultiPassDesc multi_pass_desc_;
};
```
在这里，很明显我们调用了这个构造函数：
```cpp
explicit GeneratePass(const std::string& binary_str,
                        const std::string& pass_type = "");
```
它的实现是：
```cpp
GeneratePass::GeneratePass(const std::string& binary_str,
                           const std::string& pass_type) {
  RegisterType(pass_type);
  multi_pass_desc_.ParseFromString(binary_str);
  VerifyDesc();
}
```
GeneratePass 继承了 Pass，首先我们把pass_type赋值给 Pass

### PIR可能相关的：
```cpp
void BindPassManager(pybind11::module *m) {
  py::class_<PassManager, std::shared_ptr<PassManager>> pass_manager(
      *m,
      "PassManager",
      R"DOC(
    A class that manages all passes.

  )DOC");
  pass_manager
      .def(py::init([](uint8_t opt_level) {
             return std::make_unique<PassManager>(pir::IrContext::Instance(),
                                                  opt_level);
           }),
           py::arg("opt_level") = 2)
      .def("add_pass",
           [](PassManager &self,
              const std::string &pass_name,
              const std::unordered_map<std::string, py::object> attrs = {}) {
             auto pass = pir::PassRegistry::Instance().Get(pass_name);
             for (const auto &attr : attrs) {
               if (py::isinstance<py::str>(attr.second)) {
                 pass->Set(attr.first,
                           new std::string(attr.second.cast<std::string>()));
               } else if (py::isinstance<py::bool_>(attr.second)) {
                 pass->Set(attr.first, new bool(attr.second.cast<bool>()));
               } else if (py::isinstance<py::int_>(attr.second)) {
                 pass->Set(attr.first, new int(attr.second.cast<int>()));
               } else if (py::isinstance<py::float_>(attr.second)) {
                 pass->Set(attr.first, new float(attr.second.cast<float>()));
               } else {
                 PADDLE_THROW(phi::errors::InvalidArgument(
                     "The pass attr is not supported this type."));
               }
             }
             self.AddPass(std::move(pass));
           })
      .def("passes",
           [](PassManager &self) {
             std::vector<std::string> pass_names;
             for (const auto &pass : self.passes()) {
               pass_names.emplace_back(pass->name());
             }
             return pass_names;
           })
      .def("run", [](PassManager &self, Program *p) { self.Run(p); })
      .def("empty", &PassManager::empty)
      .def("clear", &PassManager::clear)
      .def("enable_ir_printing",
           [](PassManager &self) { self.EnableIRPrinting(); })
      .def("enable_print_statistics",
           [](PassManager &self) { self.EnablePrintStatistics(); });
}
```
先试试这个注册类。