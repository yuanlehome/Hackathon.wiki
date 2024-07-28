### 文档学习流程
老IR文档 -> torch.fx文档
### why torch.fx
torch.fx是一个能在python端写pass的torch方法，一般流程是torch.fx先通过symbolic-符号推导的手段，把原先纯python的实现转换成torch.fx上的IR实现。并且torch.fx提供了有效的transforms改图工具，(很像DRR)能很高效的对IR进行修改。如果借鉴到新PIR的实现上，更多的可以借鉴python端的pass组织逻辑。

### torch文档精读
#### Overview
```python
import torch
# Simple module for demonstration
class MyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.rand(3, 4))
        self.linear = torch.nn.Linear(4, 5)

    def forward(self, x):
        return self.linear(x + self.param).clamp(min=0.0, max=1.0)

module = MyModule()

from torch.fx import symbolic_trace
# Symbolic tracing frontend - captures the semantics of the module
symbolic_traced : torch.fx.GraphModule = symbolic_trace(module)

# High-level intermediate representation (IR) - Graph representation
print(symbolic_traced.graph)
"""
graph():
    %x : [num_users=1] = placeholder[target=x]
    %param : [num_users=1] = get_attr[target=param]
    %add : [num_users=1] = call_function[target=operator.add](args = (%x, %param), kwargs = {})
    %linear : [num_users=1] = call_module[target=linear](args = (%add,), kwargs = {})
    %clamp : [num_users=1] = call_method[target=clamp](args = (%linear,), kwargs = {min: 0.0, max: 1.0})
    return clamp
"""
```
torch.fx生IR的流程，但是torch.fx其实是一个python->python的流程。改变python层的一些pass结构，方便做图之间的转换。torch.fx的整体流程是：
**symbolic tracing -> IR -> transforms -> Python code generation**
#### transforms
```python
import torch
import torch.fx

def transform(m: nn.Module,
              tracer_class : type = torch.fx.Tracer) -> torch.nn.Module:
    # Step 1: Acquire a Graph representing the code in `m`

    # NOTE: torch.fx.symbolic_trace is a wrapper around a call to
    # fx.Tracer.trace and constructing a GraphModule. We'll
    # split that out in our transform to allow the caller to
    # customize tracing behavior.
    graph : torch.fx.Graph = tracer_class().trace(m)

    # Step 2: Modify this Graph or create a new one
    graph = ...

    # Step 3: Construct a Module to return
    return torch.fx.GraphModule(m, graph)
```
transforms将接收一个 torch.nn.Module，从中获取一个图（Graph），进行一些修改，并返回一个新的 torch.nn.Module。

- 在torch.fx组成的图里，往往会有以下几种属性：

| opcode | name | target | args | kwargs |
| --- | --- | --- | --- | --- |
| placeholder | x | x | () | {} |
| get_attr | linear_weight | linear.weight | () | {} |
| call_function | add_1 | <built-in function add> | (x, linear_weight) | {} |
| call_module | linear_1 | linear | (add_1, ) | {} |
| call_method | relu_1 | relu | (linear_1,) | {} |

- placeholder和get_attr的区别：

placeholder一般是函数或者模块的输入，而get_attr一般是模块的属性or缓冲区等。

- call_function, call_module, call_method的区别：

call_function是对torch.xx之类的函数的使用，call_module是对torch.nn.Module之类的调用，而call_method是对对象方法的调用，类似.relu。.xx()的方法的调用。
#### 一个最简单的transforms
```python
import torch
import torch.fx

# Sample module
class M(torch.nn.Module):
    def forward(self, x, y):
        return torch.add(x, y)

def transform(m: torch.nn.Module,
              tracer_class : type = fx.Tracer) -> torch.nn.Module:
    graph : fx.Graph = tracer_class().trace(m)
    # FX represents its Graph as an ordered list of
    # nodes, so we can iterate through them.
    for node in graph.nodes:
        # Checks if we're calling a function (i.e:
        # torch.add)
        if node.op == 'call_function':
            # The target attribute is the function
            # that call_function calls.
            if node.target == torch.add:
                node.target = torch.mul

    graph.lint() # Does some checks to make sure the
                 # Graph is well-formed.

    return fx.GraphModule(m, graph)
```
这里我们把torch.add替换成了torch.mul。
#### Conv + Batch Norm融合example
```python
def fuse(model: torch.nn.Module, inplace=False) -> torch.nn.Module:
    """
    Fuses convolution/BN layers for inference purposes. Will deepcopy your
    model by default, but can modify the model inplace as well.
    """
    patterns = [(nn.Conv1d, nn.BatchNorm1d),
                (nn.Conv2d, nn.BatchNorm2d),
                (nn.Conv3d, nn.BatchNorm3d)]
    if not inplace:
        model = copy.deepcopy(model)
    fx_model = fx.symbolic_trace(model)
    modules = dict(fx_model.named_modules())
    new_graph = copy.deepcopy(fx_model.graph)

    for pattern in patterns:
        for node in new_graph.nodes:
            if matches_module_pattern(pattern, node, modules):
                if len(node.args[0].users) > 1:  # Output of conv is used by other nodes
                    continue
                conv = modules[node.args[0].target]
                bn = modules[node.target]
                fused_conv = fuse_conv_bn_eval(conv, bn)
                replace_node_module(node.args[0], modules, fused_conv)
                node.replace_all_uses_with(node.args[0])
                new_graph.erase_node(node)
    return fx.GraphModule(fx_model, new_graph)
```
#### torch.fx.replace_pattern(gm, pattern, replacement)
```python
import torch
from torch.fx import symbolic_trace, subgraph_rewriter

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, w1, w2):
        m1 = torch.cat([w1, w2]).sum()
        m2 = torch.cat([w1, w2]).sum()
        return x + torch.max(m1) + torch.max(m2)

def pattern(w1, w2):
    return torch.cat([w1, w2]).sum()

def replacement(w1, w2):
    return torch.stack([w1, w2])

traced_module = symbolic_trace(M())

subgraph_rewriter.replace_pattern(traced_module, pattern, replacement)
```
可以用定义pattern和replacement的方法进行图替换，分析下来，这种方法更靠近希望使用的PIR Python Pass的功能，深入分析下replace_pattern实现。
### torch.fx.replace_pattern源码实现
对于torch.fx.replace_pattern来说，如果在 pattern 中有 p = torch.cat([a, b])，你可以在原始 forward 函数中匹配 m = torch.cat([a, b])，尽管变量名称不同（p 和 m）。

当模式匹配成功时，它将从较大的函数中移除并由 replacement 替换。如果较大函数中有多个模式匹配，每个不重叠的匹配都会被替换。如果存在匹配重叠的情况，将替换在重叠匹配集中首先找到的匹配。

```python
def _replace_pattern(
    gm: GraphModule,
    pattern: Union[Callable, GraphModule],
    replacement: Union[Callable, GraphModule],
    match_filters: Optional[List[Callable[["InternalMatch", Graph, Graph], bool]]] = None,  # type: ignore[name-defined]
    ignore_literals: bool = False,
) -> List[ReplacedPatterns]:

    from torch.fx.passes.utils.matcher_utils import SubgraphMatcher, InternalMatch

    if match_filters is None:
        match_filters = []

    # Get the graphs for `gm`, `pattern`, `replacement`
    original_graph: Graph = gm.graph
    # 如果 pattern or replacement还不是GraphModule时，trace它们
    if isinstance(pattern, GraphModule):
        pattern_graph = pattern.graph
    else:
        pattern_graph = symbolic_trace(pattern).graph

    if isinstance(replacement, GraphModule):
        replacement_graph = replacement.graph
    else:
        replacement_graph = symbolic_trace(replacement).graph
```
#### 构建SubgraphMatcher
```python
if match_output:
    self.pattern_anchors = [output_node]
else:
# If a node has output_node as the ONLY user, then this node is a graph sink,
# and should be matched against as an anchor
    # 把pattern里相同的node，并且只有一个users的node加入pattern_anchors
    self.pattern_anchors = [n for n in output_node.all_input_nodes if len(n.users) == 1]
```
把pattern里相同的node，并且只有一个users的node加入pattern_anchors
#### Matcher 的 match流程：
子图模式匹配器以回溯风格实现，按照以下步骤进行：

1. 首先，我们确定模式图中的所有锚点节点。锚点节点是模式图的“终点”（除了输出节点之外没有其他用户的节点）。如果模式图有多个返回值，则一个模式图可能有多个锚点。这也是上面说的构建流程。
2. 在目标图中，我们确定可以与每个锚点匹配的潜在候选节点。这些锚点-候选对是节点之间逐对匹配的起点。
3. 对于每个锚点-候选对，我们同时在模式图和目标图中向后遍历（深度优先搜索，DFS）。对于遍历路径上的每个模式节点，我们将其与目标节点进行比较。如果任何比较失败，则此锚点-候选对的匹配失败。当DFS完成遍历图时，找到一个匹配。更多细节见 self._match_nodes。
4. 对于多个锚点的情况，每个锚点都需要使用步骤3找到匹配。此外，锚点之间找到的匹配需要有一个共同的交点节点，匹配才能有效。这是通过回溯实现的。详情见 backtracking。
#### 替换流程：

1. 初始化替换图的输入节点与原始图输入节点的连接：
- 构建一个映射 (val_map)，将替换图中的占位符节点与原始图中的相应节点对应起来。
2. 初始化 val_map：
- 确保匹配到的占位符节点和替换图中的占位符节点数量相等。
- 对于每一个占位符节点，将匹配到的原始图中的节点映射到替换图的节点。
- 如果原始图中的节点被替换过，更新匹配信息。
3. 复制替换图：
- 找到匹配子图的返回节点（returning_nodes）的所有用户节点。
- 确定原始图中第一个用户节点的位置（执行顺序的第一个用户节点）。
- 在原始图中插入替换图，同时更新 val_map。
4. 获取替换到图中的节点列表：
- 从 val_map 中获取所有不在占位符列表中的节点（即被替换到图中的节点）。
5. 将替换子图的输出节点挂接到原始图的正确位置：
- 确保匹配子图的返回节点数与复制的替换图返回节点数相同。
- 将原始图中的返回节点全部替换为新复制的替换图节点。
- 在原始图中删除已替换的节点。
6. 记录匹配和替换信息：
- 将匹配锚点、节点映射和替换的节点信息记录下来。
### torch.fx.Node 源码分析
我们需要关心一下torch.fx.Node, 看看对一个Node都需要哪些定义。
#### torch.fx.Node(graph, name, op, target, args, kwargs, return_type=None)

- placeholder 表示函数输入。name 属性指定该值将采用的名称。target 同样是参数的名称。args 可以是：1) 空，或 2) 表示函数输入默认参数的单个参数。kwargs 无关紧要。占位符对应于图打印输出中的函数参数（例如 x）。
- get_attr 从模块层次结构中检索参数。name 同样是分配给获取结果的名称。target 是参数在模块层次结构中的全限定名。args 和 kwargs 无关紧要。
- call_function 将一个自由函数应用于某些值。name 同样是分配给该值的名称。target 是要应用的函数。args 和 kwargs 表示函数的参数，遵循 Python 的调用约定。
- call_module 应用模块层次结构中的模块的 forward() 方法到给定参数。name 同前。target 是在模块层次结构中调用的模块的全限定名。args 和 kwargs 表示调用模块时的参数，除了 self 参数。
- call_method 调用某个值上的方法。name 同前。target 是要应用于 self 参数的方法的字符串名称。args 和 kwargs 表示调用模块时的参数，包括 self 参数。
- output 包含跟踪函数的输出，其在 args[0] 属性中。这对应于图打印输出中的“return”语句。
```python
self.graph = graph
self.name = name  # unique name of value being created
assert op in ['placeholder', 'call_method', 'call_module', 'call_function', 'get_attr', 'output', 'root']
self.op = op  # the kind of operation = placeholder|call_method|call_module|call_function|get_attr
if op == 'call_function':
    if not callable(target):
        raise ValueError(f'Node [graph = {graph}, name = \'{name}\'] target {target} has type {torch.typename(target)} '
                         'but a Callable is expected')
else:
    if not isinstance(target, str):
        raise ValueError(f'Node [graph = {graph}, name = \'{name}\'] target {target} has type {torch.typename(target)} '
                         'but a str is expected')
self.target = target  # for method/module/function, the name of the method/module/function/attr
# being invoked, e.g add, layer1, or torch.add

# All `Node`-valued inputs. Key is the Node, value is don't-care.
# The public API for this is `all_input_nodes`, this private attribute
# should not be accessed directly.
self._input_nodes : Dict[Node, None] = {}
self.__update_args_kwargs(map_arg(args, lambda x: x), map_arg(kwargs, lambda x: x))  # type: ignore[arg-type]

# All of the nodes that use the value produced by this Node
# Note one user may correspond to several uses, e.g. the node fo ``x + x``
# would appear once here, but represents two uses.
#
# Is a dict to act as an "ordered set". Keys are significant, value dont-care
self.users : Dict[Node, None] = {}
# Type expression representing the output value of this node.
# This should contain the same class of Type objects that would appear
# as type annotations for function inputs/outputs.
#
# For placeholder nodes, this value will be used to type-annotate the
# generated function parameters.
# For the return node, this value will be used to type-annotate the
# generated function return type. (Note this is a special case. ``return``
# does not produce a value, it's more of a notation. Thus, this value
# describes the type of args[0] in the ``return`` node.
self.type : Optional[Any] = return_type
self._prev = self
self._next = self
self._erased = False

# If set, use this fn to print this node
self._repr_fn : Optional[Callable[[Node], str]] = None

# Dictionary to store metadata passes need to do their
# transformations. This metadata is preserved across node copies
self.meta : Dict[str, Any] = {}
```

- self.name = name node的名字
- self.op = op 定义这个Node属于哪种方法
- self.target = target target一般是要应用的函数
- self._input_nodes : Dict[Node, None] = {} 这个节点对应的输入Node
- self.users : Dict[Node, None] = {} 这个节点的用户，或者说这个节点被谁调用了
- self.meta : Dict[str, Any] = {} 存储 做transforms的pass
