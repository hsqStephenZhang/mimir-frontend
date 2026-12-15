# Mimir Frontend 模块化重构与 `mimir` Org 迁移方案

本文档定义了 `mimir-frontend` 迁入 `mimir` GitHub 组织前的代码清理、模块化重构与工程规范化执行计划。

## 1. 目标与执行原则

1. **清理 AI Slop 与历史冗余**：清除误提交的构建产物、AI 调试草稿脚本、内部论文审稿（rebuttal）文档、过时过程记录、死代码与跨模块拷贝粘贴逻辑。
2. **模块化重构与可读性提升**：拆解 `operators.py`（4,685 行）、`translator.py`（2,176 行）、`backend.py`（715 行）与大杂烩 `utils.py`（396 行），建立职责单一、边界清晰的子包分层。
3. **对齐 `mimir` 组织开源标准**：收敛子模块与插件仓库地址至 `mimir` org，补齐 `LICENSE`、包元数据、代码静态检查与快速 PR CI 门禁。
4. **阶段门禁（Phase Gate）原则**：
   - **不要求每个中间 commit 独立绿灯**。在同一 Phase 内可直接迁移模块路径并批量更新仓内 `src/`、`tests/`、`scripts/`、`models/` 的导入语句，无需为逐 commit 过渡保留冗余的临时兼容垫片（shim）。
   - **每个 Phase 结束时必须通过对应的 Phase Gate 验收**，确认测试套件、模型导出与运行行为**零倒退**后，再进入下一阶段。

---

## 2. 现状问题盘点

### 2.1 仓库卫生与冗余文件
| 类别 | 具体路径 | 问题描述 |
| --- | --- | --- |
| Git 追踪污染 | `.gitignore` | 仅包含 `**/__pycache__/` 与 `mim_debug` 两行，缺少 Python/CMake/JIT 编译产物忽略规则。 |
| 误提交构建/IDE 产物 | `src/mimir_frontend.egg-info/*`、`.vscode/settings.json` | 打包元数据与个人编辑器配置被追踪入库。 |
| 根目录残留物 | `mimir_graph_*_pre.ll`、`noemit.ll`、`patches/mimir/` | 调试遗留的 LLVM IR 转储与空补丁目录。 |
| 重复示例目录 | `examples/{py,mim}/*` vs `models/{py,mim}/*` | `examples/mim/*` 与 `models/mim/*` 完全一致；`examples/py/*` 是 `model_export` 机制引入前硬编码 `../mim_debug` 的旧副本。 |
| 测试目录草稿 | `tests/draft_*.py`、`tests/draft_cps.mim`、`tests/check_fx.py`、`tests/explore.py` | 共 9 个 AI 交互过程中的一次性探索脚本混在正式 `tests/` 目录中。 |
| 内部/过时文档 | `docs/rebuttal_coverage_and_scope.md` | 含论文 rebuttal 草稿与 `[[VERIFY]]` / `[[CZ]]` 内部待办标记，严禁随公开库发布。 |
| 散落过程文档 | `AGENTS.md`、`CLAUDE.md`、`operator_gemini_impl_summary.md`、`operators_summary.md`、`dynamic_shape.md`、`shape_invariants.md` | 根目录堆放 AI 提示词、已过时的阶段性表格（部分描述与当前代码矛盾）及未归档的设计笔记；`README.md` 第 155–177 行仍残留首日“仅支持 add/mul/relu”的过期说明。 |

### 2.2 代码架构与可读性痛点
- **包结构残缺**：`src/mimir_frontend/` 缺少 `__init__.py`（当前退化为隐式 namespace package）与 `py.typed`（尽管 `pyproject.toml` 声明了打包 `py.typed`）。
- **巨型单文件（God-Files）**：
  - `src/mimir_frontend/operators.py`（**4,685 行**，单类 `OperatorLibrary` 含 196 个方法）：混杂底层 World/Annex 绑定、类型解构、点态算子、归约、线性代数、卷积池化、循环神经网络、损失函数与视图索引；存在未使用的死导入（`from . import expr`）、无意义透传包装（`_physical_dims`、`_rank_and_type_shape`）以及外部动态注入属性（`hasattr(self, "input_to_syms")`）。
  - `src/mimir_frontend/translator.py`（**2,176 行**，123 个方法）：约 500 行手写字典赋值注册表 + 100 余个 `_wrap_*` 参数归一化闭包 + 图遍历 + dependent-type 函数构造 + IR 编译管线定义（`get_high_level_phase`），尾部还留有大段注释死代码 `_convert_tensor_constant`。
  - `src/mimir_frontend/backend.py`（**715 行**）：单文件耦合了跨平台动态库扫描、源码/插件指纹计算、原子缓存管理、ctypes CRT 内存释放与 ABI 封送、输出扁平化打包、调试 manifest 与性能剖析。
  - `src/mimir_frontend/utils.py`（**396 行**）：无明确主题的大杂烩，同时堆放 `ShapeEnv`、张量类型构造、执行期 `_compile` 管线组装、`build_model_function` 与 `.mim` 文本导出。
- **跨文件重复实现**：`Nat` 字面量构造、`torch.dtype <-> MimIR elem_type` 映射、`tensor.Tensor` 类型拆解（`tensor_type_parts` vs `_tensor_type_parts`）在 `utils.py`、`operators.py`、`translator.py`、`inductor_readable.py` 中重复出现且边界不一致。
- **测试单文件膨胀**：`tests/test_basic.py`（3,144 行）与 `tests/test_torch_compile_backend.py`（1,823 行）缺乏按算子领域的切分与共享 `conftest.py` 夹具。

### 2.3 组织迁移与工程化缺口
- **个人仓库硬编码**：`.gitmodules` 指向 `hsqStephenZhang/MimIR.git`，`scripts/bootstrap_mimir.sh` 指向 `hsqStephenZhang/mimir-torch-plugin.git` 与 `hsqStephenZhang/mimir-runtime-plugin.git`，文档与脚本中残留 `hsqStephenZhang` / `HarithF` 引用。
- **打包与许可证缺失**：仓库缺少顶层 `LICENSE`；`pyproject.toml` 将 `pytest`、`pyyaml`、`einops` 放入运行期核心 `dependencies`，缺少 `[project.urls]` 与 Linter（`ruff`）配置。
- **CI 反馈周期过长**：仅有耗时最高达 360 分钟的 `.github/workflows/kernelbench.yml`，缺少针对每次 PR 的分钟级单测与代码规范检查工作流。

---

## 3. 目标模块架构设计

重构后采用职责清晰的子包结构，单文件规模控制在 **150–650 行**：

```text
src/mimir_frontend/
├── __init__.py              # 对外公共 API：mimir_backend, FXGraphTranslator, model_to_mimir, ExportSpec, DecompositionPolicy
├── py.typed                 # PEP 561 类型标记
├── decomposition.py         # PyTorch -> MimIR 显式分解策略（保持独立小模块）
├── ir/                      # MimIR 类型、符号维度与编译管线基础设施
│   ├── __init__.py
│   ├── types.py             # F32/I64/Bool/Nat 字面量、dtype 映射、tensor_type 构造与解构
│   ├── shapes.py            # ShapeEnv、ShapeRules、ReduceShapeSpec、SymInt 解析（整合原 symbols.py + shape_rules.py）
│   ├── expr.py              # 符号/标量算术辅助表达式（清理死引用后收敛至此）
│   └── pipeline.py          # EXEC_PLUGINS、get_high_level_phase、install_execution_compile_phase
├── ops/                     # 算子库实现（拆解原 4,685 行的 operators.py）
│   ├── __init__.py          # 组合导出 OperatorLibrary
│   ├── base.py              # World/Annex 绑定、_torch_unary/binary/reduce 通用调用、显式 ProvenanceState
│   ├── pointwise.py         # 算术、激活、比较、位运算、clamp/where/masked_fill、类型转换
│   ├── reduction.py         # sum/mean/amax/var_mean/logsumexp/norm/normalize/softmax/极值与布尔归约
│   ├── linalg.py            # mm/bmm/matmul/addmm/linear
│   ├── nn.py                # conv/conv_transpose、pool/adaptive_pool、batch/layer/group_norm、loss、recurrent、embedding
│   └── view_index.py        # reshape/view/flatten/expand/repeat/pad/slice/select/narrow/split/cat/stack/transpose/flip/roll/unfold/gather/scatter/index/arange/full/cumsum/cumprod/diff
├── frontend/                # FX 图翻译层（拆解原 2,176 行的 translator.py）
│   ├── __init__.py          # 导出 FXGraphTranslator, build_model_function
│   ├── registry.py          # 声明式算子分派注册表（统一注册 torch.*, operator.*, aten.*, prims.*, method 名）
│   ├── translator.py        # FXGraphTranslator 主循环、环境绑定、dependent-type 签名抽象
│   └── converters/          # 按算子域拆分的 FX Node 参数归一化函数
│       ├── __init__.py
│       ├── pointwise.py
│       ├── reduction.py
│       ├── linalg_nn.py
│       ├── view_index.py
│       └── creation.py
├── backend/                 # torch.compile 后端与原生执行运行时（拆解原 715 行的 backend.py + audit.py）
│   ├── __init__.py          # 导出 mimir_backend, last_compile_timings, AuditedMimirBackend（import 即注册 "mimir" 后端）
│   ├── compiler.py          # mimir_backend 主编排、_pack_outputs、Dynamo 注册
│   ├── cache.py             # libmim 跨平台定位、包源码与插件递归指纹、JIT 产物原子缓存
│   ├── runtime.py           # CRT free 绑定、ctypes 参数封送、flat-buffer 视图恢复与借用指针判别
│   └── diagnostics.py       # 阶段计时、_manifest.json 原子写入、MimIR phase profile、AuditedMimirBackend
└── io/                      # 外部模型导出与 Inductor 图导入工具
    ├── __init__.py
    ├── export.py            # model_to_mimir, ExportSpec, export, run_spec_with_mimir（整合原 model_export.py）
    └── inductor.py          # fx_graph_readable.py 加载与增量前沿翻译（原 inductor_readable.py）
```

> **公开入口约定**：外部用户常用的 `import mimir_frontend.backend`（触发 `"mimir"` 后端注册）与 `from mimir_frontend import ...` 保持简洁稳定；原仓内扁平模块（如 `utils.py`、`symbols.py`、`shape_rules.py`、`model_export.py`、`inductor_readable.py`、`audit.py`）在仓内引用全部更新完毕后直接移除，不留冗余壳文件。

---

## 4. 分阶段实施步骤（Step-by-Step Plan）

### Phase 0：固化测试与产物基线（零代码修改）

**执行内容**：
1. 运行 pytest 收集器，记录正式测试用例基线总数 $N$（排除即将清理的 `draft_*` 空脚本影响）。
2. 运行完整单元测试、集成测试与模型 `.mim` 导出脚本，记录当前通过/跳过计数作为后续各阶段比对基准。

**Phase 0 Gate（验收标准）**：
```bash
uv run --no-sync pytest --collect-only -q
uv run --no-sync pytest -q
uv run --no-sync python scripts/export_models_to_mimir.py
git diff --exit-code models/mim/
```

---

### Phase 1：清理 AI Slop、死文件与文档收拢

**执行内容**：
1. **完善 `.gitignore` 并清理索引污染**：
   - 更新 `.gitignore` 覆盖 `.venv/`、`build/`、`dist/`、`*.egg-info/`、`.pytest_cache/`、`.ruff_cache/`、`*.so`、`*.dylib`、`*.dll`、`*.ll`、`.vscode/`、`MimIR/build*/`。
   - 执行 `git rm -r --cached src/mimir_frontend.egg-info .vscode/settings.json`。
   - 删除根目录未追踪的 `mimir_graph_*_pre.ll`、`noemit.ll` 及空目录 `patches/`。
2. **清理重复示例与测试草稿**：
   - 删除 `examples/` 整个目录（保留 `models/py/` 与 `models/mim/` 作为唯一示例与导出源）。
   - 核查并删除 `tests/` 下的 9 个草稿文件：`check_fx.py`、`explore.py`、`draft_compile.py`、`draft_cps.py`、`draft_cps.mim`、`draft_expand.py`、`draft_full.py`、`draft_monkey.py`、`draft_ops_end.py`（若其中存在正式测试未覆盖的边界算子用例，先迁入正式测试文件再删除）。
3. **清理内部敏感文稿与整合架构文档**：
   - 删除 `docs/rebuttal_coverage_and_scope.md`、`AGENTS.md`、`CLAUDE.md`、`operator_gemini_impl_summary.md`。
   - 将根目录 `shape_invariants.md`、`dynamic_shape.md`、`operators_summary.md` 中的有效设计约束整合为 `docs/architecture.md`，删除根目录零散 `.md`；合并重复的 `docs/kernelbench_level3_report.md` 与 `docs/kernelbench_level3_level4_report.md`。
   - 重写 `README.md`：移除第 155–177 行首日遗留的过期算子列表/TODO 与重复的 clone 段落，补充真实模块架构概览。

**Phase 1 Gate（验收标准）**：
- `git status` 无未忽略构建垃圾，根目录清爽。
- `uv run --no-sync pytest -q` 通过数与 Phase 0 完全一致，零失败。

---

### Phase 2：构建 `ir/` 基础设施层并消除跨模块重复

**执行内容**：
1. 创建 `src/mimir_frontend/__init__.py` 与 `src/mimir_frontend/py.typed`。
2. 新建 `src/mimir_frontend/ir/{types,shapes,expr,pipeline}.py`：
   - 统一 `F32`/`I64`/`Bool`/`Nat` 字面量构造、`dtype <-> MimIR elem_type` 转换与 `tensor_type` / `tensor_type_parts`。
   - 合并 `symbols.py`、`shape_rules.py` 与 `utils.py` 中的 `ShapeEnv`，使用显式结构化参数传递输入符号映射，废除对 `translator` / `ops` 实例的动态属性猴子补丁（如 `input_to_syms`）。
   - 收敛 `EXEC_PLUGINS`、`get_high_level_phase`、`install_execution_compile_phase` 至 `ir/pipeline.py`。
3. 抽离 `utils.py` 中的模型导出与 Inductor 导入逻辑至 `src/mimir_frontend/io/{export,inductor}.py`，删除原 `utils.py`、`symbols.py`、`shape_rules.py`、`model_export.py`、`inductor_readable.py`，并一次性更新仓内所有调用方导入路径。

**Phase 2 Gate（验收标准）**：
- `uv run --no-sync pytest -q` 全绿，收集用例数不低于 Phase 0 基线 $N$。
- `uv run --no-sync python scripts/export_models_to_mimir.py` 生成结果与 `models/mim/*.mim` 一致。

---

### Phase 3：拆解 `operators`、`translator` 与 `backend` 三大核心模块

**执行内容**：
1. **拆解 `operators.py` → `src/mimir_frontend/ops/`**：
   - 将单类按职责拆入 `base.py`、`pointwise.py`、`reduction.py`、`linalg.py`、`creation.py`、`nn_conv_pool.py`、`nn_norm_loss.py`、`view_index.py`，在 `ops/__init__.py` 组合为 `OperatorLibrary`。
   - 将 `_flip_provenance`、`_cumsum_provenance`、`_narrow_provenance`、`_known_zero_tensors` 封装为显式的 `ProvenanceTracker` 数据结构，提升可读性。
   - 删除死导入（`expr`）、未使用方法及 `return` 后的不可达死代码。
2. **拆解 `translator.py` → `src/mimir_frontend/frontend/`**：
   - 在 `frontend/registry.py` 引入声明式注册辅助器（如 `@register_ops(...)` 或表驱动注册函数），替代原先冗长的命令式字典赋值。
   - 将 100+ 个 `_wrap_*` 方法按算子域拆入 `frontend/converters/`，统一负轴归一化、`keepdim`/`alpha` 解析及默认参数提取辅助函数。
   - 精简 `frontend/translator.py` 为纯粹的 FX 图遍历器与 dependent-type 函数构建器（包含 `build_model_function`），删除注释死代码 `_convert_tensor_constant`。
3. **拆解 `backend.py` + `audit.py` → `src/mimir_frontend/backend/`**：
   - 拆分为 `cache.py`、`runtime.py`、`diagnostics.py`、`compiler.py`，并在 `backend/__init__.py` 保持 Dynamo `"mimir"` 后端自动注册与公共符号导出。
   - **关键修复**：将 `cache.py` 中 `_mim_fingerprint()` 的源码指纹扫描从单层 `glob("*.py")` 升级为对 `mimir_frontend` 包根目录的递归 `rglob("*.py")`，确保任意子包代码变更都能自动使 JIT 缓存失效。
4. 删除旧 `operators.py`、`translator.py`、`backend.py`、`audit.py`，同步更新 `tests/` 与 `scripts/` 中的导入路径。

**Phase 3 Gate（验收标准）**：
- `src/mimir_frontend/` 下无超过 700 行的臃肿单文件。
- `uv run --no-sync pytest -q` 全量通过（含缓存失效测试、manifest 测试、动态 shape 测试及循环网络 E2E 测试）。
- 逐一运行 `models/py/*.py`（如 `uv run --no-sync python models/py/mlp.py`）全部数值对齐通过。

---

### Phase 4：测试套件模块化整理

**执行内容**：
1. 创建 `tests/conftest.py`、`tests/helpers.py` 与 `tests/backend/conftest.py`：提取重复定义的 `world` fixture、clang 可用性判断、Dynamo 状态重置夹具、`assert_ir_contains_in_order` 断言辅助函数与通用 shape 辅助函数。
2. 拆分超长测试文件（保持原有测试函数断言逻辑与覆盖矩阵不变）：
   - 将 `tests/test_basic.py`（3,144 行）按领域拆分为 `tests/ops/test_pointwise.py`、`tests/ops/test_reduction.py`、`tests/ops/test_linalg_nn.py`、`tests/ops/test_view_index.py`。
   - 将 `tests/test_torch_compile_backend.py`（1,823 行）拆分为 `tests/backend/test_compile_core.py`、`tests/backend/test_compile_ops.py` 与 `tests/backend/test_compile_nn.py`。

**Phase 4 Gate（验收标准）**：
- `uv run --no-sync pytest --collect-only -q` 收集到的测试用例总数 $\ge N$（确保拆分过程中无任何测试函数被遗漏或误删）。
- `uv run --no-sync pytest -q` 全量绿灯。

---

### Phase 5：`mimir` Org 迁移对齐与 CI/工程化收尾

**执行内容**：
1. **仓库与子模块地址切换**：
   - 将 `mimir-torch-plugin` 与 `mimir-runtime-plugin` 迁入 `github.com/mimir/`，更新 `scripts/bootstrap_mimir.sh` 中的默认克隆地址为 `https://github.com/mimir/...`（同时支持 `MIMIR_TORCH_PLUGIN_URL` / `MIMIR_RUNTIME_PLUGIN_URL` 环境变量覆盖）。
   - 将 `MimIR` 子模块 `frontend-dev` 分支同步至 `https://github.com/mimir/mimir.git`，更新 `.gitmodules` 与 `README.md` 中的所有仓库链接。
2. **许可证、依赖分组与静态检查**：
   - 添加根目录 `LICENSE`（与上游 `MimIR/LICENSE.TXT` 保持一致）。
   - 规范化 `pyproject.toml`：
     - 补齐 `description`、`readme = "README.md"`、`license`、`[project.urls]`；
     - 运行期 `dependencies` 仅保留 `torch`、`mim`、`numpy>=2.4.6`；
     - 将 `pytest`、`ruff`、`libclang>=18.1.1` 移入 `[dependency-groups] dev`，将 `pyyaml`、`einops` 移入 `bench`；
     - 添加 `[tool.ruff]` 规则（如 `E`, `F`, `I`, `UP`, `B`）并修复全仓 lint 告警。
3. **完善 GitHub Actions 工作流**：
   - 新增 `.github/workflows/ci.yml`：在 Linux 与 macOS 上执行 `ruff check`、`uv run --no-sync pytest -m "not slow" -q` 及模型导出一致性检查，作为快速 PR 必过门禁。
   - 更新 `.github/workflows/kernelbench.yml`：兼容 `main`/`master` 默认分支触发规则，使用 `uv sync --group bench` 替代手写 `uv pip install`。

**Phase 5 Gate（最终迁移验收清单）**：
1. `rg "hsqStephenZhang|HarithF"` 在仓内源码、脚本、配置与公开文档中零命中。
2. `git status` 干净，全新环境执行 `./scripts/bootstrap_mimir.sh` 一次成功。
3. `uv run --no-sync ruff check src tests scripts models` 零告警。
4. `uv run --no-sync pytest -q` 全绿且测试用例总数 $\ge N$。
5. KernelBench 回归抽检（`--suite ci` / `level1` / `level2 --size-divisor 16`）通过率不低于原 CI 门禁（Level 1 `1.00`、Level 2 `0.95`、Level 3 `1.00`）。

---

## 5. 重构过程中的关键不变量（防回归检查点）

1. **JIT 缓存指纹完整性**：包拆分为多级子目录后，`backend/cache.py` 必须递归扫描 `src/mimir_frontend/**/*.py`，否则编辑子模块后命中旧 `.so` 会掩盖真实 bug。
2. **后端自动注册副作用**：`import mimir_frontend.backend` 必须在导入时完成 `register_backend(mimir_backend, name="mimir")` 与 `torch._dynamo.config.allow_rnn = True` 设置，避免现有用法失效。
3. **原生调用 ABI 与内存所有权**：
   - 零长度张量归一化为 `Unit`（不占用原生函数指针参数槽位）的过滤逻辑不可改变；
   - 单输出 `clone` 打包及返回指针与输入缓冲区地址比对后再调用 `_LIBC.free` 的防 double-free 逻辑必须原样保留。
4. **逻辑维度 vs MimIR 物理归一化**：`ShapeRules` 与 `OperatorLibrary.shape_of` 维护的逻辑 rank（含长度为 1 的轴与 `SymInt` 符号轴）是 `transpose`、`keepdim`、广播与动态 shape 推导的根基，重构时严禁简化为直接读取折叠后的底层数组类型。
