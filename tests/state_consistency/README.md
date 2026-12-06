# 中文主目录：状态一致性测试

对象是仓库根目录的 `main.py`、`engine.py`、`world.py` 等中文实现，不使用 `track_2b/src`。
只新增测试文件；测试会将数据库、存档、配置和报告目录指向临时目录，不读取或覆盖正在使用的世界数据库。

## 复用

在项目根目录运行，沿用项目现有 Python 环境：

```powershell
python tests/state_consistency/run.py
```

结果保存在 `results/latest.json`。失败时退出码为 1；不会把发现的产品问题标成预期失败或自动修复源码。
要保留多次执行：

```powershell
python tests/state_consistency/run.py --output tests/state_consistency/results/my-run.json
python tests/state_consistency/test_operations.py StateConsistencyTests.test_invalid_stat_02
python tests/state_consistency/test_operations.py StateConsistencyTests.test_save_restore_01
```

必须在独立 Python 进程运行，避免其他测试预先导入的全局应用污染数据库路径。
Windows 测试客户端需要系统允许本机进程间通信；它不需要模型网络服务。

## 160 组的构成

`test_operations.py` 中的 `SCENARIOS` 定义 20 类流程，`VARIANTS` 定义 8 组参数，共 160 个独立测试方法。
这是 20 类约定的参数化覆盖，不宣称 160 种互不重复的业务规则。
参数包括 HP/SAN 为零、负变化触底、正变化、零变化、精确物品移除和不同非法数据类型。

| 类别 | 数量 | 验证目标 |
| --- | ---: | --- |
| 合法流程与重放 | 48 | 正常提交、重复提交、并发提交、存取档续接、摘要复用、扩写复用 |
| 非法操作与故障恢复 | 112 | 未准备、未扩写、错误队伍、旧令牌、旧世界、断流、缺失场景、空请求键、旧编辑、缺失房间、旧地图、事务故障、缺失物品、非法属性 |

每组通过真实 HTTP 入口生成候选、准备、扩写和提交。模型输出用固定样本代替，真实模型调用被阻止。
规则判断、数据库事务、存取档、状态版本和 HTTP 校验使用实际实现。
未启用百科后台编译和自动记忆维护，避免异步工作改变事务测试边界。

核心断言：

- 生成、准备和扩写不能提前修改已确认世界。
- 被拒绝的提交/编辑前后所有持久表内容相同。
- 故障注入发生在属性写入之后，验证外层事务回滚嵌套写入。
- 拒绝后通过合法准备、重试或重新生成继续，不直接修补数据库使其通过。
- 成功提交后，HP/SAN/背包精确符合预期，分支事件、工作记忆和编年记录各新增一次。
- 重复和并发请求只应用一次；最终 SQLite 完整性检查通过。

报告包含逐组耗时、失败堆栈、源码 SHA-256 和执行期间是否出现源码变化。
`source_unchanged=false` 的结果只用于诊断，应在源码稳定后重新运行。
覆盖边界：两请求线程竞争，不代表多进程/多机器压力测试；固定模型输出，不衡量模型生成质量。

根目录现有 `.gitignore` 忽略 `tests/`；这些文件已保存供本地复用，但不会自动出现在普通 `git status` 中。本任务没有修改忽略规则或暂存文件。
