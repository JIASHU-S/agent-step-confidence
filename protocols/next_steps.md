**接下来的工作 — 2026-12-07**

状态：工作清单，不是预登记文件。记录 ACL 主会投稿前还要做的事。完成一项就在这里勾掉，并写上对应的提交号。

背景：外部审稿意见的 A 层修改已完成（提交 `214afab`）：
- 论文表述已收紧。
- MC1 修订到 v1.1。P2 改为对比最强的预设文本基线，新增 S6（只看问题的对照），S4 改为描述性结果，LOO 降为辅助证据。
- 审计抽样改为层内等概率抽样。

MC1 v1.1 已完成。冻结提交为 `201a471`，单次评分结果提交为 `4d1a866`。

---

**1. Windows 上的运行（按顺序；命令见 README 第 11、12 节）**

- [x] 1.1 对 final 轨迹做 pre-action 回放。两个模型各完成 600 题，回放输入和特征哈希已收录于 `201a471`。
  - `scripts/07_preaction_features.py --run runs/qwen7b-final`
  - `scripts/07_preaction_features.py --run runs/llama8b-final`
- [x] 1.2 运行 `scripts/23_confirm_main.py --dev-check`。编码器 revision 已记入 `201a471`。
  - 它在 legacy train 上拟合，在 legacy test 上评分，不读 final。
  - 首次运行会从 HuggingFace 下载 `sentence-transformers/all-MiniLM-L6-v2`。
  - 这一步只用来发现实现问题。不能据此改候选、C 网格或选择规则；要改就另起 v1.2 并写明原因。
  - 按 handcrafted / TF-IDF / embedding 的顺序，Qwen 的训练集 OOF AUROC 为 0.766 / 0.774 / 0.725，Llama 为 0.774 / 0.780 / 0.724。两个模型均选中 TF-IDF，在 legacy 测试集上的 AUROC 均为 0.752。
- [x] 1.3 运行 `scripts/23_confirm_main.py --freeze`。冻结清单 `manifests/main_confirmation/v1_frozen_inputs.json` 随 `201a471` 推送到 `origin/main-nei4zu`，随后启动评分。
- [x] 1.4 运行 `scripts/23_confirm_main.py`，对每个模型的 600 道 final 题各评分一次（`4d1a866`）。
  - 联合判定写入 [`results/main_confirmation.json`](../results/main_confirmation.json)。P1–P3、S1–S3、S5 和 S6 均达到预设的双模型判据。
  - 逐模型报告由脚本写入 `runs/<m>-final/results/main_confirmation_model.json`，并原样归档到 [`results/qwen7b-final/`](../results/qwen7b-final/main_confirmation_model.json) 和 [`results/llama8b-final/`](../results/llama8b-final/main_confirmation_model.json)。
- [ ] 1.5 运行 `scripts/24_label_audit.py sample --runs runs/qwen7b runs/llama8b --out audit/label_audit_v1`。只抽一次，`key.json` 先不给标注者看。

**2. 标签审计**

- [ ] 2.1 找到第二位独立标注者（B）。没找到之前，论文只写"作者单人审计"。
- [ ] 2.2 A、B 各自标注，约 7 小时/人。标完后运行 `24_label_audit.py score`。
- [ ] 2.3 按 `protocols/label_audit_v1.md` 第 3 节事先写定的规则解读。论文的 Limitations 要引用 search_distractor 层的 `S-PARTIAL` 比例。

**3. 评分之后改论文（`paper/acl/main.tex`）**

- [ ] 3.1 填 Table 3（`tab:confirm`）的 `\tbd` 单元格。表述按 MC1 第 5 节和第 8 节的映射走，P2 和 S6 不成立时也一样，结论不能临时改写。
- [ ] 3.2 Table 1、2、5 现在是 legacy 开发集的数字。主表改用 final 数字，开发集数字移到附录。
- [ ] 3.3 RQ3 只报告 forward vs last 的估计和区间。不声称"耦合修复连乘"。PSIS-LOO 放在辅助位置。
- [ ] 3.4 补引 "Doomed from the Start"（arXiv 2607.06503）。云端无法访问 arxiv.org，bib 条目要在本地补进 `paper/refs.bib`。
- [ ] 3.5 重新编译 PDF，检查是否仍为 8 页正文。
- [ ] 3.6 旧版 `paper/main.tex` 是否同步更新或删除，待定。

**4. 研究陈述（Kyoto / 伊藤孝行老师）**

修订稿只发给了用户本人，不进仓库。文件名 `Jiashu_Shi_Statement_of_Purpose_Ito_revised.docx`，含 8 处修订标记。

- [ ] 4.1 用户审阅并接受或拒绝修订。
- [ ] 4.2 MC1 评分后更新这几处：
  - "pre-registered confirmation … under way" 改成实际结果。
  - RQ1 的开发集数字，若被 final 证实，就去掉"preliminary"。
- [ ] 4.3 RQ2 的 held-out 结论可以照现在的写法写定。下面三点不写：
  - 耦合能修复连乘；
  - 标签差异导致了迁移差异；
  - 已完成双人审计。

**5. 待决定（已提出，用户尚未答复）**

- [ ] 5.1 主会标准下的补充实验：同题匹配源协议。在同一批 2Wiki 问题上比较"答案正确性"和"文档选择"两种源，并配一个新的 held-out 集，用来回应"迁移差异来自标签还是来自题目"。要做的话，先写协议并冻结，再采数据。
- [ ] 5.2 是否开 PR，把 `main-nei4zu` 合并到 `main`。`main` 目前落后 4 个提交。

**不做**

- final 上不重新选层，不换基线，不加新特征。新增分析都标为探索性。
- 冻结后不改 MC1。需要改就另起版本。
