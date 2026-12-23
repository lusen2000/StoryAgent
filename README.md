# StoryBoard Agent · 多智能体故事分镜生成系统

把任意短故事文本自动转换为 4–8 镜故事板：五个 Agent 共享一块可审计的黑板，逐镜生成、逐镜验收、按需修复，最后输出分镜图、预览长图与完整运行记录。

```text
故事文本 → ScriptAgent → StoryboardAgent → RenderAgent → ReviewerAgent → ConsistencyAgent
              └──────────────────── Blackboard（共享黑板，落盘 storyboard.json）────────────────────┘
```

![报告第一页：四个故事板对比](assets/front_page.png)

> 与报告首页 Figure 1 一致：两个故事 × 两种风格，每行是一组 1×4 分镜条，直接由各次真实运行的逐镜图片拼成，用于展示 comic 风格预设对呈现效果的影响。完整实验与指标见 `report/main.pdf`。

---

## 1. Agent 原理与关键代码

### 1.1 共享黑板（Blackboard）

`story_agent/blackboard.py` 定义 `Character / Scene / Beat / Shot` 等数据结构和 `Blackboard` 容器。五个 Agent 不直接互相调用，只通过 `bb.post(agent, key, value)` 写入/读取状态；所有决策和日志随运行落盘为 `storyboard.json`，因此替换故事时不用改任何 Agent 代码。

```python
# story_agent/blackboard.py
@dataclass
class Shot:
    shot_id: int; title: str = ""; beat_id: int = 0
    shot_size: str = ""; composition: str = ""; lighting: str = ""; camera: str = ""
    characters: List[str] = field(default_factory=list)
    emotion: str = ""; scene_hint: str = ""; action: str = ""
    event_caption: str = ""        # 英文视觉事件句，build_prompt 以此为主体
    prompt: str = ""; image_path: str = ""; seed: int = 0
    review: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Blackboard:
    characters: Dict[str, Character] = field(default_factory=dict)
    beats: List[Beat] = field(default_factory=list)
    shots: List[Shot] = field(default_factory=list)
    def post(self, agent: str, key: str, value: Any) -> None:
        setattr(self, key, value)
        self.log(agent, "写入黑板 <- %s" % key)
```

### 1.2 ScriptAgent：通用故事解析

`story_agent/agents.py` 的 `ScriptAgent.run()` 调用 `script_parser.parse_story()`，从**输入文本本身**推导角色、外观 token、场景、情绪、全局风格与叙事节拍，再固化到黑板。解析器（`story_agent/script_parser.py`）提供 `rule`（默认，零依赖）和 `llm`（可选）两条路径，不含任何故事专属常量：

- 角色：姓氏/别名归一 + 词频，外观 token 按身份线索合成并按名字哈希固定配色；
- 节拍：`_split_beats()` 按段落/句子切 4–8 拍；`_event_caption()` 按动词词典抽「主体 + 动作 + 物件」的英文视觉事件句；
- 风格：`STYLE_PRESETS`（`mythic_ink` / `qin_rain` / `newsreel_1911` / `wuxia_epic` / `comic`）与按朝代关键词自动推导。

```python
# story_agent/agents.py · ScriptAgent.run
parsed = script_parser.parse_story(text, mode=mode, style=style)
bb.post(self.name, "characters", chars)      # 外观 token 固化，后续逐镜复用
bb.post(self.name, "scenes", scenes)
bb.post(self.name, "beats", beats)           # 含 event_caption
bb.post(self.name, "global_style", parsed.global_style)
```

### 1.3 StoryboardAgent：分镜编排

把节拍表展开成 4–8 镜。镜头语言（景别/构图/光线/运镜）由 `_plan_shot()` 按每拍文本关键词动态选择；一镜多拍时按主动作去重，最多保留两条 `event_caption`，并给每镜分配固定 seed 序列。

```python
# story_agent/agents.py · StoryboardAgent.run
n = max(4, min(max_shots, 8))
size, comp, light, cam = _plan_shot(merged, i, sc.weather if sc else "", sc.time if sc else "")
caps, seen_actions = [], set()
for b in grp:
    cap = b.event_caption
    action = cap.split(", in ")[0]
    if action in seen_actions: continue
    seen_actions.add(action); caps.append(cap)
shots.append(Shot(..., event_caption="; ".join(caps[:2]), seed=config.GEN["seed"] + i * 101))
bb.post(self.name, "shots", shots)
```

### 1.4 RenderAgent：情节优先的 prompt 拼接

`build_prompt()` 把**完整情节放在最前**：英文事件句打头（对 CLIP 友好），紧跟本镜完整原文情节，再依次接全局风格串、角色身份锚点、场景与情绪。风格串前置是为了避免被 CLIP 的 77-token 截断吃掉；`comic` 等预设会切换前缀，避免把画风拽回真人电影。

```python
# story_agent/agents.py · RenderAgent.build_prompt
lead = {"comic": "Anime textbook illustration depicting: ",
        "mythic_ink": "Mythic ink-wash illustration depicting: ",
        "newsreel_1911": "Documentary film still depicting: "}.get(
            bb.meta.get("style", ""), "Cinematic film still depicting: ")
parts = [lead + plot, bb.global_style,
         ("On screen: " + "; ".join(cast)) if cast else "",
         "Setting: " + s.scene_hint, "Mood: " + s.emotion]
return ". ".join(p for p in parts if p)
```

### 1.5 ReviewerAgent：验收与修复闭环

逐镜调 `metrics.evaluate_shot()` 得到四个分量与总分，不达标时按问题类型决策：曝光/对比/锐度类做局部修复（`repair_image`），情节不符或崩坏则换 seed 重画，单镜最多 `max_repair=2` 次。

```python
# story_agent/agents.py · ReviewerAgent.run
for attempt in range(1, config.THRESHOLDS["max_repair"] + 1):
    r = metrics.evaluate_shot(img, s, self.render.ref, s.prompt)
    if r["passed"]: break
    if r["action"] == "local_repair":
        img = metrics.repair_image(img, r["issues"]); img.save(s.image_path)
    else:
        _, info = self.render.render_one(s, attempt + 1)
        img = Image.open(s.image_path).convert("RGB")
```

### 1.6 ConsistencyAgent：跨镜一致性与分镜册

校验角色外观 token 复用率、全局风格串一致率、跨镜两两相似度（真实 DINOv2 特征余弦或 HSV 直方图代理），最后输出 `contact_sheet.png`、预览长图 `preview.png`、`storyboard.html`、`report.md` 并保存 `storyboard.json`。

```python
# story_agent/agents.py · ConsistencyAgent.run
feats = [metrics.dino_feature(im) for im in imgs]          # 真实 DINO 开启时
pair = [metrics._cos(feats[i], feats[j], _torch) for i in range(len(feats)) for j in range(i+1, len(feats))]
image_style = round(float(np.mean(pair)), 4)
bb.save(self.outdir / "storyboard.json")
```

主入口 `main.py` 按三阶段串起上述五个 Agent（`ScriptAgent`/`StoryboardAgent` → `RenderAgent` → `ReviewerAgent`/`ConsistencyAgent`），并把每条日志同时写入 `output/<故事名>_<时间>/run.log`。

---

## 2. Eval 实验做法与相关代码

评估分两层：**运行时的四项加权验收**（`story_agent/metrics.py`）和**事后的源依据标注对比实验**（`report/_run_p0.py`）。

### 2.1 四项评分与加权总分

`metrics.evaluate_shot()` 计算 CLIPScore、角色一致性、审美分、VLM 检查，并按 `S = 0.30T + 0.15C + 0.25A + 0.30V` 加权；通过条件是 `S ≥ 0.60` 且各适用分量都过各自门槛。无参考图时 DINO 权重重新分配，不静默记零。每项都有 real（真实权重）与 proxy（零依赖代理）两条路径，当前模式记在 `modes` 字段。

CLIP 采用标准 CLIPScore 口径 `clamp(2.5 × max(0, cos(q,d)), 0, 1)`，raw cosine 另存 `raw_cosine` 便于追溯：

```python
# story_agent/metrics.py · clipscore
sim = _cos(f.image_embeds, f.text_embeds, torch)
score = max(0.0, min(1.0, 2.5 * sim))
return round(score, 4), "real(CLIP ViT-B/32, CLIPScore×2.5)", {"raw_cosine": round(sim, 4), ...}
```

```python
# story_agent/metrics.py · evaluate_shot
w = {"clip": .30, "dino": .15, "aesthetic": .25, "vlm": .30}
total = w["clip"]*cs + w["dino"]*ds + w["aesthetic"]*aes + w["vlm"]*vs
passed = total >= th["overall"] and not failed
```

报告 Table 1 汇总了 5 个中文故事 × 2 种风格 = 10 次真实运行（每次 4 镜）的四项分量与 `S`；所有 CLIP 值均为标准缩放口径。

### 2.2 P0-1：源依据标注集

`report/p0_annotation_set.py` 定义 5 个故事 × 4 镜 × 3 条 = **60 条**检查项，每条含 `desc_en`（英文事件锚点）、`keywords`、`error_type`、`essential_a`（人工阅读源文本）和 `gold`（查看已保存 1×4 图条后的视觉标签）。两条独立通道判定「源文本是否要求该事件」：A 人工，B 确定性关键词规则（`keywords` 全部命中对应节拍）。整体一致率 78.3%，Cohen's κ = 0.306（fair）。

```python
# report/p0_annotation_set.py
dict(id='ccjj1a', story='ccjj', shot=1, type='event',
     desc_en='straw dummies lashed onto boats', desc_zh='船上扎满草人',
     error_type='event_omission', keywords=['草人'],
     essential_a=1, gold={'raw': 1, 'comic': 1})
```

```python
# report/_run_p0.py · annotator_b / kappa
def annotator_b(item):
    text = shot_action(item['story'], item['shot'])
    return int(all(k in text for k in item['keywords']))
```

### 2.3 P0-2：同一批图上的三种评估器对比

120 条 (item, run) 判定 = 60 项 × 2 种风格；3 个开发故事（草船借箭/陈胜/大禹，72 条）只用于调阈值，2 个留出故事（女娲/辛亥，48 条）用于测试。**正类 = 源需求未满足**。三种评估器：

1. **Cosine only**：`CLIPScore(modified prompt, image) ≥ 0.60` → pass，与 reviewer 完全同口径 `clamp(2.5 cos, 0, 1)`；
2. **Weighted reviewer**：已保存的 `S ≥ 0.60` → pass；
3. **Weighted + VQA**：在 weighted 基础上叠加源依据 VQA proxy。该 proxy 用 CLIP 比较图片与具体锚点描述、以及通用古装场景 baseline 的相似度之差：`diff = s["a clear photo of <anchor>"] - s[BASE_TEXT]`，减掉共性题材的基础分，只保留锚点事件的增量证据。τ = −2.432 仅在开发集上调出，`|diff − τ| ≤ 0.50` 时弃权并回退到 weighted 判定。

```python
# report/_run_p0.py · VQA proxy 与阈值
BASE_TEXT = 'a photo of people in historical costumes, generic scene'
def vqa_diff(image, desc):
    s = clip_sims(image, ['a clear photo of ' + desc, BASE_TEXT])
    return float(s[0] - s[1])

# 开发集上按 F1 搜阈值；测试集用 |diff - tau| <= UNCLEAR_BAND 弃权
pred = None if abs(r['diff'] - tau) <= UNCLEAR_BAND else (r['diff'] < tau)
comb = (not r['weighted_pass']) if pred is None else ((not r['weighted_pass']) or pred)
```

留出集结果（正类 = 源需求未满足）：

| Evaluator | Precision | Recall | F1 | False accept | False reject |
|---|---|---|---|---|---|
| Cosine only | 0.333 | 0.042 | 0.074 | 23 | 2 |
| Weighted reviewer | 0.667 | 0.250 | 0.364 | 18 | 3 |
| Weighted + VQA proxy | 0.571 | 0.667 | 0.615 | 8 | 12 |

事件锚点检查把 F1 从 0.364 提到 0.615、漏检（false accept）从 18 降到 8；但关系类错误（reversed action、跨故事污染）仍未解决，说明 CLIP 式问答对关系不敏感，需要真正的 VQA 模型。

复现实验：`report/_build_strips.py` 从各次运行的 `shots/` 生成 `report/_ann/*.png` 图条，`report/_run_p0.py` 读取本地 CLIP 权重计算并输出 `report/p0_results.json` 与 `report/p0_results.md`。

---

## 3. 运行

### 3.1 无模型跑通（rule + mock）

不需要 GPU、模型权重、LLM 或网络，只需 Python + `numpy` + `Pillow`：

```bash
python -m pip install -r requirements.txt

# 内置示例故事
python main.py --story chensheng --script-mode rule --backend mock --shots 4 --size 512x288

# 任意故事文本文件（相对/绝对路径均可）
python main.py --story D:/stories/my_story.txt --script-mode rule --backend mock --shots 4
```

运行结束后在 `output/<故事名>_<时间>/` 得到：

| 文件 | 内容 |
|---|---|
| `shots/*.png` | 逐镜画面 |
| `char_ref.png` | 角色外观参考/降级色卡 |
| `contact_sheet.png` | 分镜总览网格图 |
| `preview.png` | 预览长图：每镜「描述 + 画面 + 标题」 |
| `storyboard.html` | 分镜册，含完整 prompt、指标与输入故事全文 |
| `storyboard.json` | 共享黑板快照，可复现/审计 |
| `report.md` / `run.log` | 运行报告与控制台日志 |

> `--shots` 限制在 4–8 镜；故事文本太短时解析器会自动按句补足节拍。

### 3.2 run.bat

仓库根目录的 `run.bat` 是一键批处理，配置好 Python 路径、真实 CLIP/DINOv2 指标与 Z-Image 后端后依次跑 `chensheng` 的 era 风格与 comic 风格两组（即报告首页对比图对应的运行）。Windows 下双击即可执行；只想无模型验证流水线时用上面 3.1 的命令。
