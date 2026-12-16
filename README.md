# comic-balloon-classification

Comic speech-bubble **shape classification**: BubblePop segments the bubbles,
OpenCV geometry classifies each bubble's shape type.

## 气泡类型（9 类）

通过网络调研（Wikipedia *Speech balloon* / 维基百科「對話框 (漫畫)」/ CLIP STUDIO
TIPS 教程 / MediBang 教程 / 日文「フキダシ」词条 / 巴西、韩国论文）归纳，漫画气泡按
**形状/边缘** 大致可分为以下几类：

| 类型 | 中文 | 典型含义 | 生成/分割后的几何特征 |
| :--- | :--- | :--- | :--- |
| `oval` | 圆形/椭圆对话气泡 | 普通对话 | 光滑闭合曲线，无直边 |
| `tall` | 细长竖椭圆气泡 | 日漫竖排气泡 | 细长（长短轴比大），光滑 |
| `rect` | 矩形/方形旁白框 | 旁白、画外音、字幕 | 4 个直角，轮廓填满外接矩形 |
| `rounded_rect` | 圆角矩形气泡 | 日漫竖排对话气泡（竖长方框+圆角） | 长直边 + 圆角，填满外接矩形 |
| `wiggled` | 不规则波浪边缘 | 颤抖、虚弱、恐惧、手绘感 | 低频起伏，曲率变化中等 |
| `cloud` | 云朵/思考气泡 | 内心独白、思考、回忆 | 多个圆弧状凸起，凹口宽而深 |
| `burst` | 爆炸/锯齿喊叫气泡 | 喊叫、愤怒、大声广播 | 尖锐三角形锯齿，凸出高、凹口深 |
| `spiky` | 放射/刺猬形气泡 | 震惊、怒火、锐利到刺的强调框 | 细密浅齿，齿数多、幅度小 |
| `polygon` | 棱角多边形气泡 | 机器人、电子语音、特殊角色 | 少量直边 + 尖角（非直角） |

> 另外还有**虚线耳语框、破碎气泡、无边框气泡、重叠共享气泡**等——它们靠线型/语义
> 而非形状区分，纯几何分类器不处理（分割模型一般也不把它们当独立气泡）。

## 流水线

```
图片 ──BubblePop 分割(白边 padding 48px)──▶ 每个气泡 mask
   ──strip_tail 去除尾巴─────────────────▶ 气泡本体 mask
   ──几何特征(全部尺度/旋转无关)──────────▶ 规则级联 ──▶ 9 类之一
```

关键特征（`classify.py: geometric_features`）：

- `curv_var`：平滑轮廓后单位弧长上的转角变化量 → **锯齿度**
  （光滑 0.6 / 手绘 1.5 / 云朵 3 / 爆炸 4.5）
- `straight_frac`：轮廓落在「直段」上的比例 → 矩形/多边形/圆角矩形
- `extent`：面积 / 最小外接旋转矩形面积 → 方框类高、椭圆类低
- `pca`：主轴长短比 → 细长气泡
- `n_vf`：极细 ε 多边形近似顶点数 → 密集锯齿（spiky）
- `solidity`：面积/凸包面积 → 锯齿类低
- `n_m` / `turn_m`：中 ε 多边形近似的顶点数与中位转角 → 直角 / 圆角 / 多边形

规则级联（`classify_features`）：rect → tall → 方框族(rounded_rect/polygon)
→ 强锯齿族(cloud/burst) → 光滑族(oval/wiggled) → 中等锯齿(spiky/wiggled)。

尾巴（speech tail）会先用形态学开运算 + 距离变换重建剥离，避免影响形状判断。

## 用法

```bash
# 依赖：opencv-python numpy torch ；模型在 ../bubble-pop-main/model.pt
python classify.py rectangle.jpg round.jpg wiggled.jpg wiggled-2.jpg
python classify.py some_page.jpg --out-dir output     # 标注结果保存到 output/

# 生成合成测试数据（9 类 × N 个）
python synth.py --out synth_data --per-class 12 --seed 2

# 评估：mask 模式（几何规则上限）与 e2e 模式（分割 + 规则）
python evaluate.py --data synth_data --mode both
```

## 测试结果（`synth_data`, 9 类 × 12 = 108 个合成样本）

| 模式 | 准确率 |
| :--- | :--- |
| mask-only（真值 mask 上的几何分类） | **99/108 = 0.917** |
| end-to-end（BubblePop 分割 + 几何分类） | 81/108 = 0.750 |

e2e 掉分主要来自分割：合成图里密齿的 spiky / 小尺度的 cloud 被模型平滑掉，锯齿特征
变弱后落入 wiggled；真实漫画页上的气泡通常更大、更清晰。

4 张真实示例图全部正确：`rectangle.jpg→rect`、`round.jpg→oval`、
`wiggled.jpg→wiggled`、`wiggled-2.jpg→wiggled`。

## 文件

- `classify.py` — 分割（BubblePop）+ 去尾 + 几何特征 + 规则分类 + CLI
- `synth.py` — 合成漫画气泡生成器（9 类，带真值 mask）
- `evaluate.py` — 合成数据上的 mask / e2e 评估
- `synth_data/` — 生成的测试数据（`--per-class 12 --seed 2`）
- `output/` — `classify.py` 输出的标注图
