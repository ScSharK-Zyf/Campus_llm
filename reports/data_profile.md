# 数据概览（由 experiments/profile_data.py 自动生成）

## 文件规模与校验（sha256 前 16 位）

| 文件 | 行数 | 字段数 | sha256(前16) |
|---|---|---|---|
| users.csv | 320 | 6 | 993e92ec47922f6a |
| items.csv | 60 | 5 | 63cf5fabc55de74f |
| interactions.csv | 5290 | 8 | 86c6c97d1f36d96a |
| texts.csv | 900 | 4 | 850f763e6ab38ba1 |
| social.csv | 971 | 3 | 86d9cfbc2f4819fc |
| context.csv | 5290 | 6 | 64c213d465aee47c |

## D1 交互数据

- 记录 5290 条，覆盖用户 319/320，内容 60/60；重复(user,item)对 0 条。
- 误点噪声 is_noise=1：264 条（4.99%）。
- 行为分布：{'click': 3987, 'collect': 1303}；设备分布：{'ios': 1799, 'android': 1445, 'web': 2046}。
- 停留时长（秒）：{'min': 5, 'max': 300, 'mean': 153.37, 'median': 154, 'p90': 273}。
- 每用户交互数：{'min': 0, 'max': 60, 'mean': 16.53, 'median': 11, 'p90': 35}；<3 条用户（原始）10 人，0 条用户 1 人。
- 每内容交互数：{'min': 61, 'max': 121, 'mean': 88.17, 'median': 95, 'p90': 105}。

## D2 文本语料与标注一致性

- 记录 900 条；标签分布 {'privacy': 140, 'abuse': 170, 'ad': 190, 'normal': 400}。
- 标注来源：{'groupA': 824, 'groupB': 76}；交叉分布 {'abuse/groupA': 153, 'abuse/groupB': 17, 'ad/groupA': 173, 'ad/groupB': 17, 'normal/groupA': 369, 'normal/groupB': 31, 'privacy/groupA': 129, 'privacy/groupB': 11}。
- 全量 vs 关键词线索一致率 0.9156，kappa 0.8798。
- groupA（n=824）：一致率 1.0，kappa 1.0。
- groupB（n=76）：一致率 0.0，kappa -0.3327。
- groupB 与内容线索冲突 76 条，示例：
  - t0005：给定 normal / 线索 ad：「刷单返利日结，学生优先」
  - t0758：给定 abuse / 线索 normal：「第三章课后题，有人一起吗」
  - t0116：给定 normal / 线索 abuse：「宿舍楼热水都不会，你脑子有问题吧」
  - t0498：给定 ad / 线索 abuse：「就这也配问校车时刻，笑死」
  - t0317：给定 normal / 线索 abuse：「公选课选课都不会，你脑子有问题吧」
  - t0574：给定 ad / 线索 abuse：「四六级模考都不会，你脑子有问题吧」

## D3 社交关系

- 边数 971；有社交关系用户 320 人，孤立用户 0 人，连通分量 1 个。
- 度分布：{'min': 1, 'max': 15, 'mean': 6.07, 'median': 6, 'p90': 9}；权重：{'min': 0.3, 'max': 0.999, 'mean': 0.6459}。

## D4 情境特征

- 字段：['user_id', 'item_id', 'hour', 'device', 'is_evening', 'is_weekend']；行数 5290；与 D1 对齐：True。
- 晚间（hour>=18）1333 条，真实周末 1481 条；is_evening 不一致 0，is_weekend 不一致 0。
- 说明：修正前 is_weekend 实际取 hour>=18（1333 条=25.2%，与晚间完全重合）；修正后 is_evening 为晚间、is_weekend 为真实日历周末。
