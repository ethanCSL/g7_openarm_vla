# OpenArm 殘差 RL：在凍結的策略上加一個小修正

基礎策略（之後是微調過的 VLA，現在是腳本控制器）給出雙手的目標，這個模組在它和 WBC 之間加上
一個有界的六軸修正，處理最後幾毫米的接觸。基礎策略完全不改。

```text
基礎策略 ── Target ──> 修正與限制 ── Target ──> WBC ──> lowlevel ──> 馬達
                          ↑
          關節角、馬達命令與力矩（沒有 OptiTrack，也沒有力感測器）
```

- **第一階段**：在模擬中用 PPO 訓練，基礎策略的誤差、摩擦、間隙、延遲每回合重新抽。
- **第二階段**：接上機器人後，從少量回合量出零件真正的位置和策略怎麼偏，移動教過的軸線，需要時把模擬
  校正後續練（`adapt`）。另外也有直接從實機資料學的離線策略 RL（`finetune`），作為對照組。
- **任務寫在設定檔裡**：`residual_rl/*.toml`，插銷、固定螺栓、左手持螺栓共用同一套程式。

> 到目前為止都只在模擬中驗證過。基礎策略是腳本，不是 VLA；數字代表方法可行，不代表實機成功率。

## 檔案

| 檔案 | 內容 |
|---|---|
| `chain.py`、`stack.py` | 重現 WBC 與 lowlevel 的控制律；用真正的控制程式比對 |
| `robots.py`、`isaac.py` | MuJoCo 與 Isaac Sim 裡的機器人，同一個介面 |
| `env.py`、`base.py` | 訓練回合、獎勵、代替 VLA 的腳本策略 |
| `observe.py`、`contact.py` | 網路看到什麼；`contact.py` 接上快速接觸模型 $M_\theta$ |
| `guard.py` | 負載限制，訓練與實機跑同一份 |
| `ppo.py` | 第一階段的學習，也負責第二階段的續練 |
| `adapt.py`、`finetune.py` | 第二階段：移動軸線、校正模擬後續練；直接從實機資料學 |
| `robot.py`、`node.py` | 實機端：純邏輯與 DDS 節點 |
| `rehearse.py` | 不接機器人的演練：真正的節點控制模擬機器人 |
| `evaluate.py`、`trials.py` | 比較方法：模擬裡，以及實機的順序與統計 |

## 修正與限制

網路每 20 ms 輸出六個 $-1$ 到 $1$ 的數，當作修正量的變化速率，在固定件的軸線座標系裡積分：

$$\delta_{k+1}=\mathrm{clip}\left(\delta_k+a_k\,r\,\Delta t,\ -\delta_{\max},\ \delta_{\max}\right)$$

離開接觸區後修正量自動歸零。策略與修正加起來的目標再經過限制：手在接觸區內時，目標最多領先
量到的位置 $L$，推力估計 $f$ 接近預算 $f_{\max}$ 時領先量逐漸縮小，超過時反向退回。

為什麼要限制領先量：WBC 對量到的姿態做速度控制，lowlevel 再把速度積分成關節參考。
目標只要一直在前面，抵住東西時推力就會隨時間一直增加，領先量只決定增加得多快。

另外兩條規則：

- 右手要放開之前先卸力，最多等 0.5 s。手臂很軟，帶著 5 到 10 N 放開，手會跳 1 到 3 cm。
- 左手持螺栓時兩隻手都會讓步。

## 訓練與評估（工作站）

```bash
uv run scripts/residual_rl.py train residual_rl/peg.toml --out logs/residual_rl/peg_0 --seed 0
uv run scripts/residual_rl.py evaluate residual_rl/peg.toml correction=logs/residual_rl/peg_0/actor.pt
```

三百萬步在 6 核 CPU 上約 40 分鐘。`evaluate` 讓所有方法跑同一批起始誤差，並列出
Wilson 95 % 區間與成對檢定。常用選項：

| 選項 | 用途 |
|---|---|
| `--set guard.budget='[25,20,20,3,3,1.5]'` | 臨時改設定檔的任何一項 |
| `--size 0.5` | 基礎策略誤差的倍率 |
| `--real-programs` | 改用真正的 WBC 與 lowlevel 程式 |
| `--beyond '{"drag": 3}'` | 加上訓練時沒有的接觸效應 |

訓練好的三個網路在 csl 的 `~/g7_openarm_isaac/residual_rl/nets/`。成功率依序是只有基礎策略、加上負載限制、
再加上網路：

| 網路 | MuJoCo（120 回合） | Isaac Sim |
|---|---|---|
| `peg.pt` | 21%、19%、68% | 46%、48%、75%（48 回合） |
| `nut.pt` | 32%、41%、57% | 30%、48%、55%（96、192、192 回合） |
| `nut_dual.pt` | 12%、23%、57% | 9%、16%、29%（96 回合） |

螺帽在 Isaac Sim 裡歪超過約 4° 就很難咬上，MuJoCo 的螺牙用 `World.LEAN` 模仿這件事。沒有它時，
MuJoCo 練出來的網路在 Isaac Sim 不比只開限制好，所以改了螺牙模型就要用兩個模擬器都評估一次。

## 進實驗室前的演練

```bash
uv run scripts/residual_rl.py rehearse residual_rl/peg.toml --net NET.pt
uv run scripts/residual_rl.py rehearse residual_rl/peg.toml --net NET.pt --trouble policy
```

在本機的 loopback 上以實際速度跑，DDS domain 固定為 77，不會碰到機器人。
演練寫出的記錄含成敗標記，可以直接拿來試 `adapt`。
`--trouble policy` 讓策略在 2 秒後斷訊，手應該停在原地而且不放開。

## 實驗室步驟

下面每一步都通過才往下走。緊急停止按鈕放在手邊，第一次 live 時旁邊要有第二個人。

控制電腦上要先有機器人模型，它不在 repo 裡：把專案檔案的 `g7_isaac_import.zip` 解壓縮到 `~/g7_openarm_isaac`。
沒有它時，`check`、`teach` 與操作介面的 `residual` 都不會啟動。`scripts/lab_check.py` 會檢查這一項。

**1. 只聽，不動。** 操作介面開著、手臂 HOLD：

```bash
uv run scripts/residual_rl.py check residual_rl/peg.toml
```

「馬達力矩減去重力」要在摩擦能解釋的範圍內。若印出 `MORE THAN FRICTION EXPLAINS`，
先處理關節零點或夾爪重量，因為推力估計就是從這裡來的。

**2. 教固定件的位置。** 用手把兩個零件對好，量出已經配合的深度，手臂保持不動：

```bash
uv run scripts/residual_rl.py teach residual_rl/peg.toml --depth 10 --out logs/axis_peg.json
```

每次都把零件拆開再對好，加上 `--again` 重做，一共五次。檔案裡存的是平均，指令會印出每一次離平均多遠；
有一次特別遠就刪掉檔案重來。**這一步最值得花時間**：模擬裡教點完全準時成功率是 68%，誤差減半是 64%，
只教一次（每個方向約 1 mm、0.5°）是 50%。平均只能去掉每次都不同的誤差；關節零點偏掉這種每次都一樣的
去不掉，所以第 1 步要先過。固定件移動過就要重教。

它也會說離訓練時的位置多遠，以及從這裡手臂到不到得了各種起始位置。模擬裡固定件移開 5 到 10 公分、
手轉 30°，成功率和原位差不多（53% 到 67%，原位 61%）；移到手肘快伸直的地方就只剩 20%。
印出 `FAR FROM IT` 時把固定件移近一點，或在那裡重新訓練：`adapt` 會自動用教過的位置。

螺帽任務還要量螺牙起點對上的角度：兩手扶正，輕壓著把螺帽**反轉**，每圈會有一次「喀」地落下
約 0.5 mm，那就是起點對上的位置。在螺帽和螺栓上各畫一條線，之後讓螺帽從那個位置再退回
20° 到 90° 開始轉。Isaac Sim 的網格在相對轉角 $-45^\circ$ 對上（`real2sim/m16_nut.toml` 的 `meets`），
買來的螺栓一定不同，所以一定要自己量。

**3. 影子模式。** 在操作介面（`scripts/operator_console.py`）輸入：

```text
residual residual_rl/peg.toml logs/axis_peg.json NET.pt
wbc start
```

這時策略的目標原封不動送出，只記錄「如果開啟會怎麼改」。用 `look` 看記錄：

```bash
uv run scripts/residual_rl.py look logs/operator/*/residual/*.npz
```

空中移動時 `push` 應該在幾牛頓以內，`s` 在接觸的瞬間應該接近 0。

**4. 只開限制。** `residual guard`，再 `wbc start`。先在空中，再輕輕碰固定件。
確認推力停在預算附近、不會一直增加；故意停掉策略，手要停住。

**5. 小比例開始修正。** 依序 `residual live 0.25`、`0.5`、`1`，每一級至少五次。

**6. 記錄成敗，扣掉策略的固定偏差。** 每次結束時輸入 `residual success`、`residual failure` 或
`residual time`，手臂會 HOLD，並把結果寫進記錄。累積 15 到 50 回合後執行：

```bash
uv run scripts/residual_rl.py adapt residual_rl/peg.toml --start NET.pt \
    --logs logs/operator/<session>/residual --axis logs/axis_peg.json --out logs/residual_rl/peg_a1
```

它從記錄分出兩件事：教過的軸線離真正的孔多遠，以及策略平均瞄歪多少。策略瞄的位置是兩者的和，
成功的回合則直接看到孔在哪裡，所以兩種資料合在一起估計：

$$\hat x=\arg\min_{h,\,b}\;\frac{h^2}{\sigma_\text{teach}^2}+\frac{b^2}{\sigma_\text{policy}^2}
+\frac{(\bar a-h-b)^2}{\sigma_a^2}+\frac{(\bar p-h)^2}{\sigma_p^2}$$

$h$ 是孔的位置，$b$ 是策略的偏差，$\bar a$ 是策略平均瞄的位置，$\bar p$ 是成功時零件的位置。結果寫成新的
`axis.json`：軸線移到 $h$，`miss` 記下 $b$，之後在零件附近會從策略的目標扣掉。不用訓練，幾秒鐘完成。
成功的回合少於三次時只靠 $\bar a$，會改得比較少。影子模式和只開限制的回合也能用。軸線之後再改也沒關係，
每個記錄都存了當時的軸線與 `miss`。再校正一次時 `--axis` 給最新的檔案，它也記得最初教的位置。

`residual shadow` 不受影響，仍然是原本的策略；
`residual guard` 則會扣掉 `miss`，所以可以用來看「只扣偏差、不用網路」的效果。

在十二台假想的機器人上，30 分鐘資料把軸線誤差從 1.7 mm 降到 0.7 mm，平均成功率是：

| | 只教過一次 | 校正後 |
|---|---|---|
| 只開限制（`guard`） | 18% | 49% |
| 加上網路（`live`） | 50% | 59% |

校正去掉每次都一樣的誤差，網路處理每回合都不同的誤差。原本就用網路時，校正不一定變好（差 9 個百分點，
標準誤 7，有一台從 76% 掉到 41%）；校正後網路也不一定比較好（差 10 個百分點，標準誤 5）。
所以保留舊的 `axis.json`，用第 7 步比過再決定。

加上 `--steps 1000000` 會再用量到的偏差取代 `[errors]`，從 `NET.pt` 續練一百萬步，然後讓新舊兩個網路在
校正過的模擬裡跑同樣的 300 回合，新的明顯比較好（$p<0.05$）才採用。這一步在工作站約 25 分鐘。
換了基礎策略（例如新的 VLA 檢查點）時偏差會不同，才值得試；同一個策略續練，在模擬裡都沒有變好。

**7. 比較方法。** 先排好順序，每個起始位置各方法跑一次，先後隨機：

```bash
uv run scripts/residual_rl.py plan --starts 30 --methods shadow guard live --out logs/plan_peg.csv
```

照 `plan_peg.csv` 一列一列跑，用 `residual shadow`、`residual guard` 或 `residual live 1` 切換，每次都輸入成敗。
`shadow` 就是原本的策略，`guard` 是策略加上校正與限制，`live` 再加上網路。中途失手要重跑時直接 `hold`，沒有成敗標記的回合不會計入。跑完後：

```bash
uv run scripts/residual_rl.py tally logs/operator/<session>/residual/*.npz --plan logs/plan_peg.csv
```

它列出成功率、Wilson 95 % 區間、時間、最大推力和成對檢定。順序和計畫不符時會指出是哪一回合。
起始位置先用膠帶或 `pose N` 編號，每個方法才會從同一個地方開始。

順序建議：插銷、固定螺栓、最後才是左手持螺栓。

## 什麼時候會自己停

策略、機器人狀態或馬達命令超過 0.1 s 沒更新；數字不是有限值；任一隻手的推力超過預算的 2.5 倍。
停止時兩隻手保持在原地，推得太重的手會退回，夾爪維持原狀。`wbc start` 重新開始。

節點停止時仍然持續發送「留在原地」，因為 WBC 會一直追最後一個目標，節點若只是安靜下來，
手會繼續推。

## 接上真正的 VLA

GR00T 的節點就是操作介面的 `source policy`（見 `modules/g7_openarm_policy/README.md`）。
先選來源，再開修正，其餘步驟和上面一樣：

```text
source policy
residual residual_rl/peg.toml logs/axis_peg.json NET.pt
wbc start
```

其他策略只要把 `Target` 發到操作介面所選來源的話題即可，這個模組不需要改。VLA 還沒訓練好時可以先選
`source vr`，讓遙控的人當基礎策略，把實驗室步驟第 3 到 5 步走過一遍（這個組合還沒試過）。

換上 VLA 時要重新確認三件事：

1. 設定檔 `[errors] policy` 要改成 VLA 真正的誤差大小，然後重跑第一階段。誤差的大小用影子模式跑十幾回合，
   看 `adapt` 印出的「policy aims」就知道。
2. VLA 停止前應該再發一個「留在目前位置」的目標。GR00T 的節點已經這樣做。
3. 放開夾爪最多會晚 0.5 s，VLA 的時序要能容忍。

用影子模式收集的回合，錄檔裡 `extra_policy_*` 是 VLA 要的目標，`extra_target_*` 是手臂實際跟隨的目標。

## 換成別的任務

先有 real2sim 的任務檔（見 `modules/g7_openarm_real2sim/README.md`），再寫一個
`residual_rl/新任務.toml`：`task`、`start`、`[correction] size`、`[guard] budget`、`[goal]`，
以及代替策略的 `[[moves]]`。不需要改程式。

## 測試

```bash
uv run pytest modules/g7_openarm_residual_rl/tests
```

需要機器人模型（`~/g7_openarm_isaac`）的測試在找不到模型時會跳過。
