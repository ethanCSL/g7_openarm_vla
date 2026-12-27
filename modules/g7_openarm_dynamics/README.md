# OpenArm 快速接觸模型 $M_\theta$：從辨識好的模擬蒸餾出來

看機器人過去 0.5 秒自己的訊號，說出兩個零件現在的接觸狀態，並預測接下來 100 ms 照某串命令走會怎樣。
給殘差 RL、規劃器或安全層用。流程是：

$$
\text{real2sim 找到的參數 } \phi^* \;+\; \text{神經殘差}
\;\rightarrow\; \text{在模擬裡產生大量軌跡}
\;\rightarrow\; M_\theta
\;\rightarrow\; \text{用真機錄檔微調}
$$

- **不連手臂。** 只讀檔案。
- **執行時不需要 OptiTrack。** 輸入只有馬達角度、速度、力矩、送出去的命令、夾爪，加上「大概在哪裡」的
  兩個座標系（差幾毫米、一度左右沒關係，訓練時就是這樣給的）。OptiTrack 只在訓練與驗收時當真值。
- **任務寫在設定檔裡。** `contact_model/*.toml` 指向 `real2sim/*.toml`，插孔、接頭、螺帽是同一份程式。
- **使用時只需要 numpy 與 torch**，在 Isaac Lab 的 Python 和機器人上都能跑。

> 目前只用模擬產生的資料訓練與驗收過。蒸餾用的神經殘差，學的是第 2 項自己設計的隱藏效應，
> 有了真機錄檔要重新辨識、重新學殘差、重新蒸餾，指令見[進實驗室之後](#進實驗室之後)。

## 怎麼用

```python
from g7_openarm_dynamics import ContactModel, Window

model = ContactModel.load("m_theta.pt", device="cuda")
signals = {}  # q, dq, tau, q_cmd, dq_cmd, tau_cmd, kp, kd: (N, 50, 14); grip, grip_cmd: (N, 50, 2)
window = Window(**signals, axis=axis, in_hand=in_hand)  # (N, 4, 4)

reading = model.read(window)  # 現在：mode、slip、pose、features、doubt
ahead = model.ahead(window, q_cmd, grip_cmd)  # 照這些命令走，1 到 10 個 10 ms 之後
later = model.advance(window, q_cmd, grip_cmd)  # 那時的視窗，可以接著再往下推
```

輸入是 numpy 就回 numpy，是 torch 就回 torch。欄位的形狀、單位與正負號都寫在
[`window.py`](src/g7_openarm_dynamics/window.py)，最容易弄錯的是這幾點：

| 項目 | 約定 |
|---|---|
| 座標 | $s, x, y$ 以 mm、傾角與轉角以度；$s$ 越大越深 |
| 命令的最後一列 | 到這一刻為止最後送出去的命令；先問再送的控制器放「正要送的」 |
| `ahead` 的第 $j$ 列命令 | 視窗最新命令之後第 $j+1$ 個 10 ms 送出的 |
| `axis` | 固定件的配合座標系，在底座或（左手持栓時）在左手 TCP 裡 |
| 兩個座標系繞軸的轉角 | 圓的零件（`free`、`helix`）隨便轉都可以，答案沿著你給的 $x, y$ 軸；`keyed` 的零件要照實給 |
| `in_hand` | 夾住那一刻的移動件座標系，之後在手裡滑動不要自己更新 |
| 力 | 固定件對移動件的力，壓緊時 $s$ 方向是負的 |

`doubt` 是五個成員意見分歧的程度，在像訓練資料的地方約為 1。明顯大於 2 時，表示正在做訓練資料沒有的動作，
不要相信預測。`pose_sd`、`load_sd` 則是「就算模型是對的，事情本身有多隨機」。

## 指令

```bash
uv run scripts/contact_model.py --help
```

| 指令 | 做什麼 | 需要 |
|---|---|---|
| `simulate` | 用辨識結果與神經殘差，產生動作隨機的整段軌跡 | CPU、MuJoCo |
| `convert` | 把 `g7_openarm_contact` 處理好的錄檔轉成同一種格式 | OptiTrack 錄檔 |
| `train` | 訓練，`--add` 可以加入策略跑出來的軌跡 | GPU 較快 |
| `tune` | 從既有模型接著學，每一批有一半來自真機錄檔 | GPU 較快 |
| `examine` | 在沒看過的軌跡上驗收，寫出 `report.md`、`report.json` 與圖 | |
| `info` | 印出模型檔的來歷 | |

`--model` 是 `contact_model/` 裡的設定檔，`--assets` 是放 URDF 的資料夾（預設 `~/g7_openarm_isaac`）。
資料夾與檔名這類引數放在選項前面。

## 進實驗室之後

假設錄檔已經用 `scripts/contact_data.py process` 處理好，放在 `logs/contact/processed`：

```bash
# 1. 重新辨識參數、重新學神經殘差（real2sim 的 README 有細節）
uv run scripts/real2sim.py identify logs/contact/processed --task real2sim/m16_nut.toml \
    --sim mujoco --out artifacts/real2sim/nut
uv run scripts/real2sim.py learn logs/contact/processed --task real2sim/m16_nut.toml \
    --sim mujoco --found artifacts/real2sim/nut --out artifacts/real2sim/nut_residual

# 2. 用新的結果產生蒸餾資料並訓練
uv run scripts/contact_model.py simulate logs/contact_model/nut --model contact_model/nut.toml \
    --found artifacts/real2sim/nut/result.json \
    --residual artifacts/real2sim/nut_residual/steady.npz --trials 1000
uv run scripts/contact_model.py train --model contact_model/nut.toml \
    --data logs/contact_model/nut --out artifacts/contact_model/nut.pt

# 3. 用錄檔微調，留四分之一的錄檔驗收
uv run scripts/contact_model.py convert logs/contact/processed --model contact_model/nut.toml \
    --out logs/contact_model/nut_real
uv run scripts/contact_model.py tune artifacts/contact_model/nut.pt \
    --model contact_model/nut.toml --real logs/contact_model/nut_real \
    --data logs/contact_model/nut --out artifacts/contact_model/nut_tuned.pt

# 4. 驗收：用另外錄的、微調沒看過的錄檔，微調前後各跑一次
uv run scripts/contact_model.py convert logs/contact/held_out --model contact_model/nut.toml \
    --out logs/contact_model/nut_held_out
uv run scripts/contact_model.py examine artifacts/contact_model/nut_tuned.pt \
    --model contact_model/nut.toml --data logs/contact_model/nut_held_out \
    --out artifacts/contact_model/nut_report
```

- 第 2 步的 `--residual` 用 `steady.npz`（固定大小的煞車）還是 `residual.npz`（完整的神經殘差），看 `learn` 的報告哪個準。
- 第 4 步先看報告裡的**懷疑度**。大約 1 以下是正常；明顯大於 2 表示真機的行為不在模擬資料裡，先查原因再用。
- 想先用現有的模型，直接做第 3 步也可以。
- 錄檔沒有力感測器，所以力的預測只從模擬學，微調不會改善它。
- 一個資料夾裡同時有固定螺栓和左手持栓的錄檔也沒關係，`convert` 只挑設定檔說的那一種。

左手持栓用 `contact_model/nut_left.toml`。這種情況的參數仍然從固定螺栓的錄檔辨識。

## 模型裡面

- **輸入**（[`inputs.py`](src/g7_openarm_dynamics/inputs.py)）：先用運動學把關節訊號換成配合座標：零件在哪、
  這 0.5 秒走了多少、速度、落後命令多少，以及用力矩回授減前饋反推的接觸力；再加上參與的手臂各關節的
  角度、速度、落後與額外力矩。所以同一個模型在不同姿態下看到的是同一件事。
- **網路**（[`network.py`](src/g7_openarm_dynamics/network.py)）：五層因果卷積（往回看 63 個取樣）得到 64 維特徵；
  接上模式、打滑、真實位置的輸出；再由 GRU 一個 10 ms 一個 10 ms 地讀入計畫中的命令，
  輸出位移、力與馬達訊號的高斯分布。五個成員各自有 15% 的軌跡看不到。
- **照命令走的位移直接當底。** 網路說的是「命令的位移有幾成會實現」再加上修正。所以手在空中快速移動時，
  就算速度超過訓練資料，預測也不會離譜；頂到東西時則是零成。
- **損失**（[`train.py`](src/g7_openarm_dynamics/train.py)）：分類、高斯概似（$\beta$-NLL，$\beta = 0.5$）、
  位移逐步變化的誤差。少見的模式抽多一點，事後把機率修正回來。
- **訓練時故意加的誤差**（[`pool.py`](src/g7_openarm_dynamics/pool.py) 的 `Errors`）：關節零點 0.15°、力矩比例 10%、
  固定件座標系 1.5 mm 與 0.7°、手中零件 0.7 mm 與 0.7°。
- **座標系繞軸怎麼轉都一樣**（[`inputs.py`](src/g7_openarm_dynamics/inputs.py) 的 `level`）：圓的零件繞軸的轉角沒有意義，
  螺帽的螺紋從哪裡開始也沒人知道。模型自己把固定件座標系轉到「底座的上方朝 $-y$」，轉角從最新的取樣算起，
  算完再把答案轉回你給的座標系。有鍵的零件（`keyed`）不這樣做。

## 資料從哪裡來

[`simulate.py`](src/g7_openarm_dynamics/simulate.py) 用 MuJoCo 跑整段軌跡。一半用辨識出的最佳參數，
一半從辨識的不確定範圍抽（放寬 1.5 倍）。手臂的命令有兩種來源：

- `body`（65%）：和真機一樣，WBC 看著量到的手部位置，低階控制再積分。手被擋住時，推力會隨時間變大。
- `joints`（35%）：直接給關節角度，也就是辨識用的錄檔的做法。

動作包含任務檔裡的動作、隨機的推拉、側移、傾斜、扭轉，以及像殘差策略那樣的小修正。
三成的軌跡從 20 到 150 mm 外開始，以每秒 0.08 到 0.7 m 靠近。

## 已知限制

- MuJoCo 把接合處寫成公式，**沒有咬死與錯牙**，所以螺帽模型的「卡住」沒有學過，不要用它的機率。
- 左手持栓時，螺栓在左手夾爪裡不會滑動。
- 零件在手裡滑動若發生在 0.5 秒以前，`read` 的 `pose` 看不出來，只會在 `pose_sd` 反映。
- 錄檔只有在很確定時才標接觸模式，其餘標成未知，不參與模式的訓練與驗收。螺帽用 `g7_openarm_contact`
  的標籤，但它的「咬死」只在命令還在轉的時候採用：轉完停著時，關節摩擦也會讓手落後命令。

## 換成別的任務

先照 real2sim 的 README 寫好 `real2sim/<任務>.toml`（要有 `[mujoco]`），再寫三行的
`contact_model/<任務>.toml`。可以改的項目見 [`settings.py`](src/g7_openarm_dynamics/settings.py)。

## 測試

```bash
uv run pytest modules/g7_openarm_dynamics
```
