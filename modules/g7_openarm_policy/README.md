# 從示範到 policy

把操作台錄下的 Quest 示範轉成 LeRobot 資料集，微調 GR00T N1.7，再讓它接在 Quest 的位置帶動手臂。
不綁定任務：任務文字和試驗一起存檔，訓練時就是語言指令。

> [!CAUTION]
> 目前只在模擬裡跑過，還沒有接過真的手臂與相機。第一次上實機請把 `policy.toml` 的 `hand_m_s` 調小，
> 手隨時放在急停上。這裡的速度限制不是安全裝置。

```mermaid
flowchart LR
  A[操作台錄檔<br/>npz 與影片] -->|policy.py convert| B[LeRobot 資料集]
  B -->|finetune.py| C[checkpoint]
  C --> D[GR00T 伺服器]
  D <-->|policy.py evaluate| B
  D <-->|畫面、關節角 / 手的軌跡| E[policy 節點]
  E -->|Target| F[WBC 與手臂]
```

GR00T 有自己的環境，和這個 repo 分開安裝，兩邊只用網路連線。伺服器可以在控制電腦、Thor 或另一台電腦上。

## 1. 收示範

照 [操作台的說明](../g7_openarm_monitor/README.md) 用 Quest 錄製，注意五件事：

- **任務**欄寫一句完整的話，例如 `turn the nut onto the bolt`。同一個任務每次都用同樣的文字。
- 三台相機都要開。位置、鏡頭與曝光之後不能再動，動了就要重新收資料。
- 每次從差不多的手部位置開始。執行時第一個目標離手超過 10 cm，節點會拒絕啟動。
- 開始錄就動手，中途不要停下來想。模型只看當下的畫面，沒有記憶，示範裡停頓愈久，它愈容易停在那裡不動。
- 做壞的試驗在頁面上丟掉，轉檔不會用到。

錄檔程式會記下 WBC 實際跟隨的手部目標（`rt/wbctarget`），這就是訓練用的 action。
沒有這個訊號的舊錄檔也能轉，會改由關節命令推算手的位姿。

## 2. 轉成資料集

```bash
uv run scripts/policy.py convert --out datasets/nut       # 讀 logs/recordings，寫出 train/ 與 holdout/
uv run scripts/policy.py check datasets/nut/train         # 筆數、長度、任務文字、可疑的試驗
```

每 10 筆留 1 筆在 `holdout/`，不參加訓練。不能用的試驗會列出原因並略過。

| 選項 | 用途 |
|---|---|
| `--cameras left_wrist,right_wrist` | 只用部分相機，例如頭部相機還沒決定時 |
| `--task "..."` | 改用這段文字，不用錄檔裡的 |
| `--height 0` | 保留原始影像大小。預設縮到高 256，和 GR00T 內部的大小相同 |
| `--keep-still` | 不剪掉頭尾靜止的時間 |

每一格（每秒 30 格）只放當時**已經收到**的畫面與關節角，和實機執行時看到的一樣。

| 內容 | 欄位 |
|---|---|
| `observation.state` | 兩手位姿（底座座標，位置與旋轉矩陣前兩列）、夾爪開度、14 個關節角、14 個關節力矩 |
| `action` | 兩手的目標位姿、夾爪開度、14 個關節命令 |

OptiTrack 不在裡面，因為執行時沒有它。

## 3. 安裝 GR00T（訓練與推論的電腦各一次）

```bash
git clone https://github.com/NVIDIA/Isaac-GR00T && cd Isaac-GR00T
git checkout 83485ee                                      # 這裡測試過的版本
uv sync --frozen
uv run python <repo>/modules/g7_openarm_policy/gr00t/prepare_base.py ~/models/gr00t-n1.7
```

在 Thor 上不要用 `uv sync`，改執行 `bash scripts/deployment/thor/install_deps.sh`，之後每個終端機先
`source .venv/bin/activate` 與 `source scripts/activate_thor.sh`，並省略指令開頭的 `uv run`。它需要 JetPack 7.2，見
[GR00T 的 Thor 說明](https://github.com/NVIDIA/Isaac-GR00T/blob/main/scripts/deployment/README.md#jetson-thor-setup)。
NVIDIA 在 AGX Thor 上量到每次推論 107 ms（兩台相機、沒有加速），三台相機會再慢一些。

GR00T N1.7 的權重可以直接下載，但它會去查 `nvidia/Cosmos-Reason2-2B` 的設定與分詞器，那一頁要登入並同意條款。
`prepare_base.py` 改用它的原型 `Qwen/Qwen3-VL-2B-Instruct`，不需要同意條款；權重仍然全部來自 GR00T，
有任何一個對不上就會報錯。同意條款之後想用原本的名稱，兩支程式都加上
`--backbone nvidia/Cosmos-Reason2-2B`。

## 4. 微調

在 `Isaac-GR00T` 裡執行：

```bash
uv run python <repo>/modules/g7_openarm_policy/gr00t/finetune.py \
    --base ~/models/gr00t-n1.7 --data <repo>/datasets/nut/train --out ~/models/nut --fit 40
```

| `--fit` | 顯示卡 | 訓練的部分 | 驗證 |
|---|---|---|---|
| `40` | 40 GB 以上 | 整個 action head，NVIDIA 的預設做法 | NVIDIA 文件的建議，這裡沒有跑過 |
| `24` | 24 GB | 同上，凍結的部分改 16 位元，最佳化改 Adafactor | 只有估算，沒有跑過 |
| `12` | 12 GB | 編碼器、解碼器與每一層的小型附加量（LoRA） | RTX 5070 實測：batch 8 用 10.7 GB，每秒 1.75 步 |

`--fit 12` 適合確認流程和小任務，正式結果請用 `40`。用它在 72 筆模擬示範（左右手各夾一顆位置不固定的球）上訓練
4500 步、42 分鐘後，1 秒後的預測誤差是 22 mm，停著不動是 38 mm。放回模擬裡執行 8 次，6 次雙手都在球附近
閉合，離球 1 到 32 mm；另外 2 次停在起點上方沒有下去。
`launch_finetune.py` 的選項都能接在後面，例如 `--max-steps 5000`、`--global-batch-size 16`、
`--save-only-model`（不存最佳化狀態，省硬碟）。想在現有結果上繼續訓練，把 `--base` 指到上一次的 `--out`。

相機與 action 的種類用環境變數選，見 [`g7_modality.py`](gr00t/g7_modality.py)。預設是三台相機、
相對的手部位姿、一次預測 40 格（1.33 秒）。

## 5. 開伺服器，先離線評估

```bash
uv run python gr00t/eval/run_gr00t_server.py --model-path ~/models/nut \
    --embodiment-tag NEW_EMBODIMENT --host 127.0.0.1          # 在 Isaac-GR00T，需要約 7 GB 顯示記憶體
uv run scripts/policy.py evaluate datasets/nut/holdout        # 在這個 repo
```

`evaluate` 印出預測和示範在 0.2、0.5、1.0 秒後相差幾 mm、幾度，下一行是「停著不動」的誤差。
**沒有明顯小於停著不動，就不要上實機。** 誤差小也不保證任務會成功。

> [!WARNING]
> 伺服器沒有密碼，能連到它的人都能使用或關掉它。`--host` 只填 `127.0.0.1`，或機器人專用網路的位址。

## 6. 上實機

1. `policy.toml` 填好 `[server]` 的位址，`task` 填和示範**完全相同**的文字（`check` 會列出）。
2. 關掉操作台頁面的相機程式。一台相機同時只能給一個程式用。
3. 啟動手臂控制 `uv run scripts/real.py`，在它的終端機輸入 `source policy`。等 `status` 顯示 `ready`。
4. 用 `home` 或 `pose` 把手移到示範的起點，再輸入 `wbc start`。
5. `hold` 隨時停止。

沒有模型也能試接線，在模擬裡讓兩手畫圈：

```bash
uv run python modules/g7_openarm_policy/tests/stand_in_server.py     # 假的伺服器
uv run scripts/sim_vr.py                                             # 另一個終端機：source policy、wbc start
```

節點每 0.3 秒要一段新的軌跡，從拍下畫面的時刻算起，模型思考時過掉的格子會跳過。手的速度、轉速與夾爪速度受
`[limits]` 限制。連續 3 秒沒有新軌跡（相機、伺服器或網路斷了）節點就結束，最後一個目標是手目前的位置，
操作台隨即停住手臂。如果手臂一直不動，看 `logs/operator/` 裡的 `policy.log`：出現
`the hands wait` 表示 WBC 沒有送出 `rt/wbctarget`，通常是另一台電腦上的程式還沒更新。

如果手停在半路猶豫不決，把 `replan_s` 調大（例如 0.8），讓每段軌跡多執行一些再換。代價是反應變慢。
上面的模擬任務改成 0.8 後，8 次有 7 次完成，次數太少，只能當參考。

執行時若同時錄檔，`extra_policy_*` 是模型要的目標，`extra_target_*` 是手臂實際跟隨的目標。
兩者平常相同，中間插入修正（例如殘差 RL）時才會不同。

## 檔案

| 檔案 | 內容 |
|---|---|
| `layout.py` | state 與 action 每個數字的意思，轉檔、節點與 `modality.json` 都用它 |
| `episodes.py` | 一份錄檔變成一段示範：對齊時間、挑出完整的一段、剪掉靜止 |
| `lerobot.py` | 寫出 LeRobot v2.1 資料集（GR00T N1.7 只讀第 2 版） |
| `evaluate.py`、`client.py` | 離線評估、和 GR00T 伺服器通訊 |
| `node.py` | 操作台的 `policy` 來源 |
| `gr00t/` | 在 GR00T 的環境裡執行的三支程式 |

## 還沒做的事

- 接上真的相機與手臂各確認一次，尤其是頭部相機選定之後的畫面。
- 在 Thor 上安裝 GR00T 並量推論時間。這裡只在 RTX 5070 上量過，每次 0.14 到 0.51 秒（三台相機、同時有別的工作）。
- `--fit 24` 與 `--fit 40` 沒有顯示卡可以試。
