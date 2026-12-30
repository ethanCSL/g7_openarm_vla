# OpenArm 演練：不接任何硬體，走完實驗室的一天

把馬達、底盤的 IMU、OptiTrack 驅動、Quest、D435i、`ros2` 與 ssh 換成假的，其他程式都是真的。
實驗室要打的指令一字不改就能在這裡跑，壞掉的地方可以先在家裡找到。

- **假手臂**是 MuJoCo 模型，接在假的 `damiao_can` 後面，所以 `real_robot.py`、lowlevel 與 WBC 都是真的。
  每一軸藏了一個已知的零點誤差，底座也有一點傾斜，用來檢查校正找不找得回來。
- **假 OptiTrack** 送出底座、兩個夾爪與兩個零件的剛體，有延遲、雜訊，標記座標系是隨機貼的。
- **假底盤**是四個舵輪在平地上滾，不打滑，也不會撞到東西。IMU 照它轉的角度回報。
- **假 Quest** 看著錄檔程式，一開始錄就做一次完整的動作：轉手腕、靜止、接近、組裝、放手、退開。
- **兩個零件**的接觸是簡化的彈簧與螺旋約束，用來檢查流程，不能用來估計實機的成功率。

> 假手臂也會送 `rt/lowstate`。它有自己的 DDS domain（87 與 88），設定檔若不是 50 以上的 domain，
> 程式會拒絕啟動。**不要在演練資料夾以外使用假裝置，也不要把演練資料夾的 `config.toml` 複製到 repo。**

## 自動演練

```bash
uv run scripts/rehearsal.py setup --task bolt          # 或 peg、connector
uv run scripts/rehearsal.py run                        # 全部，約 35 分鐘
uv run scripts/rehearsal.py run trials data --trials 3 # 只跑其中幾段
```

| 名稱 | 做什麼 | 檢查什麼 |
|---|---|---|
| `poses` | `optitrack.py static` 走 28 個姿勢，`solve --joint-offsets`，把印出的零點貼回兩份 `config.toml` | 零點誤差與藏起來的值差多少 |
| `again` | 貼完再錄 12 個姿勢 | OptiTrack 與關節角算出的手差多少 |
| `sweep` | `joint_sweep.py run` | 重力法的零點與它自己說的誤差是否相符 |
| `parts` | 用手轉（插）零件的兩段錄檔與 `calibrate` | 導程、端面位置 |
| `weights` | `home` 之後右手掛 0、0.1、0.2、0.3、0.5、0 kg，`record weight` 與 `weights` | 馬達力矩反推的重量差多少 |
| `trials` | console 啟動全部程式，`home`、`wbc start`，用 Quest 錄幾筆 | 每筆都存檔，沒有問題訊息 |
| `data` | `process`、`dataset` | 標註的結果 |
| `guided` | 從操作台的「校正」頁籤做三次：零點有偏、改好零點之後、右夾爪的標記被碰歪 15 mm | 零點與標記有沒有分開，標記動過時 `config.toml` 有沒有被改到 |
| `drive` | 從操作台的「底盤」頁籤用按鍵開底盤：沒有 IMU、只開底盤、手臂一起開 | 方向與距離對不對，放開、頁面消失、另一個頁面按鍵時有沒有停，手臂有沒有動 |
| `faults` | 錄到一半弄壞一樣東西 | 那一筆有沒有寫明原因，修好後能不能繼續 |

要把演練的錄檔拿去試參數辨識時，`setup` 加 `--held-by fixture`：`real2sim.py identify --sim mujoco` 只認得
固定不動的螺栓，左手持栓的錄檔要用 Isaac Sim。假零件的接觸是簡化的，辨識出來的數字沒有意義，只能確認流程會通。

每個程式的輸出留在 `logs/rehearsal/controller/logs/rehearsal/` 與 `thor/logs/rehearsal/`。
假手臂、控制器與三支影片全擠在一台電腦上，四核心的機器約可跑到 90 Hz，偶爾會報頻率不足，這不是程式的錯。

## 自己動手玩一次

`setup` 之後開四個終端機：

```bash
cd logs/rehearsal/thor       && source ../env.sh && uv run scripts/real_robot.py
cd logs/rehearsal/thor       && source ../env.sh && uv run scripts/task_monitor.py cameras --serve
cd logs/rehearsal/controller && source ../env.sh && uv run scripts/task_monitor.py console
uv run scripts/rehearsal.py quest
```

第三個終端機會印出 console 的網址，之後和實驗室完全一樣。零件的手轉校正用
`uv run scripts/rehearsal.py hand threaded`（或 `touch`、`inserted`）讓假 OptiTrack 播放動作。

弄壞東西：

```bash
uv run scripts/rehearsal.py fault untracked nut   # 剛體被遮住
uv run scripts/rehearsal.py fault quest           # Quest 斷線
uv run scripts/rehearsal.py fault                 # 全部修好
```

其他可以弄壞的有 `unlisted`、`camera`、`robot`、`motor`、`jam`、`imu`；`weight right 0.5` 則是在右手掛重物，說明在 `lab.py` 的 `FAULTS`。

需要 Linux。沒有螢幕時先執行 `Xvfb :99 &` 並設 `DISPLAY=:99`。

## 演練時學到的事

- **每一筆開始前都先 `home` 再 `wbc start`。** 手肘會在操作中慢慢飄走，手腕彎著開始的那一筆，
  通常轉到一半就碰到 J6 的極限。
- **按 `home` 前兩手先分開 15 cm 以上。** `home` 讓每一軸直線走回去，不會閃避；
  兩手的零件還靠在一起時會在路上互相卡住，手臂就到不了，`wbc start` 也不會動作。
- **看到 `HOLD (default pose reached)` 才按 `wbc start`。** 太早按不會生效，那一筆錄到的手臂完全沒動。
- **推插時兩手可能抖。** 演練裡兩手互推時，左手會以每秒約 16 次抖動，零件擺 1 到 3 mm，
  OptiTrack 處理程式會把其中一部分影格當成離群值丟掉（所以錄檔提示 `tracked 91%` 之類）。
  照錄下的命令重播、不經過控制器時不會抖，所以是控制器與接觸力一起造成的；
  真的手臂摩擦比演練大，會不會抖要到現場才知道。抖起來就先鬆開、退回，推輕一點。
- **零件夾在指尖。** 指尖比 TCP 多出約 59 mm，零件夾得太裡面，右手指會先撞到左手。
- **一次轉不超過** $\pm 35^\circ$ **，每秒約** $20^\circ$ 。更快時手會落後命令太多。
- 兩手在底座座標約 $(0.33,\,-0.07,\,0.65)\ \mathrm{m}$ 會合時，手腕留的空間最多。

## 測試

```bash
uv run pytest modules/g7_openarm_rehearsal/tests
```
