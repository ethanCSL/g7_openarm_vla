# OpenArm 監控

這個模組有兩個獨立的工具：

- `scripts/task_monitor.py`：雙臂操作台，用瀏覽器開。以下說明的都是它。
- `g7-monitor`（`monitor_node.py`）：終端機上的 topic 頻率表，也負責把操作者的按鍵回覆給控制程式。

操作台把收資料要開的程式、錄製按鍵、三台相機、OptiTrack 剛體和手臂訊號放在同一頁，錄製流程照 LeRobot。
它不綁定任何任務，插孔、接頭、鎖螺帽或其他任務都用同一頁：任務名稱自己填，
OptiTrack 驅動送出的剛體會自動出現，操作台不必改設定。
任務做得如何（例如接頭有沒有插到底）不在這裡判斷，留給各任務離線處理。

> 目前只用合成資料、假機器人與假影像驗證過，還沒有接過真的手臂、OptiTrack 與相機。

> [!CAUTION]
> 頁面可以啟動會讓手臂動的程式。**頁面和它的「停住」按鍵都不是安全裝置**，瀏覽器或網路會中斷，
> 請隨時能按到獨立的急停開關。

## 不接機器人先試用

最簡單的是直接打開匯出的 HTML 檔，不需要 Python，Windows 也可以。程式、相機和錄製都是模擬的，
每個按鍵都能按：

```bash
uv run scripts/task_monitor.py demo --out demo.html       # 五種合成試驗，放進一個 HTML 檔
uv run scripts/task_monitor.py demo knocked --open        # 用真正的伺服器播放一種，只能看
```

五種是 `together` 雙手一起動、`hidden` 物件被遮住 3 秒、`knocked` 右夾爪的標記被撞歪、
`blocked` 手臂被擋住、`free` 雙手自由運動。

## 需要開哪些終端機

| 程式 | 在哪裡 | 以前 | 用操作台 |
|---|---|---|---|
| Motive | Motive 電腦 | 手動開 | 手動開 |
| `real_robot.py` 手臂硬體 | Thor | 一個終端機 | 一個終端機。填好 `[robot] ssh` 後改由頁面開 |
| OptiTrack 驅動 | 控制電腦 | 一個終端機，先 `source` 兩個檔案 | 頁面 |
| `real_vr.py` 或 `real.py` 手臂控制 | 控制電腦 | 一個終端機 | 頁面 |
| 錄檔 | 控制電腦 | 一個終端機 | 自動開 |
| 三台相機 | 控制電腦 | 沒有 | 頁面 |
| `task_monitor.py` | 控制電腦 | 一個終端機 | **唯一要開的終端機** |

## 到場先檢查

`scripts/lab_check.py` 只看不動：檢查設定、網路、相機、磁碟與校正，不對的地方會寫要怎麼修。
要改的檔案只有一個例外，`bodies --add` 會把缺少的剛體寫進 OptiTrack 驅動的參數檔，並留一份 `.yaml.before`。

```bash
uv run scripts/lab_check.py thor            # 在 Thor 上，什麼都還沒開
uv run scripts/lab_check.py                 # 在控制電腦上，什麼都還沒開
uv run scripts/lab_check.py bodies --add    # 驅動沒有列出需要的剛體時
uv run scripts/lab_check.py live            # Thor、OptiTrack 驅動、Quest 都開了以後
```

零件不是 `bolt` 與 `nut` 時，後面加 `--parts hole peg` 這樣的名稱，不動的那一件在前。
`version` 與 `config.toml` 後面的代碼，兩台電腦要一樣。
`live` 會數每個訊號的頻率，也會比較 OptiTrack 與關節角算出的手，相差超過 5 mm 代表標記被碰過或零點變了。

## 校正

貼在底座或夾爪上的標記動過、重建過 Motive 剛體，或 `lab_check.py live` 說相差超過 5 mm 時，就要重新校正。
在 `console` 頁面左上角的「校正」頁籤做，不必再開三個終端機：

1. 清空桌面和手臂周圍，兩手不要夾東西。姿勢清單 [`optitrack_poses.toml`](../../optitrack_poses.toml)
   沒有考慮桌子。急停開關放在手邊。
2. 在剛體表確認底座和兩個夾爪都追蹤得到。標記整片移位可以直接校正；同一個剛體裡標記之間的距離變了，
   要先在 Motive 用原本的名稱重建剛體。
3. 按「開始校正」兩次。沒有開的 OptiTrack 驅動和手臂控制會自動啟動，然後手臂回到初始姿勢，
   再一個一個走完姿勢。每到一個，等手臂和標記停穩 1 秒才擷取。
4. 走完會自動計算並停在結果。**按「採用」之前，什麼都沒有改。**

| 姿勢 | 時間 | 能知道什麼 |
|---|---|---|
| 12 個 | 約 2 分鐘 | 標記在哪裡 |
| 28 個 | 約 4 分鐘 | 標記在哪裡，以及關節零點有沒有偏 |

**標記的位置和關節零點是兩件事**，結果也分開列，各有自己的按鍵：

- **只有標記動過**：按「採用」。新的校正寫進這台電腦的 `logs/optitrack/calibration.json`，頁面立刻改用它，
  原本的留在同一個資料夾的 `<時間>-replaced.calib.json`。關節零點、`config.toml` 和 Thor 都不用改。
- **關節零點也有偏**：只有 28 個姿勢都支持、而且改了之後留一驗證的誤差明顯變小，頁面才會這樣說。
  按「修改關節零點」會改這台電腦的 `config.toml`（留一份 `config.toml.before`），並給一行在 Thor 上貼的指令。
  兩台都改好、手臂控制和 `real_robot.py` 都重新啟動之後，**要再校正一次**，因為原本算標記時用的是舊零點。
  手臂因重力下垂、連桿長度的誤差，看起來也會像零點有偏。只想把移位的標記校正回來時，按「只採用標記位置」。
  那行指令會先檢查 Thor 的舊數字，和這台不同就不改，並顯示 `NOT CHANGED`。

手臂被擋住、訊號中斷，或連續三個姿勢看不到標記時，手臂會停住並寫出原因，處理好按「繼續」，會從同一個姿勢接著做。
單獨一個姿勢看不到標記就跳過。隨時可以按「暫停」（或 `P`、`H`）與「停止」；停止時已經擷取 8 個以上，就用現有的計算。
校正時不能收資料，也不能送其他手臂指令，只有「停住」一直有效。

每次的擷取都存成 `logs/optitrack/<時間>-static.csv`，和 `optitrack.py static` 錄的一樣，可以用 `optitrack.py solve`
重算。原理和正負號見 [`g7_openarm_optitrack`](../g7_openarm_optitrack/README.md)。

## 用鍵盤控制底盤

「底盤」頁籤只控制底盤，**手臂不會跟著動**。`config.toml` 不用改，維持 `arm-only` 就好。

1. Xsens IMU 的 USB 接在 Thor 上，沒有它底盤不會啟動。`lab_check.py thor` 的 `driving the base` 會說有沒有看到。
2. 在 Thor 停掉 `real_robot.py`，改用底盤模式啟動。頁籤上有可以複製的指令：

   ```bash
   uv run scripts/real_robot.py --base-only
   ```

   填好 `[robot] ssh` 時，改在「程式」的手臂硬體選「只開底盤」。
   這時手臂的馬達收不到任何命令，**會維持停掉之前的最後一個姿勢**。先讓手臂停在不會撞到東西的姿勢。
   馬達如果本來就沒有上電，手臂是垂著的。
3. 清空輪子周圍，急停開關拿在手上，按「開始控制底盤」兩次，等大約十幾秒。
4. 按住按鍵才會動，可以同時按好幾個。也可以用滑鼠或手指按住畫面上的按鍵。

| 按鍵 | 作用 |
|---|---|
| `W`、`S` | 前進、後退 |
| `A`、`D` | 往左、往右平移 |
| `Q`、`E` | 左轉、右轉 |
| 空白鍵 | 全部放開 |
| `H` 或 `Esc` | 停住，按「繼續」才會再動 |

| 速度 | 平移 | 旋轉 |
|---|---|---|
| 慢 | $0.05\ \mathrm{m/s}$ | $0.2\ \mathrm{rad/s}$ （約 $11^\circ/\mathrm{s}$ ） |
| 快 | $0.1\ \mathrm{m/s}$ | $0.4\ \mathrm{rad/s}$ （約 $23^\circ/\mathrm{s}$ ） |

「快」就是用 Quest 搖桿推到底的速度。斜著走不會比直走快。

**放開就停**，底盤會照控制器的減速度滑行一小段。切到別的視窗、換頁籤、關掉頁面、網路中斷也一樣會停，
因為頁面每 0.1 秒要重新說一次按著哪些鍵，超過 0.3 秒沒有說就當作放開。演練裡放開後 0.3 到 0.4 秒停下，
頁面突然消失時約 0.6 秒。超過 10 秒沒有頁面在控制，底盤會停住，要按「繼續」。
同時只有一個頁面能控制，其他開著的頁面只能看，但是每一頁的「停住」都有效。

控制底盤時不能收資料，也不能校正。用完按「結束」，再到 Thor 改回原本的指令。
Thor 用 `wbc` 啟動時這個頁籤也能用，差別是手臂由控制器維持姿勢，跟著底盤走。

沒有頁面時，在控制電腦執行
`G7_CONTROL_MODE=base-only uv run scripts/control_base.py --remote-hardware`，
選好 `keyboard` 之後用 `wbc start` 與 `drive w`。

## 收資料

第一次使用前，先檢查 [`console.toml`](../../console.toml) 的 OptiTrack 驅動路徑，
以及 [`cameras.yaml`](../../cameras.yaml) 裡每台相機的 USB 孔（見下面的「相機」）。底座與兩個夾爪在 Motive 的名稱
設在 `config.toml` 的 `[optitrack]`，其他剛體在操作台不用設定。
兩台電腦接機器人網路的網路卡寫在 [`network.yaml`](../../network.yaml)，指令前面不必再打 `G7_DDS_INTERFACE`。

**每個物件的剛體都要先寫進 OptiTrack 驅動的設定**，驅動只送出列在裡面的剛體。
在控制電腦的 `mocap_optitrack_driver/config/mocap_optitrack_driver_params.yaml` 加上名稱
（和 Motive 的 Assets 完全相同），再 `colcon build` 並重新啟動驅動：

```yaml
rigid_bodies:
  1:
    name: "openarm_left"
  2:
    name: "openarm_right"
  3:
    name: "base_link"
  4:
    name: "bolt"   # 這次任務的物件，一個一項
  5:
    name: "nut"
```

```bash
uv run scripts/task_monitor.py console --open
```

1. 在「程式」依序啟動 OptiTrack、相機、手臂控制。手臂控制啟動後先停住，
   按「開始跟隨」才會跟著 VR 或滑鼠。會讓手臂動的按鍵要按兩次，第二次才會送出。
   點程式名稱會顯示它的輸出，以及改在終端機執行時的指令。
2. 填好任務、次數、每次最長秒數、重設場景秒數與備註。用過的任務會出現在建議清單。任務會和每一筆
   一起存，之後可以當成 VLA 資料集的語言指令。
3. 在剛體表確認這次要用的剛體都是綠燈。用不到的取消「必要」，它看不到時就不會警告，也不會擋住錄製。
   每個任務各自記住自己的勾選，換任務時自動切換，新任務先沿用上一個任務的。
   不論有沒有勾，每個剛體都會錄下來。然後按「開始收資料」。
4. **每一筆開始前**，兩手先帶著零件分開 15 cm 以上，按「回初始姿勢」，等手臂狀態從 `POSE` 變成 `HOLD`，
   再按「開始跟隨」。手肘會在操作中慢慢飄走，不回去的話，做到一半手腕會碰到極限；
   零件靠在一起就按，兩手會在路上互相卡住。用 Quest 時，手把的扳機要先扣到想要的開合程度，
   手會從現在的位置開始跟，不會跳到手把的位置。
5. 錄完會自動存檔並檢查。重設場景的倒數結束後，自動錄下一次。

想讓檔案能估計 OptiTrack 的延遲，開頭快速來回轉兩手手腕 3 秒。沒有轉也能錄，只是檢查結果不會列出延遲。

| 按鍵 | 作用 |
|---|---|
| `→` 或 `N` | 錄製中：結束這次。重設場景時：立刻開始下一次 |
| `←` 或 `R` | 錄製中：丟掉這次並重錄。錄完後：丟掉剛才那筆並重錄 |
| `Esc` 或 `Q` | 結束整輪。正在錄的這次會保留 |
| `P` | 暫停或繼續倒數。錄製中按下時，這次錄完才暫停，檔案不會有空洞 |
| `H` | 手臂停住（送出 `hold`） |

前三個和 LeRobot 相同。手臂訊號或必要的剛體缺了 3 秒以上，就不會開始錄，畫面會列出缺哪些並暫停。

### 存在哪裡

| 檔案 | 內容 |
|---|---|
| `logs/recordings/<試驗>.npz` | 手臂狀態、手臂命令與每個剛體的原始訊號，任務、備註與必要的剛體在 `meta` |
| `logs/recordings/video/<試驗>/<相機>.mp4` | H.264 影片 |
| `logs/recordings/video/<試驗>/<相機>.csv` | 每一格的到達時間 `arrived_s` 與相機自己的時間 `taken_s`，都是控制電腦的時鐘，用來和 `.npz` 對齊。`clock_ahead_s` 是接相機那台電腦的時鐘快多少，前兩欄已經扣掉 |
| `logs/recordings/console/trials.json` | 每一筆的任務、秒數、警告與是否保留 |
| `logs/recordings/console/tasks.json` | 用過的任務，以及各任務不需要的剛體 |
| `logs/recordings/console/<試驗>.json.gz` | 在頁面回放用的紀錄 |
| `logs/console/<程式>-<時間>.log` | 頁面啟動的程式的輸出 |

試驗的名稱是任務加上時間，沒有填任務就用 `trial`。
丟掉的試驗移到同一層的 `discarded/`，不會刪除，在「試驗」清單按「救回」就會移回來。

`.npz` 的格式和 [`g7_openarm_contact`](../g7_openarm_contact/README.md) 相同，用
`recording.load(path, every_body=True)` 讀取。鎖螺帽的試驗只要剛體取名為 `bolt` 與 `nut`，
就能直接交給 `contact_data.py process`。那個模組的校正檔仍然用 `contact_data.py record` 錄。

不開頁面也能錄，按 Enter 開始與結束：

```bash
uv run scripts/task_monitor.py record --task "倒水"
```

### 相機

最多三台：`head`、`left_wrist`、`right_wrist`。頭部可以是 D435i 或 ZED 2，腕部用 D435i，只錄彩色影像。
ZED 2 錄校正後的左眼。一台斷線不影響其他相機，也不會中止錄製，它會每隔幾秒自動重連。

**哪台相機在哪裡，寫在 [`cameras.yaml`](../../cameras.yaml)。** 先查現在接了哪些，兩台電腦都可以執行：

```console
$ uv run scripts/task_monitor.py cameras --list
port  camera  serial        USB  place
4-1   D435I   349622071134  3.2  head
left_wrist: no port and no serial in cameras.yaml, not used
right_wrist: no port and no serial in cameras.yaml, not used
```

再把 `port`（或 `serial`）填到對應的位置。分不出哪台是哪台時，先隨便填，看頁面上的畫面再對調。
改**接著相機那台電腦**上的檔案，存檔後幾秒內就換過去，不必重開程式；錄到一半不會換。

- 只填 `port`：那個孔插哪一台就用哪一台，換相機不用改。
- 填了 `serial`：只認那一台，插到別的孔也找得到，頁面會提醒孔位不一樣。
- 兩個都空著：這個位置沒有相機，錄製時不會警告。
- `compression`：影片壓縮的程度，數字越大檔案越小。預設 $27$ 時，D435i 夜景實測約 $5\ \mathrm{Mbit/s}$，
  估計三台錄 30 秒共 $60\ \mathrm{MB}$，複製約 13 秒。$30$ 以上看得出細紋變糊。
- `rotate`：相機倒著裝就填 $180$，畫面順時針轉這麼多度才顯示和存檔，也可以填 $90$ 或 $270$。
  HoMMI 也用轉正的畫面，深度和相機參數會一起轉。頭部的 D435i 是倒著裝的，預設就是 $180$。
- 要用 USB 3 的孔和線。掉到 USB 2 時頁面會說，同一個實體孔在 USB 2 會是另一個名稱（例如 `2-1` 變成 `1-2`）。

HoMMI 也照這個檔案開相機。一台相機同時只能給一個程式用，跑 HoMMI 或 policy 之前先在頁面停掉相機程式，
Thor 上的那一個可以留著，沒有操作台連著時它不會佔用相機。

#### 相機接在 Thor 上

`cameras.yaml` 的 `address` 填 Thor 的 IP。在 Thor 開一個終端機，開著就好：

```bash
uv run scripts/task_monitor.py cameras
```

再到頁面啟動相機。填好 `console.toml` 的 `[robot] ssh` 時，頁面會自己到 Thor 上啟動它，不必開終端機。

- **影片在 Thor 上壓縮並存檔**，用顯示卡（GStreamer 的 `nvh264enc`），錄製時不經過網線。
  那時網線上只有小預覽圖，實測一台 $2.3\ \mathrm{Mbit/s}$，三台約 $7\ \mathrm{Mbit/s}$。原始畫面一台就要
  $640 \times 480 \times 24 \times 30 \approx 221\ \mathrm{Mbit/s}$，超過實驗室現在 $100\ \mathrm{Mbit/s}$ 的網線。
- **錄完才複製到控制電腦**，存在上面表格的位置，最快 $40\ \mathrm{Mbit/s}$，而且排在手臂訊號後面。
  錄製中會停下來，錄完從中斷的地方繼續，每個檔案都比對過 SHA-256。「程式」的相機那一行會顯示還剩幾筆、多少 MB。
- 關掉操作台時還沒複製完也沒關係，下次啟動相機會繼續。也可以手動執行
  `uv run scripts/task_monitor.py cameras --fetch`。
- Thor 上的原檔會留著，在 `logs/recordings/video/`，空間不夠時自己刪。資料夾裡有 `copied` 的才是複製過的。
- **時間以控制電腦的時鐘為準**，和手臂、mocap 相同。控制電腦每 0.25 秒問一次 Thor 的時間，取來回最快的那次，
  誤差不超過來回時間的一半（實測來回約 $0.5\ \mathrm{ms}$）。任何一台對時跳了一下，下一次詢問就會跟上。
- 網路斷 15 秒以上，Thor 會把那一段影片存完並關掉相機。接回來之後，那一筆不會重錄。
- 同時只能有一個操作台用這些相機。連接埠是 TCP 8766，只在 `address` 那張網路卡上開放，沒有加密。

### 從頁面啟動 Thor 上的程式

`console.toml` 的 `[robot] ssh` 填上 Thor 的帳號與位址後，頁面就能啟動和停止 `real_robot.py`。
前提是從控制電腦 `ssh` 過去不用密碼，而且它在 Thor 上執行 `sudo` 也不用密碼。Thor 上的相機程式也會用它啟動。
ssh 斷線或操作台關掉時，`real_robot.py` 會繼續執行並維持手臂姿勢。

### 誰可以操作

終端機印出的網址帶有一把每次都不同的金鑰，用它開啟的瀏覽器才能操作，其他人只能看。
頁面只能從固定的清單選程式與選項，不能執行任意指令。要用另一台電腦或平板操作，二選一：

```bash
ssh -L 8765:localhost:8765 <控制電腦>                              # 較安全，再開印出的網址
uv run scripts/task_monitor.py console --host 0.0.0.0   # 用控制電腦的 IP 開
```

頁面沒有加密，第二種請只在實驗室網路使用。

按 `Ctrl+C` 結束操作台時，它啟動的程式會依序關掉：錄到一半的試驗先存檔，手臂控制先停住再結束。
在別的終端機開的程式會顯示「在別的終端機」，操作台不會動它們。

## 只看不操作

`live` 只接收訊號，不發布任何東西，頁面也沒有能影響機器人的按鍵。單元測試會在兩個 DDS 網域上檢查。

```bash
uv run scripts/task_monitor.py live --open
uv run scripts/task_monitor.py replay logs/recordings/<試驗>.npz --open
uv run scripts/task_monitor.py export logs/recordings/*.npz --out today.html
```

- 網域、底座與夾爪的剛體名稱沿用 `config.toml` 的 `[optitrack]`。其他剛體是從 OptiTrack 網域上
  `rt/<topic_prefix>/` 底下有哪些 topic 找到的，用 Motive 裡的名稱顯示。
- 夾爪標記校正讀 `logs/optitrack/calibration.json`。沒有它就不能比對 mocap 與關節角，畫面會說明。
- 監控和錄檔是不同的程式，錄檔狀態經由 `logs/recordings/recorder.json` 傳遞。

## 畫面內容

| 區塊 | 內容 |
|---|---|
| 最上方 | 需要注意的事，嚴重的排前面。看舊試驗時，現在的手臂出問題也會顯示 |
| 收資料、校正、底盤、程式 | 見上文。只有 `console` 有 |
| 四個數字 | 追蹤到幾個剛體、mocap 與關節角相差多少、誤差最大的關節 $q_{\mathrm{cmd}} - q$ 、力矩最大的關節與最靠近極限的關節 |
| 立體圖 | 由關節角算出的手臂，和 OptiTrack 看到的每個剛體畫在一起，彩色細線是物件最近 5 秒的軌跡。拖曳旋轉，滾輪縮放，也可以跟著選到的剛體 |
| Mocap 剛體 | 每個剛體的頻率、最近 7 秒追蹤到的比例、以底座為原點的位置 $x$ 、 $y$ 、 $z$ （mm）、是否必要。點一列就選到它 |
| 曲線 | 共用同一條時間軸，可選關節誤差、mocap 與關節角、剛體位置、剛體速度、馬達力矩、關節角度、夾爪開度，最下面是每個訊號是否中斷。點一下，所有區塊都停在那個時刻 |
| 關節 | 每軸角度 $q$ 與它在極限內的位置、追蹤誤差 $q_{\mathrm{cmd}} - q$ 、夾爪開度 |
| 相機 | 三台的即時畫面。回放時播放該次試驗的影片 |
| 試驗、事件 | 點一筆試驗會回放，點一個事件會跳到那個時刻 |

「mocap 與關節角」是 OptiTrack 看到的 TCP 和關節角算出的 TCP 之間的距離。它包含校正誤差、
手臂模型誤差與 OptiTrack 的延遲，所以手動得快時會變大。手臂靜止時仍然偏大，標記多半移位了，
到「校正」頁籤重做一次。

「剛體速度」由相鄰兩個取樣（每秒 20 次）的位置算出，用來找標記跳動：手沒有快速移動卻出現尖峰，
通常是標記被遮住或 Motive 認錯標記。

### 調整版面

每個區塊都能換位置和大小，旁邊的區塊會自動讓位，不會重疊，也不會留下空洞：

- **換位置**：拖區塊最上面那一行。放在另一個區塊的邊緣，會排在它那一側；放在中間，兩個區塊互換；
  放在整個視窗的邊緣，會自成一欄或一列。放開之前，白框會顯示它會在哪裡。
- **改大小**：拖兩個區塊之間的空隙。拖空隙的交叉點可以同時改寬和高。
- 拖到一半按 `Esc` 會取消，不會影響正在錄的試驗。

版面記在瀏覽器裡，下次開啟時沿用，每台電腦各自記住。右上角的「還原版面」會回到原來的樣子。
視窗寬度不到 900 px 時（例如手機），區塊改成由上往下排，不能拖動。

### 什麼時候會示警

| 示警 | 條件 | 來源 |
|---|---|---|
| 訊號中斷 | 手臂狀態、手臂命令或必要的剛體連續 3 次更新（0.6 秒）沒有可用的資料，包括 Motive 追蹤不到 | `task/monitor.py` |
| mocap 與關節角不符 | 左手或右手連續 1 秒相差超過 `off_mm`，預設 $30\ \mathrm{mm}$ | `console.toml` 的 `[mocap]` |
| 關節落後命令 | 追蹤誤差連續 1 秒超過 $0.05\ \mathrm{rad}$ （約 $2.9^\circ$ ），控制器從這裡開始把參考角往回收 | `reference_generator.py` |
| 接近極限 | 離控制器的關節極限不到 $3^\circ$ | `reference_generator.py` 的極限 |
| 硬體保持或馬達失聯 | `rt/lowstate` 的狀態旗標 | `hardware_link.py` |

## 為什麼不直接用 Rerun

2026 年 12 月評估過 Rerun 0.47。它很適合看資料：時間游標、立體圖與影片都是現成的。但是要加上
「開始錄製、啟動程式」這類按鍵，需要用 Rust 另外編一個檢視器，或使用官方仍標示為實驗性的網頁元件。
安裝後大約 800 MB。LeRobot 也只用 Rerun 顯示，錄製是用鍵盤控制。
所以操作台沿用自己的網頁，不增加任何套件，只參考 Rerun 的看法：一條時間軸帶動所有區塊。

## 修改頁面

頁面在 `task/page/`，沒有使用任何前端套件，改完重新整理瀏覽器就會生效。

| 檔案 | 內容 |
|---|---|
| `core.js` | 用語、示警與事件的文字、一次試驗的資料 |
| `robot.js`、`scene.js`、`curves.js` | 四個數字、剛體表與關節、立體圖、曲線 |
| `console.js` | 收資料、程式、相機、試驗清單 |
| `calibrate.js` | 校正 |
| `drive.js` | 底盤 |
| `layout.js` | 區塊的位置與大小。預設版面是 `USUAL`，各區塊的最小寬高是 `PANELS` |
| `app.js` | 資料從哪裡來、目前顯示哪個時刻 |
| `demo.js` | 只放進試用檔，模擬機器人與程式 |

數學式是由 LaTeX 預先排版的 SVG，放在 `index.html` 開頭的 `<symbol>`，原始 LaTeX 在 `data-tex`。
這樣不必連網也能正確顯示。要增加式子時，用 MathJax 3 的 `tex2svg` 產生新的 `<symbol>`
（`data-size` 依序是寬、高與基線位移，單位 `ex`），再以 `<x-math name="名稱">` 使用。

## 還沒做的事

- 接上真的手臂、OptiTrack、D435i 與 ZED 2 各確認一次，包括從頁面啟動 Thor 上的程式。
- 校正只用假手臂和假標記走過，第一次在實機上做時請站在急停開關旁邊。
- 底盤只用假輪子和假 IMU 走過。第一次先把輪子架空，確認六個方向都對，再放到地上用慢速試。
- 用第一批實機錄檔重新確認示警門檻，尤其是 `off_mm`：之前量到的雙手誤差約 $2\ \mathrm{cm}$ ，離預設值不遠。

把 `.npz` 與影片轉成 LeRobot 資料集：見 [`g7_openarm_policy`](../g7_openarm_policy/README.md)。
