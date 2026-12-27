# OpenArm 接觸資料處理：螺栓螺帽、插孔、接頭

把 OptiTrack 與手臂的錄檔，轉成接觸模型 $M_\theta$ 的訓練資料。輸入是每次試驗的原始錄檔，
輸出是接觸模式標註、訓練窗、real2sim 片段與每次試驗的評估紀錄。

- **錄檔只接收，不發送。** `record` 不會送出任何命令，所以不會讓手臂動作。
- **處理全程離線。** 不連手臂、不用 DDS、也不開 OptiTrack，在任何電腦都能跑。
- **OptiTrack 只用來產生標註。** 模型的輸入只有手臂自己的訊號，部署時不需要 OptiTrack。
- **不需要力感測器。** 卡阻改由「手落後命令多少」判斷，見[標註規則](#標註規則)。
- **插孔與接頭用同一套程式。** 換一個設定檔就好，見[插孔與接頭](#插孔與接頭)。
  本文其他地方以螺栓螺帽說明，插孔時把「螺栓」讀成不動的那一件、「螺帽」讀成插進去的那一件。
- **螺栓可以由左手夾持，也可以固定在治具上。** 兩種錄檔用同一套程式處理，
  見[左手持栓與治具固定](#左手持栓與治具固定)。

> 目前只用合成資料驗證過。下列門檻與準確度在第一批實機錄檔進來後都要重新確認，
> 見[目前結果](#目前結果)與[還沒做的事](#還沒做的事)。

## 先試一次

```bash
uv run scripts/contact_data.py demo --plots
```

這會產生 25 份合成錄檔（左手持栓與治具固定都有），走完每一步，再和已知的真值比對。結果在 `logs/contact/demo/`，
約需一分鐘。

## 錄檔

在控制電腦上執行，和 `scripts/optitrack.py` 一樣需要先啟動 OptiTrack 驅動程式。
螺栓與螺帽各貼一組剛體標記，在 Motive 命名為 `bolt` 與 `nut`，並把這兩個名稱加進驅動的
`rigid_bodies:`（見 [`g7_openarm_optitrack`](../g7_openarm_optitrack/README.md) 的 One-time setup），
沒有列在裡面的剛體不會送出。
名稱不同時改 [`contact_data.toml`](../../contact_data.toml) 的 `[record]`；
底座與兩個夾爪的名稱沿用 `config.toml` 的 `[optitrack]`。

```bash
NIC=enx7cc2c65314b0  # 控制電腦接機器人網路的網卡
uv run scripts/contact_data.py record threaded                        # 用手轉，不需要手臂
uv run scripts/contact_data.py record touch
G7_DDS_INTERFACE=$NIC uv run scripts/contact_data.py record free      # 批次 A
G7_DDS_INTERFACE=$NIC uv run scripts/contact_data.py record --batch C  # 螺栓固定在治具上
G7_DDS_INTERFACE=$NIC uv run scripts/contact_data.py record --batch D  # 左手夾著螺栓
```

按 Enter 開始，再按 Enter 結束，然後可以接著錄下一次。`d` 加 Enter 會把剛才那份移到
`discarded/`，`q` 加 Enter 離開。錄到一半按 Ctrl+C 也會存檔。

| 種類 | 內容 | 存到 |
|---|---|---|
| `trial`（預設） | 手臂組裝螺帽，五個剛體、手臂狀態與命令 | `logs/contact/raw/` |
| `free` | 手臂不接觸任何東西，自由運動 | `logs/contact/raw/` |
| `threaded`、`touch` | 用手轉螺帽，只錄螺栓與螺帽 | `logs/contact/calibration/` |
| `inserted`、`touch` | 插孔與接頭的校正，用手插，只錄兩個零件 | `logs/contact/calibration/` |
| `weight` | 手臂停住，夾爪掛已知重量，見[砝碼](#砝碼沒有力感測器時量力) | `logs/contact/calibration/` |

- 少了任何一個訊號，或 Motive 追蹤不到剛體時，不會開始錄，並說明缺了什麼。
- 每次存檔後立刻檢查掉格、遮擋、訊號中斷、命令被硬體拒絕，並估計 OptiTrack 延遲。
  有 `WARNING` 就當場重錄。
- `--bolt left` 或 `--bolt fixture` 記下螺栓由誰固定。沒寫時批次 C 是治具，其他是左手。
  存檔後會比對螺栓與左手的動作，和記錄不符就警告；左手持栓時也會印出螺栓在夾爪內移動了多少。
- `--note` 可以加備註， `--set 名稱=數值` 可以記下這次刻意設定的條件，例如 `--set tilt_deg=2`，可重複使用。
- 時間以控制電腦的時鐘為準。驅動程式在另一台電腦、時鐘不同時，會自動扣掉固定的時差。

**每次 `trial` 開頭請雙手分開，快速來回轉動手腕約 3 秒，再靜止 1 秒，然後才接近螺栓。**
前者用來估計 OptiTrack 延遲，後者是判斷「手落後命令」的基準。

## 處理實機錄檔

所有設定在 [`contact_data.toml`](../../contact_data.toml)，單位是 mm、deg、s。
螺栓先設為 M16，螺距 `pitch = 2.0` 是 M16 粗牙的標準值。換螺栓時改 `[thread]`。

### 1. 螺紋校正（用手轉，不需要手臂）

用上面的 `record` 錄兩段：

| 錄檔 | 怎麼錄 | 用途 |
|---|---|---|
| `threaded` | 螺帽先鎖到外側端面與螺栓端面**齊平**，靜止 1 秒以上，再往內轉 2 圈以上 | 兩者的軸線、導程、螺旋相位 |
| `touch` | 螺帽抵著螺栓端面，**反向**轉 2 圈以上，不要讓牙咬上 | 還沒咬合時螺帽最深能到哪裡 |

```bash
uv run scripts/contact_data.py calibrate \
    logs/contact/calibration/threaded-<時間>.npz --touch logs/contact/calibration/touch-<時間>.npz
```

程式會印出量到的導程。與設定相差超過 5% 時會警告，通常代表螺距設錯。
標記拆下重貼後必須重做。`nut_height` 請填實際螺帽的高度，它決定軸向位置的零點。

### 2. 自由運動（批次 A，建議做）

```bash
uv run scripts/contact_data.py free-motion logs/contact/raw/free-*.npz
```

用沒有接觸的錄檔擬合每軸的重力、常數、庫侖與黏滯摩擦，用在兩個地方：

- **力矩殘差。** 每個樣本多出 $r^\tau$ 作為模型輸入。沒有這一步時，輸入由 78 維變成 64 維。
- **扣掉摩擦造成的落後。** 關節摩擦也會讓手落後命令，兩手都在動時更明顯。扣掉以後，
  `windup` 比較接近真正被螺帽擋住的角度，卡阻的門檻可以從 $3^\circ$ 降到 $1.8^\circ$ 。
  這部分只用到命令與編碼器，不需要力矩回授。

在合成資料上，有沒有這一步，找到卡阻的能力差不多（見[目前結果](#目前結果)）。
實機的摩擦可能比較大，到時候再比較一次。

錄的時候**左右手的每一軸都要正反轉過**，有快有慢，也要有停頓。

### 3. 處理、抽查、切資料集

```bash
uv run scripts/contact_data.py process logs/contact/raw/*.npz --plots   # 每份錄檔約 0.5 秒
uv run scripts/contact_data.py dataset
```

手臂端的標記校正沿用 `scripts/optitrack.py static` 產生的 `logs/optitrack/calibration.json`。
**每次校正的資料會自動分開。** 錄檔當下使用的校正會複製到 `logs/calibrations/<編號>/`，
編號也寫進錄檔；處理時用的是錄檔自己的那一份，不是目前最新的那一份，
結果存到 `processed/<編號>/<trial>.npz`。所以重貼標記、重新校正以後，舊錄檔仍可隨時重新處理，
不必自己整理資料夾。要故意換一份校正時，才用 `--arms` 與 `--thread` 指定。
缺少這個檔案時仍能標註咬合，但無法判斷卡阻，也不會產生訓練窗。

`process` 每份錄檔印一行摘要，`doubtful` 是標註信心低於 0.8 的時間比例。
比例高的先看 `logs/contact/processed/plots/` 的圖。

處理螺紋以外的零件時，每個指令都要帶同一個設定檔，例如
`uv run scripts/contact_data.py --config contact_peg.toml process logs/recordings/*.npz`。

同一場次若有錄檔開頭忘了轉手腕，可先用 `delay` 求出延遲，再以 `--delay-ms` 指定。

## 砝碼：沒有力感測器時量力

沒有力感測器，力只能從兩個地方知道：手落後命令多少，以及馬達回報的力矩。掛上已知重量可以量出兩者可不可信。
手臂停在做任務的姿勢（`home` 之後不要 `wbc start`），用繩子把重物掛在夾爪上，每個重量錄 5 秒，
**第一筆與最後一筆不掛東西**：

```bash
G7_DDS_INTERFACE=$NIC uv run scripts/contact_data.py record weight --set arm=right --set kg=0
G7_DDS_INTERFACE=$NIC uv run scripts/contact_data.py record weight --set arm=right --set kg=0.5
uv run scripts/contact_data.py weights logs/contact/calibration/weight-*.npz --tilt <roll> <pitch>
```

重力是 $F = mg$ ，方向已知，所以沿著重力比較就好：

- **順應性** $C$ ：手多落後了 $\Delta x \approx C\,(F - F_0)$ ， $F_0$ 是被關節摩擦吃掉、手還沒動的那一段。
  有了它，卡阻時的落後量可以換算成牛頓。至少要掛兩種重量才分得開 $C$ 與 $F_0$ 。
- **手臂撐得住多少**：太重時控制器會讓命令跟著往下滑，那一筆不納入計算，但會印出是幾牛頓。
  這也是手臂最多能推多大力。建議從輕的開始：0.1、0.2、0.3、0.5 kg。
- **力矩的可信度**：用 $J^\top F = \tau - \tau_0$ 從馬達力矩反推力，與真正的重量相比。
  差超過 30% 時會警告，這時應以落後量為準，力矩只當模型的輸入。

換重量後手不會完全回到原位，印出的 `+-` 就是這個方法的解析度。

## 插孔與接頭

設定檔是 [`contact_peg.toml`](../../contact_peg.toml)（圓銷 `peg` 插進孔 `hole`）與
[`contact_connector.toml`](../../contact_connector.toml)（插頭 `plug` 插進插座 `socket`）。
換別的零件時複製一份來改，`include` 會帶入 `contact_data.toml` 的其他設定。
一定要量的只有兩個數字：

| 設定 | 怎麼量 |
|---|---|
| `depth` | 從插入口的端面到插到底，用游標卡尺量 |
| `origin_to_face` | 插入件在 Motive 的原點到它前端面，沿著軸向的距離 |

**校正**同樣用手做，不需要手臂：

| 錄檔 | 怎麼錄 | 用途 |
|---|---|---|
| `inserted` | 先插到底，靜止 1 秒以上；再拉到快要出來、插回底，重複三次。圓銷另外來回轉一轉 | 兩者的軸線、插到底的位置、接頭的方向 |
| `touch` | 前端面平貼在孔旁邊的端面上滑動，不要插進去 | 確認 `depth`，也就是端面的高度 |

```bash
uv run scripts/contact_data.py --config contact_peg.toml record inserted
uv run scripts/contact_data.py --config contact_peg.toml record touch
uv run scripts/contact_data.py --config contact_peg.toml calibrate \
    logs/contact/calibration/inserted-<時間>.npz --touch logs/contact/calibration/touch-<時間>.npz
```

模式沿用同樣的四種，意義換成：

| 模式 | 插孔與接頭的判斷依據 |
|---|---|
| `no_contact` 未接觸 | 還沒到達端面 |
| `face` 端面接觸 | 前端面停在孔口的高度，可能在上面滑動找孔 |
| `engaged` 咬合 | 前端面已經低於孔口，在孔裡 |
| `jammed` 卡阻 | 在孔裡或孔口停住，而手沿軸向落後命令超過門檻 |

卡阻看的是 `press`，不是 `windup`，因為插入是直線運動。門檻 `jam_mm` 是每隻手 10 mm：
手臂很軟，兩手各落後約 10 mm 時，推力才到能算「用力推」的程度。
旗標 `spinning` 在這裡表示在端面上滑動找孔，`cross_thread` 表示卡住時是歪的，另外多一個
`seated`（已經插到底）。試驗結果是 `success`、`incomplete`、`never_inserted`、`jam`、
`stuck_to_pad`、`dropped` 與 `bolt_dropped`。

以合成錄檔評分，圓銷與接頭各 26 份，試驗結果全部判對；卡阻的召回率約 96%，精確率 84% 到 89%，
多半是開始的時刻差零點幾秒。和螺栓一樣，這只說明程式照設計運作。

## 座標與物理量

螺栓軸座標系 $C$ 的原點在螺栓端面中心， $z$ 軸指向螺栓內部，也就是螺帽前進的方向。

| 符號 | 意義 | 單位 |
|---|---|---|
| $s$ | 螺帽前端面超過螺栓端面的深度 | mm |
| $\theta$ | 螺帽繞螺栓軸的累積轉角 | rad |
| $\ell$ | 導程，等於螺距乘以頭數 | mm |

右旋螺紋咬合時，深度與轉角同步增加：

```math
\Delta s = \frac{\ell}{2\pi}\,\Delta\theta ,\qquad
e_{\mathrm{lead}} = \Delta s - \frac{\ell}{2\pi}\,\Delta\theta
```

## 處理步驟

1. **同步。** 以手臂的時鐘為準。比較正運動學與 OptiTrack 看到的夾爪轉動，求出固定延遲，
   再把所有訊號放到 100 Hz 的共同時間軸。這一步不需要先做校正。
2. **清理。** 丟掉全零、重複、跳動與標記互換的影格。0.1 秒以內的缺口直接內插。
   0.5 秒以內的缺口，只有在相連的剛體一直看得到、而且兩者沒有相對移動時才補。
   其餘保持無效，不會進入訓練窗。
3. **螺栓軸座標。** 算出 $s$ 、 $\theta$ 、側向偏移與傾斜，螺栓在左夾爪內移動了多少，
   以及左手（或治具）被推開的位移。
4. **標註。** 接觸模式、旗標、事件與試驗結果。
5. **投影。** 咬合時把 $s$ 移到螺旋線上（容許軸向間隙），讓短時間的進給量更準。
   原始量測保留在 `*_raw` 欄位。
6. **切分。** 以整次試驗為單位分成訓練、驗證、測試，每種結果平均分配，避免同一次試驗
   同時出現在訓練與測試。
7. **切窗。** 歷史 0.5 秒，預測 0.1 秒，每 0.05 秒一窗。

## 標註規則

每個時刻先算出四種模式各自的證據，再用 Viterbi 找出最合理的順序。
不可能的轉換會被排除，例如沒碰到螺栓就直接咬合。

| 模式 | 判斷依據 |
|---|---|
| `no_contact` 未接觸 | 還沒到達接觸深度 |
| `face` 端面接觸 | 停在接觸深度範圍內，轉動時不前進 |
| `engaged` 咬合 | 轉動時依導程前進，且落在校正出的螺旋線上 |
| `jammed` 卡阻 | 螺帽幾乎不動，但手的旋轉落後命令超過門檻 |

卡阻的門檻是 $1.8^\circ$ （沒有自由運動資料時是 $3^\circ$ ）。螺帽或螺栓正在夾爪內打滑時降為
$1.2^\circ$ ，因為橡膠指墊常在手落後很多之前就先滑掉。

旗標可以和模式同時成立：

| 旗標 | 意義 |
|---|---|
| `slip_turn`、`slip_axial` | 螺帽在右夾爪內轉動、沿軸滑動 |
| `bolt_turn`、`bolt_slide`、`bolt_tilt` | 螺栓在左夾爪內轉動、沿軸滑動、傾斜 |
| `cross_thread` | 交叉牙，傾斜超過 $2.5^\circ$ 且曾經卡住 |
| `spinning` | 在端面上空轉 |

試驗結果：`success`、`incomplete`、`never_engaged`、`cross_thread`、`jam`、`stuck_to_pad`、
`dropped`（螺帽掉落）、`bolt_dropped`（螺栓離開左夾爪 20 mm 以上）。
`success` 要求淨轉 1 圈以上、換手後仍繼續前進，且結束時螺帽還在螺紋上、螺栓還在左手（或治具）裡。

### 左手持栓與治具固定

$s$ 、 $\theta$ 與接觸模式只看螺帽相對螺栓的位姿，所以螺栓跟著左手移動、
或兩手同時反向轉，都不影響咬合的判斷。兩種做法不同的地方：

| | 左手持栓 | 治具固定 |
|---|---|---|
| 手落後命令 `press`、`windup` | 右手減左手 | 只看右手 |
| `yield` | 左手偏離自己命令的位移 | 治具偏離原位的位移 |
| `bolt_moved`（接觸前的位置為零） | 螺栓在左夾爪內的位移 | 螺栓相對原位的位移 |
| 螺栓打滑與掉落 | 會標註 | 不適用 |
| 螺栓被遮擋時的參考 | 左夾爪 | 底座 |

錄檔寫錯時，程式會依螺栓是否跟著左手移動自動改正，並在摘要中警告。

螺栓在左手打滑不算一種接觸模式，因為螺帽與螺栓之間的關係沒有變，但它會讓右手白轉。
左手夾六角頭的平面通常比夾圓桿不容易打滑。

### 與 12/13 草案不同的地方

**導程檢查不用固定的 100 ms 窗。** M16 粗牙以 $60^\circ/\mathrm{s}$ 旋轉時，100 ms 的進給只有

```math
\Delta s = 2.0 \times \frac{60}{360} \times 0.1 \approx 0.033\ \mathrm{mm}
```

這比 OptiTrack 的雜訊小，也比螺紋本身的軸向間隙（6H/6g 最大約 $0.24\ \mathrm{mm}$ ）小。
程式改為在每個時刻選用「夠長的最短窗」，M16 大約要轉四分之一圈。
100 ms 只保留為模型的預測長度。

合成資料上，正向旋轉時區分咬合與空轉的平衡準確率（隨機猜是 50%）：

| 方法 | 平衡準確率 |
|---|---:|
| 100 ms 的 $e_{\mathrm{lead}}$ ，原始量測 | 54% |
| 100 ms 的 $e_{\mathrm{lead}}$ ，先平滑 | 57% |
| 自動加長的窗（只計轉角足夠的樣本，占 68%） | 89% |
| 最終標註（全部樣本，另外參考螺旋線的位置與前後順序） | 98% |

**沒有力感測器，改看手落後命令多少。** 手臂以低剛性的 MIT 模式運作，受到阻力時實際角度會落後
命令。程式把命令角與實際角各做一次正運動學再相減，得到軸向落後 `press` 與旋轉落後 `windup`。
兩者用同一個模型，所以零點與連桿誤差大多會抵消。有自由運動資料時再扣掉關節摩擦。
`press` 受摩擦影響大，只當作弱證據；`windup` 才是判斷卡阻的主要依據。

控制器不會讓命令無限超前：關節誤差超過 $0.05\ \mathrm{rad}$ （約 $2.9^\circ$ ）後，參考角會開始往回收
（`reference_generator.py`）。因此 `windup` 大約到 $10^\circ$ 就不再增加，
卡阻的門檻要明顯小於這個值。調整過 `natural_frequency` 或參考角的限制後，請重新確認。

**馬達力矩預設不參與標註。** 力矩本來就是模型的輸入，拿它做標註會讓模型學到自己的輸入，
而且達妙馬達的回授可能不準。確實需要時把 `signals.use_torque` 設為 `true`。

## 原始錄檔格式

每次試驗一個 `.npz`，單位為 m、rad、Nm、s，各訊號保留自己的取樣率與時間戳。

| 欄位 | 形狀 | 內容 |
|---|---|---|
| `meta` | 字串 | JSON：`trial`、`session`、`batch`、`bolt_held_by`（`left` 或 `fixture`）、備註 |
| `mocap_<body>_t`、`_pose` | (N,)、(N, 7) | `x y z qw qx qy qz` |
| `mocap_<body>_error` | (N,) | 平均標記誤差，可省略 |
| `state_t`、`state_q`、`_dq`、`_tau` | (M,)、(M, 14) | `rt/lowstate`，順序 L1～L7、R1～R7 |
| `state_grip`、`_grip_dq`、`_grip_tau` | (M, 2) | 左、右夾爪，開度 0～1 |
| `cmd_t`、`cmd_q`、`_dq`、`_tau`、`_kp`、`_kd` | (K,)、(K, 14) | `rt/lowcmd` |
| `cmd_grip` | (K, 2) | 夾爪命令 |

`<body>` 為 `base`、`left`、`right`、`bolt`、`nut`。螺紋校正的錄檔只需要後兩個。
`meta` 的 `calibration` 是錄檔當時的校正編號，見 `logs/calibrations/`。
兩邊的時間戳必須相差在 0.1 秒以內（`sync.max_lag`）， `record` 會處理好這件事。
`extra_*` 是 `record` 另外保留、目前沒有用到的訊號：硬體的循環計數與狀態、IMU 姿態、影格到達時間，
以及 WBC 實際跟隨的手部目標（`extra_target_*`）、policy 修正前的目標（`extra_policy_*`）與底盤里程計
（`extra_odom_*`）。這三項有送出才會有；訓練 VLA 時要學的動作就是 `extra_target_*`。

## 輸出

| 檔案 | 內容 |
|---|---|
| `processed/<校正編號>/<trial>.npz` | 共同時間軸上的所有訊號、標註與原始量測 |
| `dataset/contact/{train,val,test}.npz` | 模型輸入、目標與每個窗的結尾位置 |
| `dataset/real2sim.npz` | 0.5 秒片段：起始狀態、MIT 命令、實際軌跡 |
| `dataset/trials.jsonl` | 每次試驗一行：結果、階段、事件、品質 |
| `dataset/meta.json` | 欄位名稱、正規化參數（只用訓練集算）、切分、設定 |

讀取訓練窗：

```python
from g7_openarm_contact.windows import ContactWindows

train = ContactWindows("logs/contact/dataset/contact/train.npz", history=50)
batch = train.batch([0, 1, 2])
batch["x"]  # (3, 50, 78) 模型輸入，尚未正規化
batch["mode"]  # (3,) 0 未接觸、1 端面、2 咬合、3 卡阻
batch["pose_ahead"]  # (3, 10, 6) 未來 0.1 秒的位姿變化
batch["feed"]  # (3,) 未來 0.1 秒的進給 [mm]
batch["bolt_ahead"]  # (3, 6) 未來 0.1 秒螺栓在左夾爪（或治具）內的位移
batch["bolt_in_hand"]  # (3,) True：左手持栓，False：治具固定
```

78 維輸入為 14 軸的 $q$ 、 $\dot q$ 、 $\tau$ 、 $r^\tau$ 、 $q_{\mathrm{cmd}}$ ，
加上兩個夾爪的開度、速度、力矩與命令。左手持栓與治具固定的試驗可以放在同一個資料集，
訓練時用 `bolt_in_hand` 區分或篩選。

`real2sim.npz` 另有 `bolt_in_left` 與 `nut_in_right`，是螺栓與螺帽在各自手中的位姿。
模擬重設時請用這兩個欄位把零件放進手裡，不要直接用 `bolt_pose`，
否則實機運動學的誤差會讓零件和模擬的手對不上。治具固定的片段沒有 `bolt_in_left`，填 NaN。

`processed/<trial>.npz` 的 `cmd_age` 是每個樣本當下，最近一筆命令已經送出多久 [s]。
命令的時刻不會剛好落在 100 Hz 的時間軸上，重播時用它還原命令送達的時間。
重播與參數辨識見 [`g7_openarm_real2sim`](../g7_openarm_real2sim/README.md)。

## 目前結果

以 176 份沒有參與調整的合成錄檔評分，都有自由運動資料。左手持栓 144 份：12 種情境、4 組隨機場景，
左手各做靜止、移動（ $\pm 20\ \mathrm{mm}$ 、 $\pm 4^\circ$ ）、與右手反向旋轉三種動作。
治具固定 32 份：8 種情境、4 組隨機場景。
**這些數字只說明程式照設計運作，不代表實機的準確度。**

| 模式 | 左手持栓：召回率 | 精確率 | 治具固定：召回率 | 精確率 |
|---|---:|---:|---:|---:|
| 未接觸 | 99.3% | 100.0% | 99.3% | 99.9% |
| 端面接觸 | 95.9% | 98.5% | 97.2% | 97.4% |
| 咬合 | 99.5% | 98.9% | 99.8% | 98.9% |
| 卡阻 | 97.1% | 88.3% | 91.0% | 96.1% |

| 項目 | 左手持栓 | 治具固定 |
|---|---:|---:|
| 試驗結果判對 | 144 / 144 | 32 / 32 |
| 牙頭落下，找到的次數（都沒有誤報） | 162 / 162 | 39 / 40 |
| 螺帽在右夾爪內打滑的時間，找到的比例 | 93% | 87% |
| 螺栓在左夾爪內打滑的時間，找到的比例 | 75% | 不適用 |

- 左手靜止、移動或反向旋轉，三組的召回率相差不到 0.3 個百分點。
- 螺栓打滑漏掉的時間，多半是螺栓正從左手掉下去的時候。只看沒有掉落的試驗，找到 87%。
- 延遲誤差在 0.8 ms 以內。
- 100 ms 進給量的均方根誤差，由量測的 0.13 mm 降到投影後的 0.023 mm。

拿掉自由運動資料，在會卡阻、打滑與正常鎖入的 44 份錄檔上再比較一次，試驗結果仍全部判對：

| 卡阻 | 左手持栓：召回率 | 精確率 | 治具固定：召回率 | 精確率 |
|---|---:|---:|---:|---:|
| 有自由運動資料 | 97.0% | 89.8% | 91.0% | 96.1% |
| 沒有自由運動資料 | 96.3% | 93.7% | 89.8% | 98.9% |

錄檔程式另外用八份試驗測試（左手持栓六份、治具固定兩份）：即時從 DDS 播放、錄下再處理，
試驗結果都和直接讀檔相同，至少 99.9% 的時刻標註一致。還沒有接過真正的手臂或 OptiTrack。

合成資料包含雜訊、緩慢漂移、遮擋、錯誤影格、關節零點誤差與摩擦，但接觸模型是簡化的，
雜訊大小也是估計值。已知的弱點：

- 大約每 7 份試驗有一段 0.1 到 0.6 秒的卡阻是誤報，多半在真正卡住之前，其餘在零件打滑時。
  螺栓在左手打滑時，螺帽相對螺栓也不動，看起來和卡阻一樣，只能靠手落後的角度分辨。
  統計卡阻次數時，請以試驗結果 `outcome` 為準，不要直接數片段。
- 咬合開始的時刻通常會早標，最多約 0.5 秒。
- 治具固定時，卡阻的開始最多可能晚 0.6 秒標出。左手持栓時誤差在 0.25 秒以內。
  卡阻結束的時刻幾乎沒有誤差。
- 標註信心偏高，不能直接當成機率使用。

## 還沒做的事

- **上實機前的確認。** `record` 要先在控制電腦上實際接一次，確認五個剛體與兩個訊號都收得到。
- **VLA 示範資料。** 需要相機畫面，由操作台錄製，再用 [`g7_openarm_policy`](../g7_openarm_policy/README.md) 轉檔。
- **標記點層級的檢查。** 驅動程式只提供剛體位姿，因此離群檢查在位姿層級進行。
- **以 SDF 排除穿透。** 目前只限制在螺旋線、軸向間隙與接觸深度內。

## 測試

```bash
uv run pytest modules/g7_openarm_contact/tests
```
