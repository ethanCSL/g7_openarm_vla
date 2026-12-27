# OpenArm real2sim：重播錄檔，找出接觸參數

把 `g7_openarm_contact` 處理好的錄檔切成短窗，在模擬裡從同一個姿態開始、送同一串 MIT 命令，
比較模擬與錄檔差多少，再用 CMA-ES 找出讓差距最小的摩擦、剛度、間隙等參數。
參數調到最好仍然對不上的接觸力，再用一個小網路補上，見[神經殘差](#神經殘差補上參數描述不了的接觸力)。

- **不連手臂。** 只讀錄檔，不用 DDS，也不開 OptiTrack。
- **任務寫在設定檔裡。** 物件模型、怎麼配合、比較哪些誤差、找哪些參數都在 `real2sim/*.toml`。
  程式裡沒有寫死螺帽，見[換成別的任務](#換成別的任務)。
- **兩個模擬器，同一個介面。** Isaac Sim 用真正的接觸面；MuJoCo 把接合處寫成公式，只用 CPU，
  適合快速試驗。
- **附演練工具。** 先在模擬裡藏一組已知參數、產生「假真機」錄檔，看程式找不找得回來。

> 目前只用模擬產生的錄檔驗證過。真機錄檔進來後，雜訊尺度與可辨識性都要重新確認。

## 先試一次

不需要 GPU，約五分鐘：

```bash
uv run scripts/real2sim.py rehearse logs/real2sim/demo --sim mujoco --trials 10 \
    --set thread_friction=0.21 pad_friction=0.85 grip_force=18 wrist_friction=1.5
uv run scripts/real2sim.py record logs/real2sim/demo
uv run scripts/real2sim.py check logs/real2sim/demo/trials
uv run scripts/real2sim.py identify logs/real2sim/demo/trials --sim mujoco \
    --truth logs/real2sim/demo/truth.json --out logs/real2sim/demo/found
```

`--sim mujoco` 也需要 Isaac 用的 URDF（`robot.toml` 的 `urdf`），用 `--assets` 指定放它的資料夾，
預設是 `~/g7_openarm_isaac`。

| 指令 | 做什麼 | 需要模擬器 |
|---|---|---|
| `rehearse` | 用已知參數演練，存下真實狀態與 `truth.json` | 是 |
| `record` | 加上 OptiTrack 雜訊、遮擋、延遲與時間抖動，轉成處理後的錄檔 | 否 |
| `check` | 列出每份錄檔能重播幾個短窗 | 否 |
| `replay` | 用指定的參數重播，印出誤差 | 是 |
| `identify` | 找參數，寫出 `report.md`、`result.json` 與兩張圖 | 是 |
| `learn` | 參數固定，訓練神經殘差，寫出 `residual.npz` | 是 |
| `judge` | 在沒看過的錄檔上驗收殘差，寫出 `verdict.md`、`verdict.json` 與圖 | 是 |

用 Isaac Sim 時改用它的 Python 執行 `rehearse`、`replay`、`identify`、`learn`、`judge`，
並加上 `--sim isaac`。
`record` 需要 `g7_openarm_contact`，在一般的 `uv` 環境執行。

## 用在真機錄檔

```bash
uv run scripts/contact_data.py process          # 先用接觸資料模組處理
uv run scripts/real2sim.py check logs/contact/processed
python scripts/real2sim.py identify logs/contact/processed --sim isaac --envs 1024
```

先做三件事：

1. **量一次標記座標系的軸向偏移 `mark_offset`。** 螺紋校正只決定螺帽與螺栓彼此的相對位置，
   兩個座標系沿著軸線放在零件的哪裡，校正看不出來。沒有修正時，螺帽在手裡的深度會差十幾毫米，
   模擬裡的手指可能直接撞到螺栓。量法：夾住螺帽，用游標卡尺量 TCP 到螺帽前端面的距離，
   減掉 `real2sim.py check` 印出的錄檔深度（碰到螺栓之前，螺帽在手裡的 $s$），填入：

   ```toml
   [parts.nut]
   mark_offset = 0.0178   # m，零件前端面比標記座標系原點超前多少
   ```

   每次重貼標記都要重量。錄檔的 `info` 有 `mark_offset_mm` 時，以錄檔為準。
2. **確認螺距。** `coupling.lead` 與 `pitch` 暫定 2 mm。
3. **看咬合的角度。** `m16_nut.toml` 的 `[mujoco] meets` 是螺帽往前轉到幾度會咬上，$-45°$ 是用零件模型在 Isaac Sim 裡量的。
   真的零件如果差很多，照錄檔改這個數字，否則模擬會在錯的時刻咬上。

**一次校正的錄檔放一個資料夾。** 螺紋起點在標記座標系的哪個角度，每次重貼標記或重新校正都會變，
程式依資料夾各算一次。`contact_data.py process` 會自動依校正分開存成 `processed/<校正編號>/`，
把 `logs/contact/processed` 交給這裡就好，裡面的資料夾會各自讀取。`check`、`learn`、`judge` 可以一次給好幾個資料夾；同一個資料夾裡有錄檔對不上時會警告。

處理後的錄檔如果沒有 `cmd_age`（舊版接觸資料模組），命令送出的時間會有最多一個取樣週期的誤差，
重新執行一次 `process` 即可。

## 方法

### 短窗重播

整段開環重播會很快發散，所以切成 0.5 秒的短窗，每窗獨立重設。短窗開始前先跑 0.1 秒，
讓接觸力建立起來，這段不計誤差。放置時依序做三件事：

1. 用右手的關節角算出 TCP，再用錄到的「零件在手中的位姿」放零件，讓墊片貼合零件的平面。
2. 固定件依兩個零件的相對位姿放置。
3. 已咬合時，把轉角調到最近的螺旋線上（$s-\frac{\ell}{2\pi}\theta=\varphi$），避免量測誤差變成干涉。

移動過的量會記下來，比較時再換回錄檔的座標，不會被算成誤差。被遮擋的樣本不參與比較。

### 誤差

每一組誤差有自己的雜訊 $\sigma_w$ 與整窗不變的偏差 $\sigma_b$。一個短窗、一個通道有 $n$ 個差值 $r_k$：

$$
\chi^2=\sum_k\frac{(r_k-\bar r)^2}{\sigma_w^2}+\frac{\bar r^2}{\sigma_b^2+\sigma_w^2/n}
$$

公釐與角度各自除以自己的雜訊，不直接相加。每窗取平均後再用
$c\ln(1+\chi^2/c)$（$c=10$）壓低離群的短窗，最後對各組與各窗平均。**誤差約為 1 代表只剩量測雜訊。**

| 組 | 比較什麼 |
|---|---|
| `position`、`rotation` | 移動件相對固定件的位姿 |
| `slide`、`slip` | 移動件在手中的滑動與轉動 |
| `joints` | 右手七個關節角 |

### 搜尋與可信度

- CMA-ES 在單位方塊裡搜尋；正值的參數取對數。
- `--searches 3` 會做三次搜尋，每次用不同的錄檔。三次答案的差異會算進信賴區間，
  因為模型描述不了的誤差在同一份錄檔裡都一樣，只有換錄檔才看得出來。
- 每次搜尋只留下資訊量最大的短窗（對 $\log\det F$ 貪婪挑選），$F$ 是資訊矩陣。
- 找完後用 $F$ 算每個參數的標準差與兩兩相關係數。標準差太大標為「資料定不出來」，
  相關係數超過 0.9 列為「分不開」，並給出能確定的乘積。
- 沒參與搜尋的錄檔（`--held-out`，預設 2 份）用來驗收。

## 神經殘差：補上參數描述不了的接觸力

辨識只能調整模型裡有的參數。螺紋受損、灰塵、局部毛邊、接頭的卡扣，不管參數怎麼調都做不出來。
`learn` 把參數固定住，訓練一個小網路補上缺的力；`judge` 檢查它是不是真的有用。

```bash
uv run scripts/real2sim.py learn logs/real2sim/demo/trials --sim mujoco \
    --found logs/real2sim/demo/found --out logs/real2sim/demo/residual
uv run scripts/real2sim.py judge logs/real2sim/demo/trials --sim mujoco \
    --found logs/real2sim/demo/found --residual logs/real2sim/demo/residual/residual.npz \
    --refit 96 --out logs/real2sim/demo/verdict
```

`identify` 要用 `--held-out` 留下至少四份錄檔：三份用來挑選訓練到第幾輪（`--check`），
其餘只用來驗收。挑選用的錄檔愈多愈穩，演練時留六份。
之後另外錄的檔也可以一起交給 `judge`，全部算在驗收裡。

### 網路給的是什麼

每個控制週期（100 Hz）網路看一次兩個零件的相對位姿、相對速度、手臂命令超前多少、零件在手裡滑了多少，
然後給兩種力，全部作用在兩個零件之間，移動件受力、固定件受大小相同方向相反的力：

$$
\underbrace{F_i=g(d)\,\bar F_i\tanh u_i}_{\text{推力}}\qquad
\underbrace{b_j=g(d)\,\bar b_j\max(\tanh u_j,0)}_{\text{煞車}}
$$

- **推力**可以推向任何方向，例如卡扣把接頭吸進去。
- **煞車**是額外的乾摩擦上限。網路只決定大小，方向與「靜止時剛好抵住」由模擬器處理，
  所以煞車只會消耗能量，不會自己推動零件。
- **距離閘** $g(d)$ 在兩件可能接觸時是 1，離開 `near` 公釐後**剛好是 0**。
  不論網路說什麼，分開的零件都不受影響。
- 每一項都有上限 $\bar F_i$、$\bar b_j$，寫在設定檔的 `[residual]`。

分成兩種是必要的：只用推力去模仿摩擦，方向必須跟著速度變號，在 100 Hz 下會讓螺帽抖動，
靜止時又會把它推走。演練時就算給出大小正確的力矩，誤差也比不加還大。

### 怎麼訓練

不靠隨機試誤，直接問模擬器「多出一點力，軌跡會變多少」。每一輪做三件事：

1. **量。** 兩件會接近的每個短窗，先照目前的網路重播一次，再對每個方向、每 0.15 秒各多推一點、
   各重播一次，得到誤差對出力的變化 $J_w$。
2. **訓練。** 網路輸出改變 $d_w$ 之後的誤差不必再重播就算得出來，可以直接用梯度訓練：

   $$
   \min_\theta\ \sum_w\sum_g\frac{w_g}{W_g}\,\rho\!\left(\frac{\lVert e_{wg}+J_{wg}\,d_w(\theta)\rVert^2}{n_{wg}}\right)
   +\lambda\,\overline{(F/\bar F)^2},\qquad \rho(x)=10\ln(1+x/10)
   $$

   $e_{wg}$ 是和辨識時相同的正規化差值。最後一項讓網路在沒有幫助的地方不出力。
   每輪輸出最多改變 `far`，再遠就超出剛才量的範圍。
3. **挑選。** 用沒拿來訓練的錄檔（`--check`）重播一次，留下最好的一輪。

起點是「每個時刻都一樣大的煞車」。它只有一個數字，直接試幾個大小就找得到，存成 `steady.npz`。
網路沒有比它好，就不值得用。網路看不到追蹤誤差，否則它學會的是照抄錄檔。

原本用 PPO。演練時它一直沒有比固定大小的煞車好，因為探索要用的雜訊和要找的力一樣大，
而每次重播只換到一個好或不好的分數。

一輪要重播「短窗數 ×（方向數 × 4 + 1）」次。螺帽七個方向、429 個短窗約 12,000 次，
六核心的 MuJoCo 約 100 秒。方向愈少愈快。

### 怎麼判斷有沒有用

`judge` 在沒看過的錄檔上比較初始模擬、只做辨識、固定大小的煞車、神經殘差，並檢查三件事：

1. **自由空間**：距離閘關著時殘差是不是 0，整窗沒有接近的重播是不是和不加時一樣。
2. **是不是只在補參數的偏差**：殘差造成的改變裡，有多少比例調整參數也做得到；
   以及用更多短窗把參數再找一次（`--refit`），能不能一樣好。
3. **演練時**可以用 `--truth`、`--beyond` 和藏起來的力直接比較。

演練時用 `rehearse --beyond` 藏一個參數描述不了的效應：

```bash
uv run scripts/real2sim.py rehearse logs/real2sim/demo --sim mujoco --trials 20 \
    --beyond drag=0.08 spot=0.12 at=40 width=25 slow=0.5 below=10 full=1
```

`drag` 是與負載無關的阻力，`spot` 是 `at` 附近的緊點，`slow` 是低速時多出的摩擦，
`snap` 是卡扣。單位見 [`unmodelled.py`](src/g7_openarm_real2sim/unmodelled.py)。

### 換成別的任務

在設定檔加上 `[residual]`，程式不用改：

```toml
[residual]
channels = ["s"]        # 推力的方向：s x y [N]、tilt_x tilt_y turn [N·m]，沿固定件的配合軸
limit = [15.0]
brakes = ["s"]          # 煞車：s（沿軸，插入類）或 turn（繞軸，螺紋類）
brake_limit = [20.0]
touch = 0.0             # mm，兩件最早可能接觸的深度
near = 0.5              # mm，在那之前多遠開始淡入
beside = 3.0            # mm，偏離軸線多遠以內才算在前方
```

只開需要的方向。插孔開了側向以後，銷子剛碰到孔口時容易被還在學的網路推偏；螺帽六個方向都開沒有這個問題。
不確定時兩種都試，用 `judge` 比較。

### Isaac Sim 裡的煞車

MuJoCo 的煞車直接加在接合自由度的乾摩擦上。Isaac Sim 的接合是網格接觸，沒有這個自由度，
所以煞車是兩件之間的一根「剛毛」：很硬的彈簧加阻尼，力到達上限就滑動。螺帽很輕，
這麼硬的彈簧會讓它在一個時間步內來回彈跳，所以 `[residual]` 有 `turn` 煞車時，
會把移動件（和被夾住的固定件）的慣量加大；加大的量相對手臂仍可忽略。

## 任務設定檔

| 區段 | 內容 |
|---|---|
| `[task]` | 移動件、固定件、哪隻手拿移動件 |
| `[parts.*]` | USD 模型、配合點與方向、夾持平面數 `fold`、夾到時的手指位置、`mark_offset` |
| `[coupling]` | `helix`（螺紋）、`keyed`（只有一個方向插得進去）、`free`（轉動無關） |
| `[fields]` | 錄檔裡各訊號的欄位名稱 |
| `[windows]` | 短窗長度、暖身、間隔、至少要追蹤到的比例 |
| `[residuals.*]` | 比較哪些通道、雜訊與偏差；`apart` 是兩件分開時放大的倍數 |
| `[[parameter]]` | 要找的參數、範圍、初值；`fixed = true` 固定不找，`prior` 是事先量到的準確度 |
| `[residual]` | 神經殘差能出哪些力、上限與距離閘；沒有這段就不能用 `learn` |
| `[mujoco]` | 只給 MuJoCo 用的接合公式 |
| `[[motions.*]]` | 演練時的動作 |

`include = "別的檔案"` 會沿用那份設定，只寫不同的部分。左手持栓就是這樣寫的：
[`real2sim/m16_nut_left.toml`](../../real2sim/m16_nut_left.toml) 多了左手的墊片摩擦與夾持力。
左手夾的是六角頭，它和螺紋起點的相對角度每支螺栓不同；程式會報差幾度，依此修正螺栓模型即可。
左手持栓目前只用規劃軌跡試跑過，還沒有做過完整辨識。

參數種類：

| `kind` | 意義 |
|---|---|
| `friction` | `between` 兩者之間的摩擦係數 |
| `stiffness` | 墊片與零件之間的接觸剛度 [N/m] |
| `clearance` | 每一側多出來的間隙 [mm]，加在模型本身的間隙上 |
| `grip_force` | 夾持力 [N] |
| `joint_friction` | 關節摩擦相對系統辨識結果的倍數 |
| `delay` | 命令晚多久生效 [s] |

PhysX 把兩個材質的摩擦係數**取平均**。程式會換算，設定檔與結果裡的都是「兩個面之間」的係數。

### 換成別的任務

以圓銷插孔為例，見 [`real2sim/peg_in_hole.toml`](../../real2sim/peg_in_hole.toml)：

1. 準備兩個零件的 USD。圓銷與孔可以直接產生：
   `python -m g7_openarm_real2sim.isaac.parts OUT --diameter 16 --play 0.1 --length 60 --depth 25`
2. 複製一份設定檔，改 `[task]`、`[parts.*]`、`[coupling]`。插孔用 `free`，接頭用 `keyed`。
3. 在 `[fields]` 填錄檔的欄位名稱。沒有接觸模式標註時，用 `coupling.mated_depth` 判斷是否已插入。
4. 用 `rehearse`、`record`、`identify` 演練一次，確認要找的參數在這個任務裡看得出來。

程式不用改。需要的錄檔欄位是：`t`、`valid`、移動件與固定件的位姿、移動件在手中的位姿、
`state_q/dq/grip`、`cmd_q/dq/tau/kp/kd/grip`、`cmd_age`、`info`。

## 哪些參數容易分不開

- **墊片摩擦與夾持力。** 打滑只看得到兩者的乘積 $\mu F$。用夾爪馬達力矩換算夾持力，
  在 `grip_force` 填 `prior = 0.1`（約 $\pm10\%$），墊片摩擦就能由乘積推出來。
- **螺紋摩擦與手腕摩擦。** 螺紋的力矩
  $T=F\left(\frac{\mu r_m}{\cos\alpha}\pm\frac{\ell}{2\pi}\right)$ 在 $F=30$ N 時只有約 0.05 N·m，
  而 J5 的摩擦約 0.2 N·m，所以它是最不準的一個。演練時中間值落在 0.11 到 0.22（真值 0.21），
  $\pm2\sigma$ 區間寬到 0.05 至 0.4。請用整個區間，不要只用中間值。
- **螺紋間隙。** 要在咬合後沿軸向來回推拉。

演練的 `probe` 動作就是依這幾點設計的：咬合後沿軸向推拉、側向加力、來回小角度轉。
它讓墊片摩擦準好幾倍。只錄一般的組裝動作時，請先看報告裡的「資料定不出來」。

## 模擬器的限制

- **PhysX 的有效摩擦比設定值高約 0.02 到 0.03**，原因還沒查明。Isaac Sim 找到的 `thread_friction`
  是「填進這個模擬會對」的值，不是材料的摩擦係數。
- **重播要疊在同一個位置。** `sim.spacing = 0`：離原點幾十公尺時單精度只剩幾微米，
  同一組參數重播兩次會得到不同結果。各環境之間不會互相碰撞。
- **MuJoCo 的接合處是公式**，不算咬入與交叉牙，也只支援固定件不動。左手持栓請用 Isaac Sim。
- **MuJoCo 的預設值不適合這麼輕的零件**，所以有兩處自己設定，改模型時要保留：
  接合自由度的乾摩擦用 `solimpfriction`（預設值會讓摩擦變成阻尼，最多只有約 0.08 N·m），
  墊片接觸用 `solreffriction`（預設值會讓夾住的零件在手擺動時每秒滑約 6 mm）。
- **倒角只在 `[mujoco] touch` 公釐內導引**；再往旁邊是平面對平面，超過 `face` 就碰不到。

## 測試

```bash
uv run pytest modules/g7_openarm_real2sim
```
