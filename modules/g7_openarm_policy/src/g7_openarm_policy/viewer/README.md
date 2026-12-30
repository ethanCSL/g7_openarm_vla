# 看收集到的資料

在瀏覽器裡逐筆看操作台錄的試驗：影片、手和物件的軌跡、關節角、命令、馬達力矩，全部在同一條時間軸上。
畫面就是 [LeRobot 的資料集檢視器](https://github.com/huggingface/lerobot-dataset-visualizer)，
只是它在自己的電腦上執行，並且直接讀操作台的錄檔，不必先轉檔。

```bash
uv run scripts/dataset_viewer.py --open
```

在 repo 的根目錄執行。它讀 `logs/recordings` 和 `datasets`，也可以指定別的資料夾：

```bash
uv run scripts/dataset_viewer.py datasets/nut/train       # 一個轉好的資料集，或一個錄檔資料夾
```

- **第一次啟動**要連網下載網頁的原始碼並編譯，大約兩分鐘，之後不必連網。可以先跑一次 `--prepare` 準備好。
  需要 `git` 和 `ffmpeg`，其他的它自己準備，不會動到系統。
- **資料不會離開這台電腦**。網頁只能連到這支程式，連到別處的要求會被瀏覽器擋下。它只讀檔，不改任何錄檔。
- **錄製時也可以開著**，新的試驗在重新整理後出現。它以較低的優先權執行，但開很長的試驗仍然會用到 CPU，
  手臂在動的時候不建議使用。

## 在另一台電腦上看

錄檔在控制電腦上，想從自己的電腦看時，用 SSH 轉接，再在自己的瀏覽器開 <http://localhost:8770>：

```bash
ssh -L 8770:localhost:8770 使用者@控制電腦
uv run scripts/dataset_viewer.py                          # 在那個 SSH 視窗裡執行
```

`--host 0.0.0.0` 可以讓同一個網路上的電腦直接連進來，但沒有密碼，連得到的人都看得到資料。

## 頁面

**首頁**把試驗依任務分組。任務文字一樣的放在一起，所以同一個任務每次都要用同樣的文字。
「注意」欄列出操作台當時記下的問題和缺少的影片。「立體圖」打開操作台原本的 3D 重播。

點編號進入一筆試驗。上下方向鍵換試驗，空白鍵播放，在曲線上拖曳可以移動時間。

| 圖 | 內容 |
|---|---|
| `left_hand_mm`、`right_hand_mm` | 手（TCP）的位置：`from_joints` 由關節角算出，`target` 是 WBC 跟隨的目標，`optitrack` 是動捕量到的 |
| `hand_error_mm` | 動捕和關節角算出的手差多遠 |
| `<剛體>_mm`、`<剛體>_turn_deg` | 其他剛體的位置，以及從第一次看到之後繞 x、y、z 累積轉了多少，超過一圈會繼續往上加 |
| `left_joint_deg`、`right_joint_deg` | 關節角（`observation.state`）和命令（`action`） |
| `left_lag_deg`、`right_lag_deg` | 命令減去實際的關節角 |
| `left_torque_Nm`、`right_torque_Nm` | 馬達回報的力矩，沒有另外校正 |

位置都在機器人的基座座標系裡，單位是 mm。**曲線斷掉表示那段時間沒有收到資料**，不會用舊值補上。
動捕的手要有那次錄檔所用的校正檔才算得出來，沒有就不會出現。

進階分頁裡：

- **Statistics**：每一筆的長度和整個資料集的大小。
- **Frames**：同一台相機在每一筆的第一格或最後一格，適合檢查起始位置有沒有一致。
- **Action Insights**：動作的自相關、命令與實際關節角的時間差、每一筆的速度和彼此差多少。
- **Filtering**：找出太短、幾乎沒動或不平順的試驗並做記號，列出它們的名稱。這裡不會刪檔，要丟掉請到操作台的試驗清單。

後兩頁計算時，資料中斷的地方用前一個值補上，曲線頁則不補。Annotations 和 Doctor 兩個分頁需要外部伺服器，所以沒有列出。

## 限制

- 只用模擬產生的錄檔試過，還沒有讀過實驗室真正錄下的檔案。
- 影片照錄檔重新對時，和曲線最多差半格左右。中途斷掉的影片會停在最後一格，並且第一次開啟較慢，因為要重新編碼。
- 處理過的影片放在 `~/.cache/g7_openarm/dataset-viewer/videos`，兩週沒看就清掉。整個 `dataset-viewer`
  資料夾隨時可以刪，下次啟動會重新準備。
- LeRobot 自己的 3D Replay 用的是另一種 OpenArm 關節定義，套在 G7 上會是錯的，所以沒有開放。

## 程式

| 檔案 | 作用 |
|---|---|
| `trials.py` | 一筆錄檔變成 LeRobot 的一個 episode：曲線與影片 |
| `retime.py` | 不重新編碼，只改正影片裡每一格出現的時間 |
| `library.py` | 每個任務變成一個 LeRobot v2.1 資料集，內容在瀏覽器要的時候才產生 |
| `server.py`、`page.py` | 本機的網頁伺服器與首頁 |
| `site.py`、`lerobot_viewer.patch` | 下載固定版本的 LeRobot 檢視器，套上我們的修改後編譯 |

LeRobot 的檢視器採 Apache 2.0 授權，原始碼不在這個 repo 裡，`lerobot_viewer.patch` 是對它的修改。
要換新版時改 `site.py` 裡的 commit，確認 patch 還套得上，再跑一次 `--prepare`。
