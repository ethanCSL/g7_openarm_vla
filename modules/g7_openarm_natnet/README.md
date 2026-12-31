# g7_openarm_natnet

直接從 Motive 讀剛體，發布到 `rt/mocap`。`g7-natnet` 和 `scripts/mocap_viewer.py` 會用到，設定在
`config.toml` 的 `[natnet]`。操作台、收資料、校正和手臂控制走 ROS 2 驅動，不需要這個模組，
也不需要下面的 SDK。

## 放入 NatNet SDK

這個模組要用 OptiTrack 的 NatNet SDK。它受 OptiTrack 自己的授權條款限制，所以不放在這個倉庫裡，
每個人要自己下載：

1. 到 OptiTrack 的[開發工具下載頁](https://optitrack.com/support/downloads/developer-tools.html)
   下載 NatNet SDK 並解壓縮。說明見
   [NatNet SDK 文件](https://docs.optitrack.com/developer-tools/natnet-sdk)。
2. 在 `Samples` 的 Python 範例（PythonClient）裡找到這幾個檔案：`NatNetClient.py`、`MoCapData.py`、
   `DataDescriptions.py`（`PythonSample.py` 是範例，可以不放）。
3. 複製到 `modules/g7_openarm_natnet/src/g7_openarm_natnet/sdk/`，和裡面的 `__init__.py` 放在一起。

不用重新安裝。`.gitignore` 已經排除這些檔案，`git pull` 不會動到它們，也不會被 commit；
`git clean -x` 會把它們刪掉。

這個模組是用檔頭標著 © 2025 的版本寫的。其他版本的函式可能不同，連不上時先比對版本。
少了檔案時，`g7-natnet` 會說要放到哪裡，和 SDK 對照的那項測試會略過。
