# MiA — My Ideal Assistant
**Genesis · v0.0.1** | 狀態：研發起始，尚未訓練

MiA 是以創作意圖為核心的多模態 AI 研究專案，目標是自主運行、零付費 API 依賴，逐步研究統一的文字、圖像、影片、音訊模型。

目前包含可測試的核心規格、評估案例，以及一個可選 PyTorch 的統一 token 主幹架構實驗。**不是已訓練模型，不能生成有意義的文字或影片。** 不會透過付費 API 或假裝產出來替代能力。

## 開始
需要 Python 3.10+。基本檢查只使用標準函式庫：
```sh
python -m unittest discover -s tests -v
python -m mia
```

實驗模型（需自行取得相容的 PyTorch 安裝；不包含權重）：
```sh
python -m pip install torch
python -m unittest discover -s tests -v
```
PyTorch 官方安裝資訊：https://pytorch.org/get-started/locally/

## 文件
- [核心規格](docs/specification.md)
- [模型設計](docs/architecture.md)
- [開發路線](ROADMAP.md)
- [評估案例](benchmarks/seed_cases.json)

## 授權
程式碼預定使用 Apache-2.0；模型權重與資料集需個別確認上游授權。尚無發布的權重。請在公開前確認授權與署名。
