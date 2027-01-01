# AI Cup 2019 News Stance Retrieval Technical Competition / AI Cup 2019 新聞立場檢索技術獎金賽

## Introduction / 簡介

AIDEA 2019 Ministry of Education Artificial Intelligence Competition - News Stance Retrieval Technical Competition ([Competition Webpage](https://aidea-web.tw/topic/b6abbf14-2d60-456c-8cbe-34fdfcd58967))  
The core focus encompasses Information Retrieval and Recommender System implementation.

AIDEA 2019教育部人工智慧競賽新聞立場檢索技術獎金賽（[競賽網頁連結](https://aidea-web.tw/topic/b6abbf14-2d60-456c-8cbe-34fdfcd58967)）  
主軸是包含資訊檢索、推薦系統實現。

The organizer's description is as follows / 主辦單位的描述如下：

> Develop a search engine to find news articles that are "related to controversial topics" and "align with specific stances." The competition website provides news from major domestic media via hyperlinks as the dataset. It also provides participating teams with queries containing "stances and controversial topics" (e.g., "Oppose tuition and miscellaneous fee hikes") along with partially labeled data (e.g., "relevant" and "irrelevant"). This helps teams apply "Information Retrieval" and "Machine Learning" techniques to train retrieval models, aiming to effectively identify news relevant to "Oppose tuition and miscellaneous fee hikes" and rank them in descending order of relevance.
>
> 開發一搜尋引擎，找出「與爭議性議題相關」且「符合特定立場」的新聞。本競賽網站以網頁連結（Hyperlink）方式，提供國內各大媒體新聞作為競賽用的資料；本網站亦提供參賽隊伍一些「包含立場和爭議性議題」的查詢題目（例如：「反對學雜費調漲」）以及部分標註資料（例如：「相關」與「不相關」），協助參賽隊伍應用「資訊檢索」及「機器學習」技術於檢索模型的訓練，期望所開發之搜尋引擎能有效找出與「反對學雜費調漲」的相關新聞，並依照相關程度由高至低排列。

Sample training data / 訓練資料範例如下：

| Query | News_Index | Relevance |
| ------------ | ------------ | ------------ |
| Support medical parole for former President Chen / 支持陳前總統保外就醫 | news_064209 | 2 |
| Approve curriculum guideline fine-tuning / 贊同課綱微調 | news_011362 | 1 |

## Approach / Machine Learning Modeling and Training
## 解題作法／機器學習建模與訓練

- Data Augmentation (The original training set contained only 4,743 records; the final training set was expanded to at least 522,810+ records): / 資料擴增（原來的訓練資料僅有4743筆，最後訓練資料可以達到至少522,810筆資料以上）：
  - Augmented training data through synonym and antonym substitution / 透過同義字、反義字代換增加訓練資料
  - Converted positive query-news pairs into negative pairs by substituting the news articles / 將某一query-news的正例資料，改news變成負例資料
- Handled data imbalance by converting class weights to sample weights / 透過class weight->sample weight處理資料不平衡的問題
- Used a Two-Tower Model to train and learn representations (4,338,438 total parameters): / 使用雙塔模型訓練學習 representation（全部有4,338,438 parameters）：
  - Transformer (tiny Albert, from [ckip-transformers](https://github.com/ckiplab/ckip-transformers))
  - Fully connected layers (L2 regularization) / fully connected layers(l2 regularization)
  - Dropout / dropout
  - Cosine similarity / cosine similarity
  - Classifier / classifier
  - Cumulative probability loss function, from [condor-tensorflow](https://garrettjenkinson.github.io/condor_tensorflow/) / 累積機率的 loss function, from [condor-tensorflow](https://garrettjenkinson.github.io/condor_tensorflow/)
- Learning rate schedule (warmup + cosine decay + restart) / 計畫學習率（warmup + cosine decay + restart）
- Reduce learning rate on plateau / 停滯時降低學習率
- Accelerated training speed using Google Colab TPU / Google Colab TPU增加訓練速度

## Approach / Past Attempts
## 解題作法／曾經嘗試

- Experimented with different pre-trained models, dropout rates, and the number of fully-connected layers and units / 前後嘗試不同的預訓練模型、dropout rate、fully-connected layer層數與units
- Tested freezing vs. unfreezing Transformer parameters (unfreezing and training from scratch yielded better performance) / 凍結不凍結transformer的參數（不凍結，train from scratch成效較佳）
- Attempted parallel training with multiple compute nodes on Azure (discovered the student tier is limited to a single T4 compute node) / 使用Azure多計算節點平行訓練（結果發現學生版最多只能用一個T4計算節點）

## Approach / System Implementation
## 解題作法／系統建置部分

Implemented a simple frontend and backend interface using Flask to connect with the machine learning model. Upon system startup, all news articles are converted into embeddings, and a cached index is built using the `faiss` library. The Flask Web Server then launches, providing a query form on the frontend where users can submit search text. After the user submits a query, the backend converts it into an embedding via the model and utilizes `faiss` to execute a two-stage retrieval and recommendation workflow:

以Flask實施簡單的前後端介面並介接機器學習模型。系統啟動時先將所有新聞資料轉換為embedding，將所有embedding透過faiss套件建立快取索引。接著Flask的Web Server開始運作，前端方面建立查詢表單，使用者可以送出查詢文字。使用者送出查詢文字後後端透過模型轉換為embedding，然後運用faiss實現檢索與推薦兩階段作業：

- Retrieval: Find news articles with the highest cosine similarity to the query using `faiss` / 透過faiss套件找尋與查詢比較cosine similarity最高的新聞
- Ranking: Feed the query and candidate news articles into the model to predict ranking scores / 最後把查詢和新聞文件送入模型預測排序分數

## Demo / 成果展示

[Video Link / 影片連結](https://youtu.be/gjCyIXt1WUs)
