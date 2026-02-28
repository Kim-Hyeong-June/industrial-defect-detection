<!-- ![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![Status](https://img.shields.io/badge/Project-Completed-success) -->

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![ComputerVision](https://img.shields.io/badge/Task-ComputerVision-orange)
![XAI](https://img.shields.io/badge/XAI-GradCAM-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

# 🧠 Industrial Surface Defect Detection System

> Deep Learning 기반 제조 공정 불량 탐지 및 **Explainable AI 시스템**

---

## 📌 Project Overview

본 프로젝트는 제조 환경에서 발생하는 **표면 결함(Surface Defect)** 을  
자동으로 탐지하기 위한 **Industrial Anomaly Detection System** 구축을 목표로 합니다.

정상 데이터만을 이용하여 모델을 학습하고,  
이상 여부를 판단하며 Explainable AI(XAI)를 통해  
**모델의 판단 근거를 시각적으로 분석**합니다.

---

## 🎯 Problem Statement

- 제조 불량 데이터는 수집 비용이 매우 높음
- 대부분 정상 데이터만 확보 가능
- 일반적인 지도학습 기반 분류 모델은 실제 제조 환경 적용이 어려움

👉 따라서 **Unsupervised Anomaly Detection** 접근 방식을 적용하였습니다.

---

## 🗂 Dataset

**MVTec AD Dataset**

- Category: `Capsule`

| Type   | Count |
|--------|-------|
| Normal | XXX   |
| Defect | XXX   |

---

## 🏗 Model Architecture
Input Image
↓
Feature Extractor (ResNet50)
↓
Feature Distance Calculation
↓
Anomaly Score

---

## ⚙ Training Strategy

- Normal-only Training
- Reconstruction Loss (MSE)
- Transfer Learning 활용
- Feature Embedding Distance 기반 이상 탐지

---

## 📊 Experiments

| Method           | AUROC |
|------------------|-------|
| AutoEncoder      | 0.82  |
| ResNet Feature   | 0.94  |

---

## 💡 Insights

본 프로젝트 수행 과정에서 다음과 같은 주요 인사이트를 도출하였습니다.

- Reconstruction 기반 Anomaly Detection 방식은  
  정상 texture까지 복원하는 경향이 있어 **미세 결함(Texture Anomaly)** 검출에 한계가 존재함

- ImageNet으로 사전 학습된 **Pretrained CNN Feature Space**를 활용할 경우  
  semantic feature 표현력이 향상되어 결함 구분 성능(AUROC)이 개선됨

- Explainable AI(Grad-CAM)를 적용함으로써  
  모델이 실제 결함 영역에 집중함을 확인하였으며,  
  이를 통해 **모델의 신뢰성과 해석 가능성(Interpretability)** 을 확보할 수 있었음

---

## 🔍 Explainable AI

Grad-CAM을 적용하여 모델이 이상으로 판단한 영역을 시각화하였습니다.

✅ 모델이 실제 결함 위치에 집중함을 확인

<!-- <p align="center">
  <img src="assets/heatmap.png" width="600"/>
</p> -->

---

## 🖥 Demo

Streamlit 기반 실시간 불량 탐지 시스템

```bash
streamlit run demo/app.py
