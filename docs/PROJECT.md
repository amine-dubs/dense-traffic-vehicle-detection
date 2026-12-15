# Project brief (reference copy of the official sheet)

Keep this file in sync with the official project sheet. Everything in the repository, the thesis and the pitch
should stay consistent with it.

## Title
Advanced Deep Learning Models for Real-Time Vehicle Detection in Dense Urban Traffic

## Compute constraint
Supervisor's advice: use simulators instead of a GPU for now. Our reading (to be confirmed with her): develop and
test on CPU, train on free cloud GPUs (Kaggle, Colab), simulate adverse weather by corrupting benchmark images,
and emulate embedded hardware with CPU / ONNX / INT8 measurements. See decisions D1 to D7 in `PLAN.md`.

## Theme summary
Vehicle detection in dense traffic scenarios remains a major challenge in computer vision due to small object sizes, frequent occlusions, and significant scale variations. Lightweight architectures such as YOLO (You Only Look Once) offer an excellent accuracy-speed tradeoff but struggle to capture the long-range dependencies necessary to disambiguate heavily occluded vehicles in dense crowds. Recent advances have introduced adaptive attention mechanisms and channel recalibration modules to improve performance, often at the cost of quadratic complexity that limits embedded deployment.

This work investigates hybrid deep learning architectures that combine the efficiency of lightweight detectors with advanced mechanisms for modeling global dependencies. The proposed approach explores the integration of state space models, efficient attention variants, and context-aware channel modules within a unified detection framework. The resulting architecture is evaluated on multiple dense traffic benchmarks (UA-DETRAC, VisDrone, BDD100K, AI City Challenge) and compared against state-of-the-art detectors in terms of accuracy, computational cost, and inference speed.

The methodology relies on parameter-efficient fine-tuning techniques, quantization strategies, and comprehensive multi-metric evaluation (mAP, FLOPs, FPS, memory footprint). A robustness analysis is also conducted under degraded conditions (rain, fog, night) to assess real-world applicability.

Expected contributions include:
1. a comparative benchmark of hybrid architectures for dense traffic detection;
2. an in-depth analysis of the tradeoffs between accuracy, efficiency, and robustness;
3. a reproducible pipeline deployable on standard academic GPUs.

This work addresses the critical challenges of efficient embedded AI and intelligent mobility vision systems.

## Project description
This project aims to develop an innovative artificial intelligence and computer vision solution for improving automatic vehicle detection in dense traffic environments. With the continuous growth of road traffic and the increasing need for intelligent transportation management, existing vehicle detection systems still face significant challenges, particularly when dealing with partially occluded vehicles, small objects, substantial scale variations, and challenging visibility conditions.

The startup's main objective is to develop an intelligent, efficient, and reliable vehicle detection system capable of operating in complex traffic scenarios while maintaining a good balance between detection accuracy, processing speed, and computational efficiency.

The specific objectives of the project are to:
- **Improve vehicle detection accuracy:** develop and evaluate advanced deep learning approaches to improve vehicle localization and classification, particularly in highly congested traffic scenes.
- **Address vehicle occlusion and scale variations:** enhance detection capabilities for partially hidden, distant, and small-sized vehicles.
- **Ensure real-time performance:** optimize detection models to achieve high inference speeds suitable for real-time traffic monitoring applications.
- **Reduce computational requirements:** apply parameter-efficient fine-tuning and model quantization techniques to reduce computational complexity, memory consumption, and deployment costs.
- **Improve environmental robustness:** evaluate and enhance system performance under challenging weather and lighting conditions, including rain, fog, and nighttime scenarios.
- **Conduct comprehensive performance evaluation:** benchmark the proposed approaches against state-of-the-art detectors using established datasets and evaluation metrics, including mAP, FLOPs, FPS, and memory footprint.
- **Develop a functional prototype:** implement a reproducible vehicle detection pipeline capable of processing traffic images and video streams, with potential deployment on resource-constrained hardware platforms.

The development and evaluation of the proposed solution will rely on several internationally recognized benchmark datasets, including UA-DETRAC, VisDrone, BDD100K, and AI City Challenge.

From a commercial perspective, the solution targets local authorities, road infrastructure operators, transportation companies, and intelligent mobility stakeholders. Potential applications include automated traffic monitoring, vehicle counting, traffic density estimation, and traffic flow analysis.

Through this project, the startup aims to deliver a reliable, scalable, and cost-effective technological solution that contributes to the development of intelligent transportation systems (Smart Mobility) and the modernization of road traffic management.

## The hybrid architecture is the research core
The thesis investigates hybrid detectors: a lightweight detector plus state space models, efficient attention and
context-aware channel modules. The research question is whether and at what cost these mechanisms help in dense
traffic. The expected contributions (benchmark, trade-off analysis, reproducible pipeline) hold whatever the
outcome, so a negative or mixed result is reported honestly, not hidden. Each mechanism is tested alone and in
combination (`docs/EXPERIMENTS.md`, E2). The startup product is built from the best configuration found.

## How the repository covers the brief
| Objective / contribution | Where | Status (15 Dec 2026) |
|---|---|---|
| Improve detection accuracy | `models/modules`, `train.py`, `eval/coco.py`, experiments E1 and E2 | Trained on VisDrone and UA-DETRAC. The hybrid matches yolov8n on val and is 0.4 to 0.7 points higher on VisDrone test-dev with one seed; more seeds needed. |
| Occlusion and scale | AP by occlusion level and by size in `eval/coco.py`, P2 head spec | P2 head lifts small-object recall on test-dev (0.149 to 0.183). Occlusion analysis still to write. |
| Real-time performance | `eval/profile.py`, `eval/overhead.py`, ONNX export | Measured on 4 CPU threads and on a T4 at 512 to 1280 px (`results/visdrone_testdev/speed/`). Embedded hardware not tested. |
| Reduce computation (PEFT, quantization) | `models/peft.py` (LoRA), `export.py` (INT8) | Implemented. INT8 model about 3 times smaller. Accuracy impact still to measure. |
| Robustness (rain, fog, night) | `eval/corruptions.py`, `eval/robustness.py`, BDD100K and UA-DETRAC weather subsets | Synthetic weather scored on VisDrone. Real subsets still to do. |
| Comprehensive evaluation against state of the art | `eval/*`, `thesis.py`, baselines YOLOv8n, YOLO11n/s, RT-DETR-L | YOLOv8n and YOLO11n done on VisDrone. YOLO11s and RT-DETR-L pending. |
| Functional prototype | `app/traffic.py` | Works on video, streams and frame folders. Dashboard not built. |
| Benchmarks | VisDrone and UA-DETRAC converted and used. BDD100K, AI City: converters ready. | Data for the other two still to obtain. |
| Contribution 1, comparative benchmark | `scripts/run_benchmark.sh`, `configs/models/` | Started, see `results/` |
| Contribution 2, trade-off analysis | `report.py`, `thesis.py`, `docs/EXPERIMENTS.md` | Accuracy against speed by input size done for VisDrone |
| Contribution 3, reproducible pipeline | whole repository, `scripts/smoke_test.sh`, notebook | Done and tested on a fresh clone |
