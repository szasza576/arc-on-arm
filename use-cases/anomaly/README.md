# Anomaly detection on the LEGO conveyor belt

<!--
Skeleton committed with SPEC.md. Two work packages fill it in parallel, each only in its own sections,
so that the branches merge without conflicts. Do not move or rename the headings.
  [A] = work package A (Azure ML side), [B] = work package B (edge side). See SPEC.md, section 15.
-->

<!-- [A] Introduction: what the use case does, status (the physical belt is not assembled yet). -->

## How it works

<!-- [A] Overview diagram and short description (training, quantization, endpoint, edge app, LEGO HAT). -->

## Model choice

<!-- [A] The model comparison table from SPEC.md section 6.3.6, the sim-to-real note and the measurement table. -->

## Directory structure

<!-- [B] The layout and the answer on the shared vs use-case code (SPEC.md section 5). -->

## 1. Export the training pictures from Blender

<!-- [A] SPEC.md section 6.1. The pictures already exist, only the process is documented. -->

## 2. Create the data asset

<!-- [A] SPEC.md section 6.2. -->

## 3. Train the model

<!-- [A] SPEC.md section 6.3: the cheap trial run first, the full run later. -->

## 4. Convert the model for the NPU

<!-- [A] SPEC.md section 6.4. -->

## 5. Deploy the endpoint

<!-- [A] SPEC.md section 6.6: delete yolov5-qnn, deploy, smoke test and the test picture, update. -->

## 6. Run the processing program

<!-- [B] SPEC.md section 7: wiring of the LEGO HAT, run on the board, test picture, web page, settings, tests. -->

## Retrain with real camera pictures

<!-- [A] SPEC.md section 6.3.7. -->

## Troubleshooting

### Azure ML and the endpoint

<!-- [A] -->

### Edge app and the LEGO HAT

<!-- [B] -->
