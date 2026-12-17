| split | class | instances | mask P | mask R | **mask mAP@50** | **mask mAP@50-95** | box mAP@50 | box mAP@50-95 |
|---|---|---|---|---|---|---|---|---|
| test | pothole | 115 | 0.699 | 0.748 | **0.765** | **0.437** | 0.789 | 0.481 |
| test | crack | 702 | 0.718 | 0.482 | **0.543** | **0.222** | 0.576 | 0.371 |
| test | all |  | 0.708 | 0.615 | **0.654** | **0.330** | 0.682 | 0.426 |
| val | pothole | 207 | 0.712 | 0.662 | **0.716** | **0.388** | 0.696 | 0.406 |
| val | crack | 1376 | 0.783 | 0.487 | **0.573** | **0.225** | 0.594 | 0.388 |
| val | all |  | 0.747 | 0.574 | **0.645** | **0.307** | 0.645 | 0.397 |

Training: {'epochs_run': 100, 'best_epoch_by_val_mask_mAP50_95': 59, 'best_val_mask_mAP50': 0.64343, 'best_val_mask_mAP50_95': 0.30693}

Speed: {'device': 'Tesla T4', 'imgsz': 640, 'pipeline_ms_mean': 11.3, 'fps_pipeline': 88.5, 'fps_wall_incl_image_decode': 71.8}
