| split | class | instances | mask P | mask R | **mask mAP@50** | **mask mAP@50-95** | box mAP@50 | box mAP@50-95 |
|---|---|---|---|---|---|---|---|---|
| test | pothole | 115 | 0.781 | 0.739 | **0.806** | **0.451** | 0.813 | 0.524 |
| test | crack | 702 | 0.698 | 0.520 | **0.537** | **0.222** | 0.580 | 0.378 |
| test | all |  | 0.740 | 0.630 | **0.672** | **0.337** | 0.697 | 0.451 |
| val | pothole | 207 | 0.791 | 0.658 | **0.739** | **0.389** | 0.726 | 0.423 |
| val | crack | 1376 | 0.767 | 0.512 | **0.565** | **0.229** | 0.590 | 0.388 |
| val | all |  | 0.779 | 0.585 | **0.652** | **0.309** | 0.658 | 0.406 |

Training: {'epochs_run': 100, 'best_epoch_by_val_mask_mAP50_95': 83, 'best_val_mask_mAP50': 0.65338, 'best_val_mask_mAP50_95': 0.31057}

Speed: {'device': 'Tesla T4', 'imgsz': 640, 'pipeline_ms_mean': 14.94, 'fps_pipeline': 66.9, 'fps_wall_incl_image_decode': 58.2}
