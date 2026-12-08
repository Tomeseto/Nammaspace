# Experiment registry

The authoritative records are data/<id>/run.json, poses.json, events.jsonl, report.json, brush.log and exports/. All results below use F305.mov, seconds 30–50. The H.264 input is 1920 × 1080 coded, has portrait display orientation and lasts 1,386.14 seconds. The sampler selected 40 full-resolution frames at 2 Hz. Brush trained at a longest edge of 640 with 35 appearance-training views and five validation views.

| Experiment | Steps | Registered | Sparse points | Mean reprojection (px) | Gaussians | Model bytes | Held-out PSNR | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 82ef26e533f34d5fa43187ecd146603d | 1,000 | 40/40 | 4,219 | 0.6514 | 5,730 | 1,353,829 | 21.658 | 0.7609 |
| c1ebce8c357f4c459dc9508e0e81ace8 | 5,000 | 40/40 | 4,241 | 0.6574 | 31,435 | 7,420,210 | 26.294 | 0.8526 |

Sampled device-wide peak usage was 664 and 1,461 MiB respectively. Frame / pose / training stage durations were 17.0 / 27.0 / 17.6 seconds and 21.0 / 22.4 / 61.1 seconds. Each experiment reran SfM, so the sparse initializations differ slightly. Both dominant components cover all selected frames. Both also reported a two-view component.

The separate upload/recovery integration test re-encodes the same local selected frames into a short MP4. Its results measure application behavior. Keep those runs separate from the original capture quality comparison.
