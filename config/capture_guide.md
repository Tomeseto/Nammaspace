# Smartphone Video Capture Guide for Polycam V2

High-quality 3D reconstruction from monocular video depends critically on how the footage is recorded. Follow these rules before uploading MP4 or MOV captures:

## 1. Camera Settings
- **Resolution & FPS**: Record at `1080p` or `4K`, `30 FPS` (preferred for cleaner per-frame exposure indoors) or `60 FPS`.
- **Disable aggressive digital stabilization / HDR tone-mapping flips** if your camera app allows locking exposure/white balance. Rapid auto-exposure shifts cause brightness flicker across Gaussians.
- **Keep lens clean** and avoid ultra-wide `0.5x` lenses when `1.0x` wide suffices (severe fisheye distortion reduces feature match stability).

## 2. Motion & Parallax (Critical)
- **Move continuously with translation**, not just standing in one spot and panning the phone. Pure rotation produces zero parallax and causes SfM triangulation failure.
- **Maintain 60–80% visual overlap** between consecutive viewpoints. Move slowly (~0.3–0.5 m/s) and sweep turns smoothly.
- **Capture multi-height coverage**: Do one loop at chest height angled slightly down toward floor/furniture, and a second pass angled slightly up toward walls/ceilings.

## 3. Room Transitions & Loop Closure
- **Slow down at doorways**: Walk sideways or pan gently when crossing between rooms so frames bridge both rooms simultaneously.
- **Close the loop**: End your recording looking back at the starting area from a similar angle so SfM can perform loop closure and correct trajectory drift.

## 4. Known Difficult Surfaces
- Large blank white walls, mirrors, glass windows, and glossy floors lack trackable texture. Keep textured objects (furniture, frames, rugs, doorframes) in view alongside plain walls.

## 5. Optional Metric Scale Reference
- Monocular video recovers geometry only up to an arbitrary scale factor. Place a known physical object (e.g., an A4 sheet `0.297 m`, doorway width, or taped 1.0 m floor marker) in clear view if you plan to calibrate metric scale afterward.
