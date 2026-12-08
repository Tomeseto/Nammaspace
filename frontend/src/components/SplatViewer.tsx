import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import type { ViewerManifest } from "../types";

interface Props {
  manifest: ViewerManifest;
}

interface CameraEntry {
  frame_id: string;
  index: number;
  timestamp_sec: number;
  split: string;
  viewer_matrix: number[][];
}

function matrixFromRowMajor(rows: number[][]): THREE.Matrix4 {
  const flat = rows.flat();
  const m = new THREE.Matrix4();
  m.set(
    flat[0], flat[1], flat[2], flat[3],
    flat[4], flat[5], flat[6], flat[7],
    flat[8], flat[9], flat[10], flat[11],
    flat[12], flat[13], flat[14], flat[15]
  );
  return m;
}

export function SplatViewer({ manifest }: Props) {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const mountRef = useRef<HTMLDivElement | null>(null);

  const [navMode, setNavMode] = useState<"orbit" | "fps">("orbit");
  const [moveSpeed, setMoveSpeed] = useState<number>(2.5);
  const [pixelRatioCap, setPixelRatioCap] = useState<number>(Math.min(window.devicePixelRatio || 1, 2));
  const [assetChoice, setAssetChoice] = useState<string>("auto");
  const [enableLod, setEnableLod] = useState<boolean>(manifest.num_gaussians > 2_500_000);
  const [playingPath, setPlayingPath] = useState<boolean>(false);
  const [showSplats, setShowSplats] = useState(true);
  const [showTrajectory, setShowTrajectory] = useState(true);
  const [showSparse, setShowSparse] = useState(false);
  const [showMesh, setShowMesh] = useState(false);
  const [loadStatus, setLoadStatus] = useState<string>("Loading Gaussian Splats...");
  const [glRendererInfo, setGlRendererInfo] = useState<string>("");
  const [perf, setPerf] = useState<{ fps: number; p50Ms: number; p95Ms: number }>({
    fps: 0,
    p50Ms: 0,
    p95Ms: 0,
  });

  const navModeRef = useRef(navMode);
  const moveSpeedRef = useRef(moveSpeed);
  const playingPathRef = useRef(playingPath);
  navModeRef.current = navMode;
  moveSpeedRef.current = moveSpeed;
  playingPathRef.current = playingPath;

  const splatGroupRef = useRef<THREE.Group | null>(null);
  const trajGroupRef = useRef<THREE.Group | null>(null);
  const sparseGroupRef = useRef<THREE.Group | null>(null);
  const meshGroupRef = useRef<THREE.Group | null>(null);
  const resetCamFnRef = useRef<(() => void) | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);

  useEffect(() => {
    if (splatGroupRef.current) splatGroupRef.current.visible = showSplats;
  }, [showSplats]);

  useEffect(() => {
    if (trajGroupRef.current) trajGroupRef.current.visible = showTrajectory;
  }, [showTrajectory]);

  useEffect(() => {
    if (sparseGroupRef.current) sparseGroupRef.current.visible = showSparse;
  }, [showSparse]);

  useEffect(() => {
    if (meshGroupRef.current) meshGroupRef.current.visible = showMesh;
  }, [showMesh]);

  useEffect(() => {
    if (rendererRef.current) {
      rendererRef.current.setPixelRatio(pixelRatioCap);
    }
  }, [pixelRatioCap]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 960;
    const height = container.clientHeight || 560;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0e13);

    const camera = new THREE.PerspectiveCamera(60, width / height, 0.02, 2000);
    camera.position.set(0, 1.4, 3.2);

    const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
    renderer.setPixelRatio(pixelRatioCap);
    renderer.setSize(width, height);
    rendererRef.current = renderer;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    try {
      const gl = renderer.getContext();
      const dbg = gl.getExtension("WEBGL_debug_renderer_info");
      if (dbg) {
        const unmasked = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
        setGlRendererInfo(String(unmasked || ""));
      }
    } catch {
      setGlRendererInfo("");
    }

    const spark = new SparkRenderer({
      renderer,
      enableLod,
      lodSplatCount: 8_000_000,
      lodRenderScale: 1.0,
      maxPagedSplats: 16_777_216,
    });
    scene.add(spark);

    const ambient = new THREE.AmbientLight(0xffffff, 0.9);
    scene.add(ambient);
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.7);
    dirLight.position.set(4, 8, 5);
    scene.add(dirLight);

    const grid = new THREE.GridHelper(24, 48, 0x334155, 0x1e293b);
    grid.position.y = manifest.floor_plane?.detected ? manifest.floor_plane.floor_y_viewer : -1.0;
    scene.add(grid);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.maxDistance = 1500;
    controls.target.set(0, 0, 0);

    const splatGroup = new THREE.Group();
    const trajGroup = new THREE.Group();
    const sparseGroup = new THREE.Group();
    const meshGroup = new THREE.Group();
    splatGroupRef.current = splatGroup;
    trajGroupRef.current = trajGroup;
    sparseGroupRef.current = sparseGroup;
    meshGroupRef.current = meshGroup;

    splatGroup.visible = showSplats;
    trajGroup.visible = showTrajectory;
    sparseGroup.visible = showSparse;
    meshGroup.visible = showMesh;

    scene.add(splatGroup, trajGroup, sparseGroup, meshGroup);

    const sceneToViewer = matrixFromRowMajor(manifest.scene_to_viewer_matrix);

    const splatUrl =
      assetChoice !== "auto" && manifest.asset_urls[assetChoice]
        ? manifest.asset_urls[assetChoice]
        : manifest.asset_urls.spz ||
          manifest.asset_urls.ply_compressed ||
          manifest.asset_urls.ply ||
          manifest.asset_urls.sog;

    let splatMesh: SplatMesh | null = null;
    if (splatUrl) {
      setLoadStatus(`Loading ${splatUrl.split("/").pop()} ...`);
      splatMesh = new SplatMesh({
        url: splatUrl,
        lod: enableLod ? "quality" : undefined,
        onLoad: () => {
          setLoadStatus(`Ready (${manifest.num_gaussians.toLocaleString()} splats)`);
        },
      });
      const pos = new THREE.Vector3();
      const quat = new THREE.Quaternion();
      const scl = new THREE.Vector3();
      sceneToViewer.decompose(pos, quat, scl);
      splatMesh.position.copy(pos);
      splatMesh.quaternion.copy(quat);
      splatMesh.scale.copy(scl);
      splatGroup.add(splatMesh);
    } else {
      setLoadStatus("No splat asset URL in manifest");
    }

    let initialCamPos = new THREE.Vector3(0, 1.2, 3.0);
    let initialTarget = new THREE.Vector3(0, 0, 0);
    const trajectoryPoses: { pos: THREE.Vector3; quat: THREE.Quaternion }[] = [];
    let playbackProgress = 0;

    const applyResetCamera = () => {
      setPlayingPath(false);
      camera.position.copy(initialCamPos);
      controls.target.copy(initialTarget);
      camera.lookAt(initialTarget);
      controls.update();
    };
    resetCamFnRef.current = applyResetCamera;

    // Load camera trajectory overlay & playback path
    if (manifest.asset_urls.cameras_json) {
      fetch(manifest.asset_urls.cameras_json)
        .then((r) => r.json())
        .then((data: { cameras?: CameraEntry[] }) => {
          const cams = data.cameras || [];
          if (cams.length === 0) return;

          const pathPoints: THREE.Vector3[] = [];
          const frustumGeom = new THREE.BufferGeometry();
          const frustumVerts: number[] = [];

          cams.forEach((c, idx) => {
            const m = matrixFromRowMajor(c.viewer_matrix);
            const p = new THREE.Vector3().setFromMatrixPosition(m);
            const q = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().extractRotation(m));
            pathPoints.push(p);
            trajectoryPoses.push({ pos: p, quat: q });

            if (idx === 0) {
              initialCamPos.copy(p);
              const forward = new THREE.Vector3(0, 0, -1).applyMatrix4(
                new THREE.Matrix4().extractRotation(m)
              );
              initialTarget.copy(p).addScaledVector(forward, 1.5);
              applyResetCamera();
            }

            // Small camera frustum pyramid in Three.js camera local frame (-Z forward)
            const s = 0.08;
            const z = -0.14;
            const corners = [
              new THREE.Vector3(-s, -s * 0.75, z),
              new THREE.Vector3(s, -s * 0.75, z),
              new THREE.Vector3(s, s * 0.75, z),
              new THREE.Vector3(-s, s * 0.75, z),
            ].map((v) => v.applyMatrix4(m));

            for (let k = 0; k < 4; k++) {
              const a = corners[k];
              const b = corners[(k + 1) % 4];
              frustumVerts.push(p.x, p.y, p.z, a.x, a.y, a.z);
              frustumVerts.push(a.x, a.y, a.z, b.x, b.y, b.z);
            }
          });

          const lineGeom = new THREE.BufferGeometry().setFromPoints(pathPoints);
          const lineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8 });
          trajGroup.add(new THREE.Line(lineGeom, lineMat));

          frustumGeom.setAttribute("position", new THREE.Float32BufferAttribute(frustumVerts, 3));
          const fMat = new THREE.LineBasicMaterial({ color: 0xfbbf24 });
          trajGroup.add(new THREE.LineSegments(frustumGeom, fMat));
        })
        .catch(() => {});
    }

    // Load sparse point cloud overlay
    if (manifest.asset_urls.sparse_points_json) {
      fetch(manifest.asset_urls.sparse_points_json)
        .then((r) => r.json())
        .then((data: { positions?: number[][]; colors?: number[][] }) => {
          const pts = data.positions || [];
          const cols = data.colors || [];
          if (pts.length === 0) return;

          const posArr = new Float32Array(pts.length * 3);
          const colArr = new Float32Array(pts.length * 3);
          for (let i = 0; i < pts.length; i++) {
            posArr[i * 3] = pts[i][0];
            posArr[i * 3 + 1] = pts[i][1];
            posArr[i * 3 + 2] = pts[i][2];
            const c = cols[i] || [200, 200, 200];
            colArr[i * 3] = c[0] / 255;
            colArr[i * 3 + 1] = c[1] / 255;
            colArr[i * 3 + 2] = c[2] / 255;
          }
          const geom = new THREE.BufferGeometry();
          geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
          geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
          const mat = new THREE.PointsMaterial({ size: 0.025, vertexColors: true });
          sparseGroup.add(new THREE.Points(geom, mat));
        })
        .catch(() => {});
    }

    // Load mesh GLB when available
    if (manifest.asset_urls.mesh_glb) {
      const loader = new GLTFLoader();
      loader.load(
        manifest.asset_urls.mesh_glb,
        (gltf) => {
          gltf.scene.traverse((obj) => {
            if ((obj as THREE.Mesh).isMesh) {
              const m = obj as THREE.Mesh;
              m.material = new THREE.MeshStandardMaterial({
                color: 0x94a3b8,
                roughness: 0.85,
                metalness: 0.05,
                wireframe: false,
              });
            }
          });
          meshGroup.add(gltf.scene);
        },
        undefined,
        () => {}
      );
    }

    // First-person keyboard + drag look state
    const keys = new Set<string>();
    let draggingFps = false;
    let lastX = 0;
    let lastY = 0;
    const euler = new THREE.Euler(0, 0, 0, "YXZ");

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      keys.add(e.code);
    };
    const onKeyUp = (e: KeyboardEvent) => {
      keys.delete(e.code);
    };
    const onPointerDown = (e: PointerEvent) => {
      if (navModeRef.current === "fps") {
        draggingFps = true;
        lastX = e.clientX;
        lastY = e.clientY;
        euler.setFromQuaternion(camera.quaternion);
      }
    };
    const onPointerMove = (e: PointerEvent) => {
      if (navModeRef.current === "fps" && draggingFps) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        euler.y -= dx * 0.0035;
        euler.x = Math.max(-Math.PI / 2 + 0.05, Math.min(Math.PI / 2 - 0.05, euler.x - dy * 0.0035));
        camera.quaternion.setFromEuler(euler);
      }
    };
    const onPointerUp = () => {
      draggingFps = false;
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 960;
      const h = container.clientHeight || 560;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    // Frame timing loop
    const frameTimes: number[] = [];
    let lastNow = performance.now();
    let lastHudUpdate = lastNow;
    let disposed = false;

    const animate = () => {
      if (disposed) return;
      const now = performance.now();
      const dt = Math.min(0.1, (now - lastNow) / 1000);
      const frameMs = now - lastNow;
      lastNow = now;

      frameTimes.push(frameMs);
      if (frameTimes.length > 90) frameTimes.shift();

      if (playingPathRef.current && trajectoryPoses.length >= 2) {
        controls.enabled = false;
        playbackProgress = (playbackProgress + dt * Math.max(0.5, moveSpeedRef.current * 0.6)) % (trajectoryPoses.length - 1);
        const idx0 = Math.floor(playbackProgress);
        const idx1 = Math.min(trajectoryPoses.length - 1, idx0 + 1);
        const alpha = playbackProgress - idx0;
        camera.position.lerpVectors(trajectoryPoses[idx0].pos, trajectoryPoses[idx1].pos, alpha);
        camera.quaternion.slerpQuaternions(trajectoryPoses[idx0].quat, trajectoryPoses[idx1].quat, alpha);
      } else if (navModeRef.current === "fps") {
        controls.enabled = false;
        const speed = moveSpeedRef.current * dt;
        const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
        const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
        const up = new THREE.Vector3(0, 1, 0);

        if (keys.has("KeyW") || keys.has("ArrowUp")) camera.position.addScaledVector(forward, speed);
        if (keys.has("KeyS") || keys.has("ArrowDown")) camera.position.addScaledVector(forward, -speed);
        if (keys.has("KeyD") || keys.has("ArrowRight")) camera.position.addScaledVector(right, speed);
        if (keys.has("KeyA") || keys.has("ArrowLeft")) camera.position.addScaledVector(right, -speed);
        if (keys.has("KeyE") || keys.has("Space")) camera.position.addScaledVector(up, speed);
        if (keys.has("KeyQ") || keys.has("ShiftLeft")) camera.position.addScaledVector(up, -speed);
      } else {
        controls.enabled = true;
        controls.update();
      }

      renderer.render(scene, camera);

      if (now - lastHudUpdate > 500 && frameTimes.length > 5) {
        lastHudUpdate = now;
        const sorted = [...frameTimes].sort((a, b) => a - b);
        const p50 = sorted[Math.floor(sorted.length * 0.5)] || 0;
        const p95 = sorted[Math.floor(sorted.length * 0.95)] || 0;
        setPerf({
          fps: p50 > 0 ? Math.round(1000 / p50) : 0,
          p50Ms: Number(p50.toFixed(1)),
          p95Ms: Number(p95.toFixed(1)),
        });
      }
      requestAnimationFrame(animate);
    };
    const rafId = requestAnimationFrame(animate);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("resize", onResize);
      controls.dispose();
      splatMesh?.dispose();
      rendererRef.current = null;
      renderer.dispose();
    };
  }, [manifest, assetChoice, enableLod]);

  const toggleFullscreen = () => {
    const el = wrapperRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      el.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen().catch(() => {});
    }
  };

  const splatFormatKeys = ["spz", "ply_compressed", "ply", "sog"].filter((k) => manifest.asset_urls[k]);

  return (
    <div ref={wrapperRef} className="viewer-wrap">
      <div className="card row" style={{ justifyContent: "space-between" }}>
        <div className="row">
          <button
            className={`tab-btn ${navMode === "orbit" ? "active" : ""}`}
            onClick={() => {
              setPlayingPath(false);
              setNavMode("orbit");
            }}
          >
            Orbit Controls
          </button>
          <button
            className={`tab-btn ${navMode === "fps" ? "active" : ""}`}
            onClick={() => {
              setPlayingPath(false);
              setNavMode("fps");
            }}
          >
            First-Person (WASD + Drag)
          </button>
          {manifest.asset_urls.cameras_json && (
            <button
              className={`tab-btn ${playingPath ? "active" : ""}`}
              onClick={() => setPlayingPath((v) => !v)}
            >
              {playingPath ? "Pause Path" : "Play Path"}
            </button>
          )}
          <label className="row" style={{ fontSize: 12 }}>
            Speed
            <input
              type="range"
              min={0.5}
              max={10}
              step={0.5}
              value={moveSpeed}
              onChange={(e) => setMoveSpeed(Number(e.target.value))}
              style={{ width: 90 }}
            />
            <span>{moveSpeed.toFixed(1)}</span>
          </label>
          <label className="row" style={{ fontSize: 12 }}>
            DPR
            <select value={pixelRatioCap} onChange={(e) => setPixelRatioCap(Number(e.target.value))}>
              <option value={1}>1.0x</option>
              <option value={1.5}>1.5x</option>
              <option value={2}>2.0x</option>
            </select>
          </label>
          {splatFormatKeys.length > 1 && (
            <label className="row" style={{ fontSize: 12 }}>
              Asset
              <select value={assetChoice} onChange={(e) => setAssetChoice(e.target.value)}>
                <option value="auto">Auto</option>
                {splatFormatKeys.map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className="row" style={{ fontSize: 12 }}>
            <input type="checkbox" checked={enableLod} onChange={(e) => setEnableLod(e.target.checked)} />
            LoD (8M)
          </label>
          <button className="btn btn-secondary" onClick={() => resetCamFnRef.current?.()}>
            Reset Camera
          </button>
          <button className="btn btn-secondary" onClick={toggleFullscreen}>
            Fullscreen
          </button>
        </div>

        <div className="row">
          <label className="row" style={{ fontSize: 12 }}>
            <input type="checkbox" checked={showSplats} onChange={(e) => setShowSplats(e.target.checked)} />
            Splats
          </label>
          <label className="row" style={{ fontSize: 12 }}>
            <input type="checkbox" checked={showTrajectory} onChange={(e) => setShowTrajectory(e.target.checked)} />
            Cameras
          </label>
          <label className="row" style={{ fontSize: 12 }}>
            <input type="checkbox" checked={showSparse} onChange={(e) => setShowSparse(e.target.checked)} />
            Sparse Points
          </label>
          {manifest.asset_urls.mesh_glb && (
            <label className="row" style={{ fontSize: 12 }}>
              <input type="checkbox" checked={showMesh} onChange={(e) => setShowMesh(e.target.checked)} />
              Mesh
            </label>
          )}
        </div>

        <div className="row">
          {Object.entries(manifest.asset_urls).map(([key, url]) => (
            <a key={key} href={url} download className="btn btn-secondary" style={{ textDecoration: "none" }}>
              Export {key.toUpperCase()}
            </a>
          ))}
        </div>
      </div>

      <div className="viewer-canvas-container">
        <div ref={mountRef} style={{ width: "100%", height: "100%" }} />
        <div className="viewer-hud">
          <div>{loadStatus}</div>
          <div>
            FPS: {perf.fps} | p50: {perf.p50Ms} ms | p95: {perf.p95Ms} ms
          </div>
          <div style={{ color: "var(--muted)" }}>
            Scale: {manifest.scale_calibration.is_metric ? "Metric calibrated" : "Uncalibrated monocular"} | Frame:{" "}
            {manifest.viewer_coordinate_convention}
          </div>
          {glRendererInfo && <div style={{ color: "var(--muted)" }}>GPU: {glRendererInfo}</div>}
        </div>
      </div>
    </div>
  );
}
