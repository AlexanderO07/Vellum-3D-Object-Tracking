import { useState, useEffect, useRef, useCallback } from "react";
import * as THREE from "three";
import { decode as msgpackDecode } from "@msgpack/msgpack";

/* ─── SCRAMBLE TEXT EFFECT ───────────────────────────── */
const SCRAMBLE_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789@#$%&*!?<>{}[]";

function ScrambleText({ text = "", delay = 0, duration = 600, style = {}, as: Tag = "span" }) {
  const [display, setDisplay] = useState("");
  const hasScrambledRef = useRef(false);

  useEffect(() => {
    if (hasScrambledRef.current) {
      setDisplay(text);
      return;
    }
    if (!text) {
      setDisplay("");
      return;
    }
    const chars = text.split("");
    const len = chars.length;
    const perChar = duration / Math.max(len, 1);
    let startTime = null;
    let frame;
    let timer;

    timer = setTimeout(() => {
      const animate = (ts) => {
        if (!startTime) startTime = ts;
        const elapsed = ts - startTime;
        let result = "";
        let done = true;

        for (let i = 0; i < len; i++) {
          if (chars[i] === " ") {
            result += " ";
            continue;
          }
          const charProgress = (elapsed - (i * perChar * 0.4)) / (perChar * 2.5);
          if (charProgress >= 1) {
            result += chars[i];
          } else if (charProgress > 0) {
            done = false;
            result += SCRAMBLE_CHARS[Math.floor(Math.random() * SCRAMBLE_CHARS.length)];
          } else {
            done = false;
            result += " "; 
          }
        }
        setDisplay(result);
        if (!done) {
          frame = requestAnimationFrame(animate);
        } else {
          setDisplay(text);
          hasScrambledRef.current = true;
        }
      };
      frame = requestAnimationFrame(animate);
    }, delay);

    return () => {
      clearTimeout(timer);
      cancelAnimationFrame(frame);
    };
  }, [text, delay, duration]);

  return <Tag style={style}>{display || "\u00A0"}</Tag>;
}

function ScrambleHover({ text = "", duration = 400, style = {}, as: Tag = "span" }) {
  const [display, setDisplay] = useState(text);
  const frameRef = useRef(null);

  useEffect(() => { setDisplay(text); }, [text]);

  const trigger = useCallback(() => {
    const chars = text.split("");
    const len = chars.length;
    const perChar = duration / Math.max(len, 1);
    let startTime = null;

    const animate = (ts) => {
      if (!startTime) startTime = ts;
      const elapsed = ts - startTime;
      let result = "";
      for (let i = 0; i < len; i++) {
        if (chars[i] === " ") { result += " "; continue; }
        const charDone = (elapsed - i * perChar * 0.3) / (perChar * 2);
        if (charDone >= 1) {
          result += chars[i];
        } else {
          result += SCRAMBLE_CHARS[Math.floor(Math.random() * SCRAMBLE_CHARS.length)];
        }
      }
      setDisplay(result);
      if (elapsed < duration + len * perChar * 0.2) {
        frameRef.current = requestAnimationFrame(animate);
      } else {
        setDisplay(text);
      }
    };
    cancelAnimationFrame(frameRef.current);
    frameRef.current = requestAnimationFrame(animate);
  }, [text, duration]);

  return <Tag style={{ ...style, cursor: "default" }} onMouseEnter={trigger}>{display}</Tag>;
}

/* ─── CONFIG ─────────────────────────────────────────── */
const WS_URL = `ws://${window.location.hostname}:8000/ws`;
const BACKEND = `http://${window.location.hostname}:8000`;
const RECONNECT_INTERVAL = 3000;

const COCO_CLASSES = [
  "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
  "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
  "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
  "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
  "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
  "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
  "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
  "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
  "remote","keyboard","cell phone","microwave","oven","toaster","sink",
  "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
];

/* ─── DESIGN TOKENS ──────────────────────────────────── */
const T = {
  bg: "#0c0c10",
  panel: "#12121a",
  panelBorder: "#1e1e2e",
  panelHover: "#181824",
  text: "#c8c8d4",
  textDim: "#5a5a72",
  textBright: "#e8e8f0",
  accent: "#00e87b",
  accentDim: "#00e87b33",
  warn: "#f0a030",
  warnDim: "#f0a03033",
  error: "#f04040",
  blue: "#3090ff",
  blueDim: "#3090ff22",
  purple: "#8855ff",
  mono: "'IBM Plex Mono', 'Fira Code', 'SF Mono', monospace",
  sans: "'DM Sans', 'Nunito Sans', sans-serif",
};

/* ─── STYLES ─────────────────────────────────────────── */
const S = {
  app: {
    background: T.bg,
    color: T.text,
    fontFamily: T.sans,
    height: "100vh",
    display: "flex",
    flexDirection: "column",
    overflow: "hidden",
  },
  global: (
    <style>{`
      .no-scrollbar::-webkit-scrollbar { display: none; }
      .no-scrollbar { -ms-overflow-style: none; scrollbar-width: none; }
      @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
    `}</style>
  ),
  header: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    padding: "0 20px",
    height: "60px",
    borderBottom: `1px solid ${T.panelBorder}`,
    background: T.panel,
    flexShrink: 0,
  },
  headerLeft: {
    display: "flex",
    alignItems: "center",
    gap: 14,
  },
  logo: {
    fontFamily: T.mono,
    fontWeight: 700,
    fontSize: 17,
    color: T.textBright,
    letterSpacing: "0.08em",
    textTransform: "uppercase",
  },
  badge: (color, bg) => ({
    fontFamily: T.mono,
    fontSize: 10,
    fontWeight: 600,
    color,
    background: bg,
    padding: "3px 10px",
    borderRadius: 4,
    letterSpacing: "0.06em",
    textTransform: "uppercase",
  }),
  headerStats: {
    display: "flex",
    gap: 24,
    alignItems: "center",
  },
  stat: {
    display: "flex",
    flexDirection: "column",
    alignItems: "flex-end",
  },
  statLabel: {
    fontFamily: T.mono,
    fontSize: 9,
    color: T.textDim,
    letterSpacing: "0.1em",
    textTransform: "uppercase",
  },
  statValue: {
    fontFamily: T.mono,
    fontSize: 18,
    fontWeight: 700,
    color: T.textBright,
    minWidth: "60px", 
    textAlign: "right",
  },
  headerActions: {
    display: "flex",
    gap: 8,
    alignItems: "center",
  },
  btn: (active) => ({
    fontFamily: T.mono,
    fontSize: 11,
    fontWeight: 600,
    color: active ? T.bg : T.text,
    background: active ? T.accent : "transparent",
    border: `1px solid ${active ? T.accent : T.panelBorder}`,
    borderRadius: 6,
    padding: "7px 16px",
    cursor: "pointer",
    letterSpacing: "0.04em",
    display: "flex",
    alignItems: "center",
    gap: 6,
    transition: "all 0.15s",
  }),
  camStepper: {
    display: "flex",
    alignItems: "center",
    border: `1px solid ${T.panelBorder}`,
    borderRadius: 6,
    background: "transparent",
    height: "28px",
    overflow: "hidden",
  },
  camBtn: {
    background: "transparent",
    border: "none",
    color: T.textDim,
    cursor: "pointer",
    padding: "0 8px",
    height: "100%",
    fontSize: "10px",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    transition: "color 0.2s, background 0.2s",
  },
  grid: {
    display: "grid",
    gridTemplateColumns: "2.2fr 1fr",
    gridTemplateRows: "1.6fr minmax(0, 1fr)",
    gap: 3,
    padding: 3,
    flex: 1,
    overflow: "hidden",
    minHeight: 0,
  },
  panel: {
    background: T.panel,
    border: `1px solid ${T.panelBorder}`,
    borderRadius: 6,
    display: "flex",
    flexDirection: "column",
    overflow: "hidden",
    position: "relative",
    minHeight: 0,
    minWidth: 0,
  },
  panelHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "10px 14px",
    flexShrink: 0,
    whiteSpace: "nowrap",
    overflow: "hidden",
    minHeight: 38,
  },
  panelTitle: {
    fontFamily: T.mono,
    fontSize: 10,
    fontWeight: 700,
    color: T.textDim,
    letterSpacing: "0.12em",
    textTransform: "uppercase",
    whiteSpace: "nowrap",
  },
  panelBody: {
    flex: 1,
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    overflow: "hidden",
    position: "relative",
  },
  scrollable: {
    overflowY: "auto",
    width: "100%",
    height: "100%",
  },
  footer: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "0 20px",
    height: "32px",
    borderTop: `1px solid ${T.panelBorder}`,
    background: T.panel,
    flexShrink: 0,
  },
    footerAction: {
    fontFamily: T.mono,
    fontSize: 10,
    color: T.textDim,
    display: "flex",
    alignItems: "center",
    gap: 6,
    cursor: "pointer",
    padding: "4px 8px",
    borderRadius: 4,
    transition: "color 0.15s",
  },
};

/* ─── 3D POINT CLOUD VIEWER ──────────────────────────── */
const FADE_DURATION_MS = 2000;  // 2 second fade-out for missing objects

function PointCloudViewer({ objects, selectedId, focusObjectId, ghostTargets = [], ghostsEnabled = true, ghostTtl = 30, cameraYaw = 0, virtualYawOffsetRef, recenteringRef, onRecenterDone, creationTs = 0 }) {
  const mountRef = useRef(null);
  const overlayRef = useRef(null);
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const frameRef = useRef(null);
  const objectMeshes = useRef({});
  const fadingMeshes = useRef({});  // Objects in fade-out state with velocity interpolation
  const ghostMeshes = useRef({});
  const objectsRef = useRef(objects);
  const selectedIdRef = useRef(selectedId);
  const focusObjectIdRef = useRef(focusObjectId);
  const ghostsRef = useRef(ghostTargets);
  const ghostsEnabledRef = useRef(ghostsEnabled);
  const ghostTtlRef = useRef(ghostTtl);
  const radiusRef = useRef(5);
  const cameraYawRef = useRef(cameraYaw);
  const creationTsRef = useRef(creationTs);

  useEffect(() => { objectsRef.current = objects; }, [objects]);
  useEffect(() => { selectedIdRef.current = selectedId; }, [selectedId]);
  useEffect(() => { focusObjectIdRef.current = focusObjectId; }, [focusObjectId]);
  useEffect(() => { ghostsRef.current = ghostTargets; }, [ghostTargets]);
  useEffect(() => { ghostsEnabledRef.current = ghostsEnabled; }, [ghostsEnabled]);
  useEffect(() => { ghostTtlRef.current = ghostTtl; }, [ghostTtl]);
  useEffect(() => { cameraYawRef.current = cameraYaw; }, [cameraYaw]);
  useEffect(() => { creationTsRef.current = creationTs; }, [creationTs]);

  useEffect(() => {
    if (!mountRef.current) return;
    const el = mountRef.current;
    const w = el.clientWidth || 640;
    const h = el.clientHeight || 480;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x08080c);
    scene.fog = new THREE.Fog(0x08080c, 8, 30);

    // World group: all world-space objects rotate with inverse camera yaw
    const worldGroup = new THREE.Group();
    scene.add(worldGroup);

    const camera = new THREE.PerspectiveCamera(60, w / h, 0.1, 100);
    camera.position.set(0, 3, 6);

    const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
    renderer.setSize(w, h);
    renderer.setPixelRatio(1);
    el.appendChild(renderer.domElement);

    worldGroup.add(new THREE.GridHelper(10, 20, 0x1a1a2e, 0x111118));

    const zoneMat = (c) => new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0.15 });
    const zoneGeo = (sx, sy, sz) => new THREE.EdgesGeometry(new THREE.BoxGeometry(sx, sy, sz));
    const near = new THREE.LineSegments(zoneGeo(4, 4, 1.5), zoneMat(0x00e87b));
    near.position.set(0, 2, 0.75);
    worldGroup.add(near);
    const mid = new THREE.LineSegments(zoneGeo(6, 4, 1.5), zoneMat(0x3090ff));
    mid.position.set(0, 2, 2.25);
    worldGroup.add(mid);

    scene.add(new THREE.AmbientLight(0x404060, 0.8));
    const dl = new THREE.DirectionalLight(0xffffff, 0.6);
    dl.position.set(5, 8, 5);
    scene.add(dl);

    sceneRef.current = scene;
    cameraRef.current = camera;
    rendererRef.current = renderer;

    // User-controlled camera state (no more auto-rotation)
    let cameraAngle = 0;
    let cameraTilt = 0.3;  // Vertical angle
    let isDragging = false;
    let lastMouseX = 0;
    let lastMouseY = 0;
    let pulseTime = 0;
    const existing = objectMeshes.current;

    // Mouse controls for camera rotation
    const handleMouseDown = (e) => {
      isDragging = true;
      lastMouseX = e.clientX;
      lastMouseY = e.clientY;
    };
    
    const handleMouseMove = (e) => {
      if (!isDragging) return;
      const deltaX = e.clientX - lastMouseX;
      const deltaY = e.clientY - lastMouseY;
      cameraAngle += deltaX * 0.005;
      cameraTilt = Math.max(-0.8, Math.min(1.2, cameraTilt + deltaY * 0.005));
      lastMouseX = e.clientX;
      lastMouseY = e.clientY;
    };
    
    const handleMouseUp = () => {
      isDragging = false;
    };
    
    el.addEventListener("mousedown", handleMouseDown);
    el.addEventListener("mousemove", handleMouseMove);
    el.addEventListener("mouseup", handleMouseUp);
    el.addEventListener("mouseleave", handleMouseUp);

    // Keyboard: Left/Right arrows rotate virtual yaw offset
    const handleKeyDown = (e) => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        if (!virtualYawOffsetRef) return;
        const step = e.shiftKey ? 0.15 : 0.05; // Shift = faster
        virtualYawOffsetRef.current += e.key === "ArrowLeft" ? -step : step;
        // Cancel any active recentering
        if (recenteringRef) recenteringRef.current = false;
      }
    };
    window.addEventListener("keydown", handleKeyDown);

    // Camera focus target (smoothly lerps between origin and focused object)
    let focusTargetX = 0, focusTargetY = 0.5, focusTargetZ = 0;
    const FOCUS_LERP = 0.08; // Smooth follow speed

    const animate = () => {
      frameRef.current = requestAnimationFrame(animate);

      pulseTime += 0.1;
      const r = radiusRef.current;
      
      // Determine focus target: focused object position or origin
      const focId = focusObjectIdRef.current;
      const focObj = focId ? (objectsRef.current || []).find(o => o.track_id === focId) : null;
      let goalX = 0, goalY = 0.5, goalZ = 0;
      if (focObj) {
        const fp = focObj.position;
        const fv = focObj.velocity || {};
        const fNow = Date.now() / 1000;
        const fTs = creationTsRef.current || 0;
        const fDt = fTs > 0 ? Math.min(fNow - fTs, 0.5) : 0;
        goalX = fp.x + (fv.vx || 0) * fDt;
        goalY = (fp.y + (fv.vy || 0) * fDt) + ((focObj.dimensions?.h || 0.3) / 2);
        goalZ = fp.z + (fv.vz || 0) * fDt;
      }
      // Smooth lerp toward goal
      focusTargetX += (goalX - focusTargetX) * FOCUS_LERP;
      focusTargetY += (goalY - focusTargetY) * FOCUS_LERP;
      focusTargetZ += (goalZ - focusTargetZ) * FOCUS_LERP;

      // Camera orbits around the focus target
      camera.position.x = focusTargetX + Math.sin(cameraAngle) * r;
      camera.position.z = focusTargetZ + Math.cos(cameraAngle) * r;
      camera.position.y = focusTargetY + Math.max(1, r * cameraTilt);
      camera.lookAt(focusTargetX, focusTargetY, focusTargetZ);

      const objs = objectsRef.current || [];
      const activeIds = new Set();
      const selId = selectedIdRef.current;

      // Dead reckoning: compute time delta from payload creation to current frame
      const nowSec = Date.now() / 1000;
      const payloadTs = creationTsRef.current || 0;
      const drDt = payloadTs > 0 ? Math.min(nowSec - payloadTs, 0.5) : 0; // Clamp to 500ms max

      const fading = fadingMeshes.current;

      for (const obj of objs) {
        const id = obj.track_id;
        activeIds.add(id);
        const rawPos = obj.position;
        const vel = obj.velocity || {};
        // Forward-extrapolate position using velocity × dt
        const pos = {
          x: rawPos.x + (vel.vx || 0) * drDt,
          y: rawPos.y + (vel.vy || 0) * drDt,
          z: rawPos.z + (vel.vz || 0) * drDt,
        };
        const dims = obj.dimensions || {};
        const bw = dims.w || 0.3;
        const bh = dims.h || 0.3;
        const bd = dims.d || 0.3;
        const isSelected = id === selId;

        // ── Recover fading mesh BEFORE creating new one (prevents orphan wireframes) ──
        if (!existing[id] && fading[id]) {
          existing[id] = fading[id];
          delete existing[id].fadeStart;
          delete existing[id].velocity;
          delete existing[id].position;
          delete fading[id];
          existing[id].wireframe.material.opacity = 0.4;
          existing[id].fillBox.material.opacity = 0.05;
          existing[id].trail.material.opacity = 0.2;
        }

        if (!existing[id]) {
          const color = classColor(obj.class_name);

          const boxGeo = new THREE.BoxGeometry(bw, bh, bd);
          const edges = new THREE.EdgesGeometry(boxGeo);
          const lineMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.8 });
          const wireframe = new THREE.LineSegments(edges, lineMat);
          worldGroup.add(wireframe);
          boxGeo.dispose();

          const fillMat = new THREE.MeshBasicMaterial({
            color, transparent: true, opacity: 0.08, depthWrite: false,
          });
          const fillBox = new THREE.Mesh(new THREE.BoxGeometry(bw, bh, bd), fillMat);
          worldGroup.add(fillBox);

          const trailGeo = new THREE.BufferGeometry();
          const arr = new Float32Array(150 * 3);
          trailGeo.setAttribute("position", new THREE.BufferAttribute(arr, 3));
          trailGeo.setDrawRange(0, 0);
          const trail = new THREE.Line(trailGeo,
            new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.2 }));
          worldGroup.add(trail);

          existing[id] = { wireframe, fillBox, trail, history: [], bw, bh, bd, baseColor: new THREE.Color(color) };
        }

        // ── FIX: rebuild geometry if dimensions changed (track ID reuse after swarm) ──
        const e0 = existing[id];
        if (Math.abs((e0.bw || 0.3) - bw) > 0.01 || Math.abs((e0.bh || 0.3) - bh) > 0.01 || Math.abs((e0.bd || 0.3) - bd) > 0.01) {
          // Rebuild wireframe geometry
          const newBoxGeo = new THREE.BoxGeometry(bw, bh, bd);
          const newEdges = new THREE.EdgesGeometry(newBoxGeo);
          e0.wireframe.geometry.dispose();
          e0.wireframe.geometry = newEdges;
          newBoxGeo.dispose();
          // Rebuild fill box geometry
          e0.fillBox.geometry.dispose();
          e0.fillBox.geometry = new THREE.BoxGeometry(bw, bh, bd);
          e0.bw = bw; e0.bh = bh; e0.bd = bd;
        }

        const e = existing[id];
        const yCenter = pos.y + (e.bh || bh) / 2;
        e.wireframe.position.set(pos.x, yCenter, pos.z);
        e.fillBox.position.set(pos.x, yCenter, pos.z);
        
        // Apply rotation based on heading/orientation (degrees to radians)
        const orientationDeg = obj.orientation_deg || obj.heading_deg || 0;
        const orientationRad = (orientationDeg * Math.PI) / 180;
        e.wireframe.rotation.y = orientationRad;
        e.fillBox.rotation.y = orientationRad;

        if (isSelected) {
          const pulse = (Math.sin(pulseTime) + 1) * 0.5;
          e.wireframe.material.color.setHex(0xffffff);
          e.wireframe.material.opacity = 0.8 + (pulse * 0.2);
          e.fillBox.material.opacity = 0.2 + (pulse * 0.1);
          e.fillBox.material.color.setHex(0xffffff);
        } else {
          e.wireframe.material.color.copy(e.baseColor);
          e.wireframe.material.opacity = 0.4;
          e.fillBox.material.opacity = 0.05;
          e.fillBox.material.color.copy(e.baseColor);
        }

        e.history.push(pos.x, pos.y, pos.z);
        if (e.history.length > 150) e.history.splice(0, 3);
        const attr = e.trail.geometry.getAttribute("position");
        const count = e.history.length / 3;
        for (let i = 0; i < e.history.length; i++) attr.array[i] = e.history[i];
        attr.needsUpdate = true;
        e.trail.geometry.setDrawRange(0, count);
        
        // Store velocity for interpolation if object goes missing
        // Backend sends {vx, vy, vz} — remap to {x, y, z} for interpolation math
        e.lastVelocity = { x: vel.vx || 0, y: vel.vy || 0, z: vel.vz || 0 };
        e.lastPosition = { x: pos.x, y: pos.y, z: pos.z };
        // Store orientation + angular velocity for ghost heading extrapolation
        // Only update when orientation actually changes (rAF@60fps > server@20Hz)
        const prevOrientRad = e.lastOrientationRad ?? orientationRad;
        if (Math.abs(orientationRad - prevOrientRad) > 0.001) {
          const orientDt = (nowSec - (e.lastOrientationTs || nowSec)) || 0.05;
          // Wrap angular delta to [-PI, PI] range for correct arc direction
          let angDelta = orientationRad - prevOrientRad;
          angDelta = ((angDelta + Math.PI) % (2 * Math.PI)) - Math.PI;
          const rawAngVel = angDelta / Math.max(orientDt, 0.02);
          // Clamp to sane range (max ~90°/s) to reject bbox jitter spikes
          const clampedAngVel = Math.max(-1.6, Math.min(1.6, rawAngVel));
          e.angularVelocity = (e.angularVelocity || 0) * 0.9 + clampedAngVel * 0.1; // Heavy EMA smooth
          e.lastOrientationTs = nowSec;
        }
        // Dead zone: if angular velocity is tiny (< ~12°/s), object is going straight — zero it
        if (Math.abs(e.angularVelocity || 0) < 0.2) e.angularVelocity = 0;
        e.lastOrientationRad = orientationRad;
      }

      // Move missing objects to fading state instead of immediate removal
      for (const id of Object.keys(existing)) {
        if (!activeIds.has(parseInt(id))) {
          const e = existing[id];
          // Move to fading with velocity interpolation
          fading[id] = {
            ...e,
            fadeStart: Date.now(),
            velocity: e.lastVelocity || { x: 0, y: 0, z: 0 },
            position: e.lastPosition || { 
              x: e.wireframe.position.x, 
              y: e.wireframe.position.y - (e.bh || 0.3)/2, 
              z: e.wireframe.position.z 
            },
            orientationRad: e.lastOrientationRad || 0,
            angularVelocity: e.angularVelocity || 0,
          };
          delete existing[id];
        }
      }
      
      // Animate fading objects with velocity interpolation and opacity decay
      const now = Date.now();
      for (const id of Object.keys(fading)) {
        const f = fading[id];
        const elapsed = now - f.fadeStart;
        const progress = Math.min(elapsed / FADE_DURATION_MS, 1.0);
        
        if (progress >= 1.0) {
          // Fully faded - remove from world
          f.wireframe.removeFromParent();
          f.fillBox.removeFromParent();
          f.trail.removeFromParent();
          f.wireframe.material.dispose();
          f.fillBox.material.dispose();
          delete fading[id];
          continue;
        }
        
        // Interpolate position using last known velocity (dt in seconds)
        const dt = elapsed / 1000;
        const interpX = f.position.x + f.velocity.x * dt;
        const interpY = f.position.y + f.velocity.y * dt;
        const interpZ = f.position.z + f.velocity.z * dt;
        const yCenter = interpY + f.bh / 2;
        
        f.wireframe.position.set(interpX, yCenter, interpZ);
        f.fillBox.position.set(interpX, yCenter, interpZ);
        
        // Extrapolate orientation: preserve heading angle + arc rotation (capped at ±45°)
        const angExtra = Math.max(-0.785, Math.min(0.785, (f.angularVelocity || 0) * dt));
        const headingRad = (f.orientationRad || 0) + angExtra;
        f.wireframe.rotation.y = headingRad;
        f.fillBox.rotation.y = headingRad;
        
        // Fade opacity from current to 0
        const fadeOpacity = 1 - progress;
        f.wireframe.material.opacity = 0.4 * fadeOpacity;
        f.fillBox.material.opacity = 0.05 * fadeOpacity;
        f.trail.material.opacity = 0.2 * fadeOpacity;
      }
      
      // ── GHOST TARGETS (hibernated entities) ──
      const ghosts = ghostsEnabledRef.current ? (ghostsRef.current || []) : [];
      const ghostTtlVal = ghostTtlRef.current;
      const ghostMap = ghostMeshes.current;
      const activeGhostIds = new Set();
      
      for (const ghost of ghosts) {
        // Skip ghosts older than the configured TTL
        if (ghost.time_since_seen > ghostTtlVal) continue;
        const gid = `ghost_${ghost.entity_id}`;
        activeGhostIds.add(gid);
        const pos = ghost.position;
        const dims = ghost.dimensions || { w: 0.5, h: 1.2, d: 0.4 };
        
        if (!ghostMap[gid]) {
          // Create ghost wireframe with actual object dimensions
          const ghostGeo = new THREE.BoxGeometry(dims.w, dims.h, dims.d);
          const edges = new THREE.EdgesGeometry(ghostGeo);
          const ghostMat = new THREE.LineDashedMaterial({ 
            color: 0x8855ff, 
            transparent: true, 
            opacity: 0.3,
            dashSize: 0.1,
            gapSize: 0.1,
          });
          const ghostWire = new THREE.LineSegments(edges, ghostMat);
          ghostWire.computeLineDistances();
          worldGroup.add(ghostWire);
          ghostGeo.dispose();
          
          ghostMap[gid] = { wireframe: ghostWire, createdAt: Date.now(), dims };
        }
        
        const g = ghostMap[gid];
        // Extrapolate position using velocity (drift ghost along last exit vector)
        const vel = ghost.velocity || {};
        const ghostAge = (Date.now() - g.createdAt) / 1000;
        const gx = pos.x + (vel.vx || 0) * ghostAge * 0.3;  // Damped drift
        const gy = pos.y + (vel.vy || 0) * ghostAge * 0.3;
        const gz = pos.z + (vel.vz || 0) * ghostAge * 0.3;
        g.wireframe.position.set(gx, gy + g.dims.h / 2, gz);
        
        // Compute heading from velocity vector — only for clearly moving objects
        const gvx = vel.vx || 0;
        const gvz = vel.vz || 0;
        const ghostSpeed = Math.sqrt(gvx * gvx + gvz * gvz);
        if (ghostSpeed > 0.3) {
          // atan2(vx, vz) gives heading in XZ plane (Y-up), matching backend convention
          const ghostHeading = Math.atan2(gvx, gvz);
          // Only set on first frame or lerp slowly (prevents flipping)
          if (g.headingLocked === undefined) g.headingLocked = ghostHeading;
          g.wireframe.rotation.y = g.headingLocked;
        }
        
        // Pulsing opacity for ghost appearance (fades as it ages)
        const timeSinceSeen = ghost.time_since_seen || ghostAge;
        const fadeBase = Math.max(0.05, 0.3 - timeSinceSeen * 0.01);
        const pulse = fadeBase + Math.sin(ghostAge * 3) * 0.05;
        g.wireframe.material.opacity = Math.max(0.02, pulse);
      }
      
      // Remove old ghosts
      for (const gid of Object.keys(ghostMap)) {
        if (!activeGhostIds.has(gid)) {
          ghostMap[gid].wireframe.removeFromParent();
          ghostMap[gid].wireframe.material.dispose();
          delete ghostMap[gid];
        }
      }

      // Recenter lerp: smoothly decay virtual yaw offset back to 0
      if (recenteringRef?.current && virtualYawOffsetRef) {
        virtualYawOffsetRef.current *= 0.92;
        if (Math.abs(virtualYawOffsetRef.current) < 0.001) {
          virtualYawOffsetRef.current = 0;
          recenteringRef.current = false;
          onRecenterDone?.();
        }
      }

      // Apply inverse effective yaw (hardware + virtual offset) to world group
      const effectiveYaw = cameraYawRef.current + (virtualYawOffsetRef?.current || 0);
      worldGroup.rotation.y = -effectiveYaw;

      renderer.render(scene, camera);

      // ── Edge indicators for off-screen targets ──
      const overlay = overlayRef.current;
      if (overlay) {
        const ow = el.clientWidth;
        const oh = el.clientHeight;
        if (overlay.width !== ow || overlay.height !== oh) {
          overlay.width = ow; overlay.height = oh;
        }
        const octx = overlay.getContext("2d");
        octx.clearRect(0, 0, ow, oh);

        const invYaw = -effectiveYaw;
        const cosY = Math.cos(invYaw), sinY = Math.sin(invYaw);
        const MARGIN = 24;
        const ARROW = 10;

        for (const obj of objs) {
          const pos = obj.position;
          if (!pos) continue;
          // Apply same worldGroup rotation to get scene-space position
          const wx = pos.x * cosY - pos.z * sinY;
          const wz = pos.x * sinY + pos.z * cosY;
          const wy = (pos.y || 0) + ((obj.dimensions?.h || 0.3) / 2);

          const v = new THREE.Vector3(wx, wy, wz);
          v.project(camera);

          // Behind camera → flip to opposite edge
          if (v.z > 1) { v.x = -v.x; v.y = -v.y; }

          const sx = (v.x * 0.5 + 0.5) * ow;
          const sy = (-v.y * 0.5 + 0.5) * oh;

          // Check if off-screen (with margin)
          if (sx >= MARGIN && sx <= ow - MARGIN && sy >= MARGIN && sy <= oh - MARGIN && v.z <= 1) continue;

          // Clamp to viewport edge
          const cx = ow / 2, cy2 = oh / 2;
          const dx = sx - cx, dy = sy - cy2;
          const angle = Math.atan2(dy, dx);
          const edgeX = Math.max(MARGIN, Math.min(ow - MARGIN, cx + Math.cos(angle) * (ow / 2 - MARGIN)));
          const edgeY = Math.max(MARGIN, Math.min(oh - MARGIN, cy2 + Math.sin(angle) * (oh / 2 - MARGIN)));

          const isSelected = obj.track_id === selId;
          const color = isSelected ? "#ffffff" : classColorCSS(obj.class_name);

          // Draw arrow pointing outward
          octx.save();
          octx.translate(edgeX, edgeY);
          octx.rotate(angle);
          octx.beginPath();
          octx.moveTo(ARROW, 0);
          octx.lineTo(-ARROW * 0.5, -ARROW * 0.6);
          octx.lineTo(-ARROW * 0.5, ARROW * 0.6);
          octx.closePath();
          octx.fillStyle = color + "aa";
          octx.fill();
          octx.strokeStyle = color;
          octx.lineWidth = 1;
          octx.stroke();
          octx.restore();

          // Label next to arrow
          octx.fillStyle = color + "88";
          octx.font = "bold 8px 'IBM Plex Mono', monospace";
          octx.textAlign = "center";
          const dist = Math.sqrt(pos.x * pos.x + pos.z * pos.z).toFixed(1);
          octx.fillText(`${obj.class_name} ${dist}m`, edgeX, edgeY + (edgeY > oh / 2 ? -14 : 16));
        }
      }
    };
    animate();

    const handleResize = () => {
      if (!el) return;
      const nw = el.clientWidth;
      const nh = el.clientHeight;
      if (nw > 0 && nh > 0) {
        camera.aspect = nw / nh;
        camera.updateProjectionMatrix();
        renderer.setSize(nw, nh);
      }
    };
    window.addEventListener("resize", handleResize);

    const handleWheel = (e) => {
      e.preventDefault();
      const delta = e.deltaY * 0.01;
      radiusRef.current = Math.max(2, Math.min(20, radiusRef.current + delta));
    };
    el.addEventListener("wheel", handleWheel, { passive: false });

    return () => {
      cancelAnimationFrame(frameRef.current);
      window.removeEventListener("resize", handleResize);
      window.removeEventListener("keydown", handleKeyDown);
      el.removeEventListener("wheel", handleWheel);
      el.removeEventListener("mousedown", handleMouseDown);
      el.removeEventListener("mousemove", handleMouseMove);
      el.removeEventListener("mouseup", handleMouseUp);
      el.removeEventListener("mouseleave", handleMouseUp);
      // Properly dispose all Three.js objects
      for (const id of Object.keys(objectMeshes.current)) {
        const m = objectMeshes.current[id];
        if (m) {
          m.wireframe?.removeFromParent(); m.fillBox?.removeFromParent(); m.trail?.removeFromParent();
          m.wireframe?.geometry?.dispose(); m.wireframe?.material?.dispose();
          m.fillBox?.geometry?.dispose(); m.fillBox?.material?.dispose();
          m.trail?.geometry?.dispose(); m.trail?.material?.dispose();
        }
        delete objectMeshes.current[id];
      }
      for (const id of Object.keys(fadingMeshes.current)) {
        const f = fadingMeshes.current[id];
        if (f) {
          f.wireframe?.removeFromParent(); f.fillBox?.removeFromParent(); f.trail?.removeFromParent();
          f.wireframe?.geometry?.dispose(); f.wireframe?.material?.dispose();
          f.fillBox?.geometry?.dispose(); f.fillBox?.material?.dispose();
          f.trail?.geometry?.dispose(); f.trail?.material?.dispose();
        }
        delete fadingMeshes.current[id];
      }
      for (const id of Object.keys(ghostMeshes.current)) {
        const g = ghostMeshes.current[id];
        if (g) {
          g.wireframe?.removeFromParent();
          g.wireframe?.geometry?.dispose(); g.wireframe?.material?.dispose();
        }
        delete ghostMeshes.current[id];
      }
      renderer.dispose();
      if (el.contains(renderer.domElement)) el.removeChild(renderer.domElement);
    };
  }, []);

  return (
    <div style={{ width: "100%", height: "100%", background: "#08080c", position: "relative" }}>
      <div ref={mountRef} style={{ width: "100%", height: "100%", position: "absolute", top: 0, left: 0 }} />
      <canvas ref={overlayRef} style={{ width: "100%", height: "100%", position: "absolute", top: 0, left: 0, pointerEvents: "none" }} />
    </div>
  );
}

/* ─── RADAR VIEWER (AWACS WORLD MAP) ─────────────────── */
function RadarViewer({ objects, selectedId, cameraYaw = 0, ghostTargets = [], ghostsEnabled = true, ghostTtl = 30, virtualYawOffsetRef, recenteringRef, onRecenterDone, creationTs = 0 }) {
  const canvasRef = useRef(null);
  const objectsRef = useRef(objects);
  const ghostsRef = useRef(ghostTargets);
  const ghostsEnabledRef = useRef(ghostsEnabled);
  const ghostTtlRef = useRef(ghostTtl);
  const frameRef = useRef(null);
  const rangeRef = useRef(12);
  const selectedIdRef = useRef(selectedId);
  const cameraYawRef = useRef(cameraYaw);
  const creationTsRef = useRef(creationTs);

  useEffect(() => { objectsRef.current = objects; }, [objects]);
  useEffect(() => { selectedIdRef.current = selectedId; }, [selectedId]);
  useEffect(() => { cameraYawRef.current = cameraYaw; }, [cameraYaw]);
  useEffect(() => { ghostsRef.current = ghostTargets; }, [ghostTargets]);
  useEffect(() => { ghostsEnabledRef.current = ghostsEnabled; }, [ghostsEnabled]);
  useEffect(() => { ghostTtlRef.current = ghostTtl; }, [ghostTtl]);
  useEffect(() => { creationTsRef.current = creationTs; }, [creationTs]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const container = canvas.parentElement;

    // Pan state for dragging the map (left-click), rotation state for virtual yaw (right-click)
    let panX = 0, panZ = 0;
    let isDragging = false, isRotating = false, lastMX = 0, lastMY = 0;

    const handleWheel = (e) => {
      e.preventDefault();
      const delta = e.deltaY * 0.02;
      rangeRef.current = Math.max(3, Math.min(80, rangeRef.current + delta));
    };
    const handleContextMenu = (e) => { e.preventDefault(); };
    const handleMouseDown = (e) => {
      if (e.button === 2) { // Right-click = rotate virtual yaw
        isRotating = true;
      } else { // Left-click = pan
        isDragging = true;
      }
      lastMX = e.clientX; lastMY = e.clientY;
    };
    const handleMouseMove = (e) => {
      if (isDragging) {
        const RANGE = rangeRef.current;
        const scale = Math.min(container.clientWidth, container.clientHeight) / (RANGE * 2.2);
        panX += (e.clientX - lastMX) / scale;
        panZ -= (e.clientY - lastMY) / scale;
      }
      if (isRotating && virtualYawOffsetRef) {
        // Horizontal drag → rotate virtual yaw (0.005 rad per pixel)
        virtualYawOffsetRef.current += (e.clientX - lastMX) * 0.005;
        // Stop any active recentering when user manually rotates
        if (recenteringRef) recenteringRef.current = false;
      }
      lastMX = e.clientX; lastMY = e.clientY;
    };
    const handleMouseUp = () => { isDragging = false; isRotating = false; };

    container.addEventListener("wheel", handleWheel, { passive: false });
    container.addEventListener("contextmenu", handleContextMenu);
    container.addEventListener("mousedown", handleMouseDown);
    container.addEventListener("mousemove", handleMouseMove);
    container.addEventListener("mouseup", handleMouseUp);
    container.addEventListener("mouseleave", handleMouseUp);

    const RING_COUNT = 5;
    const FOV_HALF = Math.PI / 4; // 90° total FOV → ±45°
    let pulseTime = 0;

    const draw = () => {
      frameRef.current = requestAnimationFrame(draw);
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w; canvas.height = h;
      }

      pulseTime += 0.05;
      const RANGE = rangeRef.current;
      const cx = w / 2;
      const cy = h / 2;
      const scale = Math.min(w, h) / (RANGE * 2.2);

      // Recenter lerp: smoothly decay virtual yaw offset back to 0
      if (recenteringRef?.current && virtualYawOffsetRef) {
        virtualYawOffsetRef.current *= 0.92;
        if (Math.abs(virtualYawOffsetRef.current) < 0.001) {
          virtualYawOffsetRef.current = 0;
          recenteringRef.current = false;
          onRecenterDone?.();
        }
      }

      // Effective yaw = hardware yaw + virtual manual offset
      const virtualOffset = virtualYawOffsetRef?.current || 0;
      const yaw = cameraYawRef.current + virtualOffset;

      // World-to-screen: world X → screen X, world Z → screen -Y (north = up)
      const worldToScreen = (wx, wz) => [
        cx + (wx + panX) * scale,
        cy - (wz + panZ) * scale,
      ];

      // ── Background ──
      ctx.fillStyle = "#08080c";
      ctx.fillRect(0, 0, w, h);

      // ── Grid lines (world-aligned) ──
      const gridStep = RANGE > 30 ? 10 : RANGE > 10 ? 5 : 2;
      const gridMin = -Math.ceil(RANGE / gridStep) * gridStep;
      const gridMax = Math.ceil(RANGE / gridStep) * gridStep;
      ctx.strokeStyle = "#0e0e18";
      ctx.lineWidth = 1;
      for (let g = gridMin; g <= gridMax; g += gridStep) {
        // Vertical (constant X)
        const [x1, y1] = worldToScreen(g, gridMin);
        const [x2, y2] = worldToScreen(g, gridMax);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        // Horizontal (constant Z)
        const [x3, y3] = worldToScreen(gridMin, g);
        const [x4, y4] = worldToScreen(gridMax, g);
        ctx.beginPath(); ctx.moveTo(x3, y3); ctx.lineTo(x4, y4); ctx.stroke();
      }

      // ── Range rings (centered on camera position at origin) ──
      const [camSx, camSy] = worldToScreen(0, 0);
      for (let i = 1; i <= RING_COUNT; i++) {
        const r = (i / RING_COUNT) * RANGE * scale;
        ctx.beginPath();
        ctx.arc(camSx, camSy, r, 0, Math.PI * 2);
        ctx.strokeStyle = i === RING_COUNT ? "#1e1e2e" : "#141420";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = "#3a3a52";
        ctx.font = "9px 'IBM Plex Mono', monospace";
        ctx.textAlign = "left";
        const labelVal = (RANGE * (i / RING_COUNT)).toFixed(0);
        ctx.fillText(`${labelVal}m`, camSx + r + 4, camSy - 2);
      }

      // ── FOV Cone ──
      // Yaw convention: 0 = looking +Z (up on screen), rotates clockwise
      const fovLeft = yaw - FOV_HALF;
      const fovRight = yaw + FOV_HALF;
      const fovLen = RANGE * scale;

      ctx.save();
      ctx.globalAlpha = 0.06;
      ctx.beginPath();
      ctx.moveTo(camSx, camSy);
      // In screen coords: angle 0 = up = -π/2 in canvas terms
      //   world yaw → screen angle: screenAngle = -(yaw) + π/2... 
      //   Actually: world +Z = screen up, world +X = screen right
      //   So yaw=0 → pointing up, yaw=π/2 → pointing right
      //   Canvas angle: 0 = right, π/2 = down
      //   screenAngle = -π/2 - yaw  (to flip Y and offset)
      const sa = -Math.PI / 2 - yaw; // screen angle for yaw direction
      ctx.arc(camSx, camSy, fovLen, sa + FOV_HALF, sa - FOV_HALF, true);
      ctx.closePath();
      ctx.fillStyle = "#00e87b";
      ctx.fill();
      ctx.restore();

      // FOV edge lines
      ctx.save();
      ctx.globalAlpha = 0.3;
      ctx.strokeStyle = "#00e87b";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      for (const angle of [fovLeft, fovRight]) {
        // World direction → screen delta
        const dx = Math.sin(angle) * fovLen;
        const dz = Math.cos(angle) * fovLen;
        const [ex, ey] = worldToScreen(dx, dz);
        ctx.beginPath();
        ctx.moveTo(camSx, camSy);
        ctx.lineTo(ex, ey);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.restore();

      // ── Camera icon (at origin) ──
      ctx.save();
      ctx.translate(camSx, camSy);
      // Rotate to point in yaw direction (screen: up = -π/2)
      ctx.rotate(-yaw);
      ctx.beginPath();
      ctx.moveTo(0, -8);
      ctx.lineTo(-5, 4);
      ctx.lineTo(5, 4);
      ctx.closePath();
      ctx.fillStyle = "#00e87b44";
      ctx.fill();
      ctx.strokeStyle = "#00e87b";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = "#00e87b88";
      ctx.font = "bold 8px 'IBM Plex Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText("CAM", camSx, camSy + 18);

      // ── Compass ──
      const compassR = Math.min(w, h) * 0.46;
      ctx.fillStyle = "#3a3a5266";
      ctx.font = "bold 9px 'IBM Plex Mono', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("N", cx, cy - compassR);
      ctx.fillText("S", cx, cy + compassR);
      ctx.fillText("E", cx + compassR, cy);
      ctx.fillText("W", cx - compassR, cy);

      // ── Ghost targets (with TTL filtering + fog-of-war edge clamping) ──
      const ghosts = ghostsEnabledRef.current ? (ghostsRef.current || []) : [];
      const ghostTtlVal = ghostTtlRef.current;
      for (const ghost of ghosts) {
        // TTL filter — same as PointCloudViewer
        if (ghost.time_since_seen > ghostTtlVal) continue;
        const gPos = ghost.position;
        if (!gPos) continue;

        // Extrapolate ghost drift
        const vel = ghost.velocity || {};
        const age = ghost.time_since_seen || 0;
        const gwx = gPos.x + (vel.vx || 0) * age * 0.3;
        const gwz = gPos.z + (vel.vz || 0) * age * 0.3;

        let [gx, gy] = worldToScreen(gwx, gwz);

        // ── Fog of War: clamp to radar edge instead of culling ──
        const margin = 14;
        const isOffScreen = gx < margin || gx > w - margin || gy < margin || gy > h - margin;
        if (isOffScreen) {
          // Clamp to edge
          const dx = gx - cx, dy = gy - cy;
          const maxR = Math.min(cx, cy) - margin;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist > 0) {
            const clampR = Math.min(dist, maxR) / dist;
            gx = cx + dx * clampR;
            gy = cy + dy * clampR;
          }
        }

        // Uncertainty radius: grows with time since seen
        // Base 4px + 0.5px per second, caps at ~20px (tactical threshold)
        const uncertaintyR = Math.min(4 + age * 0.5, 20);

        // Draw uncertainty ellipse (fog of war halo)
        if (uncertaintyR > 5) {
          ctx.save();
          ctx.globalAlpha = Math.max(0.04, 0.15 - age * 0.005);
          ctx.beginPath();
          ctx.arc(gx, gy, uncertaintyR, 0, Math.PI * 2);
          ctx.fillStyle = "#8855ff";
          ctx.fill();
          ctx.restore();
        }

        // Fade opacity based on age
        const fadeAlpha = Math.max(0.15, 0.7 - age * 0.02);

        // Ghost icon
        ctx.strokeStyle = `rgba(136,85,255,${(fadeAlpha * 0.8).toFixed(2)})`;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.strokeRect(gx - 4, gy - 4, 8, 8);
        ctx.setLineDash([]);

        // Label
        ctx.fillStyle = `rgba(136,85,255,${(fadeAlpha * 0.6).toFixed(2)})`;
        ctx.font = "7px 'IBM Plex Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(ghost.entity_id, gx, gy - 8);

        // Edge indicator arrow if off-screen
        if (isOffScreen) {
          ctx.save();
          ctx.translate(gx, gy);
          const edgeAngle = Math.atan2(gy - cy, gx - cx);
          ctx.rotate(edgeAngle);
          ctx.fillStyle = `rgba(136,85,255,${(fadeAlpha * 0.5).toFixed(2)})`;
          ctx.beginPath();
          ctx.moveTo(8, 0);
          ctx.lineTo(4, -3);
          ctx.lineTo(4, 3);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }

        // Pop ghost when uncertainty exceeds tactical threshold (10m → ~50px at default scale)
        // This is handled by the TTL filter above — once time_since_seen > ghostTtl,
        // the ghost is scrubbed from the cache entirely.
      }

      // ── Tracked objects (world-space absolute positions + dead reckoning) ──
      const objs = objectsRef.current || [];
      const selId = selectedIdRef.current;

      // Dead reckoning delta for radar
      const nowSec = Date.now() / 1000;
      const payloadTs = creationTsRef.current || 0;
      const drDt = payloadTs > 0 ? Math.min(nowSec - payloadTs, 0.5) : 0;

      for (const obj of objs) {
        const rawPos = obj.position;
        if (!rawPos) continue;
        const vel = obj.velocity || {};
        const pos = {
          x: rawPos.x + (vel.vx || 0) * drDt,
          y: rawPos.y + (vel.vy || 0) * drDt,
          z: rawPos.z + (vel.vz || 0) * drDt,
        };
        let [sx, sy] = worldToScreen(pos.x, pos.z);

        // ── Fog of War: clamp off-screen objects to radar edge ──
        const edgeM = 20;
        const isObjOffScreen = sx < edgeM || sx > w - edgeM || sy < edgeM || sy > h - edgeM;
        if (isObjOffScreen) {
          const dx = sx - cx, dy = sy - cy;
          const maxR = Math.min(cx, cy) - edgeM;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist > 0) {
            const clampR = Math.min(dist, maxR) / dist;
            sx = cx + dx * clampR;
            sy = cy + dy * clampR;
          }
        }

        const isSelected = obj.track_id === selId;
        const colorHex = isSelected ? "#ffffff" : classColorCSS(obj.class_name);
        const dims = obj.dimensions || {};
        const dw = (dims.w || 0.3) * scale;
        const dd = (dims.d || 0.3) * scale;

        // Dim off-screen clamped objects
        if (isObjOffScreen) { ctx.save(); ctx.globalAlpha = 0.4; }

        // Connector line to camera
        if (isSelected) {
          ctx.beginPath();
          ctx.moveTo(camSx, camSy);
          ctx.lineTo(sx, sy);
          ctx.strokeStyle = "#ffffff33";
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // Object bounding rect (oriented by object heading)
        ctx.save();
        ctx.translate(sx, sy);
        const headingRad = ((obj.heading_deg || 0) * Math.PI) / 180;
        ctx.rotate(-headingRad); // rotate box to match heading
        ctx.strokeStyle = colorHex + (isSelected ? "ff" : "88");
        ctx.lineWidth = isSelected ? 2 : 1;
        ctx.strokeRect(-dw / 2, -dd / 2, dw, dd);
        ctx.fillStyle = colorHex + "22";
        ctx.fillRect(-dw / 2, -dd / 2, dw, dd);
        ctx.restore();

        // Center dot
        ctx.beginPath();
        ctx.arc(sx, sy, 3, 0, Math.PI * 2);
        ctx.fillStyle = colorHex;
        ctx.fill();

        // Selection pulse
        if (isSelected) {
          const pulse = (Math.sin(pulseTime * 2) + 1) * 0.5;
          const ringR = 8 + pulse * 4;
          ctx.beginPath();
          ctx.arc(sx, sy, ringR, 0, Math.PI * 2);
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1;
          ctx.stroke();
        }

        // Velocity vector
        if (obj.speed_ms > 0.02) {
          const vLen = Math.min(obj.speed_ms * scale * 0.8, 40);
          // heading_deg: 0=+Z, 90=+X → screen: 0=up, 90=right
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(
            sx + Math.sin(headingRad) * vLen,
            sy - Math.cos(headingRad) * vLen,
          );
          ctx.strokeStyle = colorHex;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }

        // Labels
        ctx.fillStyle = colorHex;
        ctx.font = isSelected ? "bold 10px 'IBM Plex Mono', monospace" : "bold 9px 'IBM Plex Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(obj.class_name, sx, sy - dd / 2 - 8);
        ctx.fillStyle = isSelected ? "#fff" : "#888";
        ctx.font = "8px 'IBM Plex Mono', monospace";
        ctx.fillText(`${pos.z?.toFixed(1)}m`, sx, sy - dd / 2 - 18);

        // Edge indicator arrow for off-screen clamped objects
        if (isObjOffScreen) {
          ctx.restore(); // restore the globalAlpha=0.4 save
          ctx.save();
          ctx.translate(sx, sy);
          const edgeAngle = Math.atan2(sy - cy, sx - cx);
          ctx.rotate(edgeAngle);
          ctx.globalAlpha = 0.6;
          ctx.fillStyle = colorHex;
          ctx.beginPath();
          ctx.moveTo(10, 0);
          ctx.lineTo(5, -4);
          ctx.lineTo(5, 4);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }

      // ── Cross-Camera Entity Links ──
      // When two tracked objects from different cameras share an entity_id
      // (unified by the Re-ID network), draw a dashed connection line and
      // highlight both when either is selected or locked onto.
      {
        // Build entity_id → [{obj, sx, sy}, ...] map from rendered objects
        const entityPositions = {};
        for (const obj of objs) {
          if (!obj.entity_id || !obj.position) continue;
          const cam = obj.source_cam || "cam0";
          const vel = obj.velocity || {};
          const px = obj.position.x + (vel.vx || 0) * drDt;
          const pz = obj.position.z + (vel.vz || 0) * drDt;
          let [esx, esy] = worldToScreen(px, pz);

          // Clamp to radar edge (same as fog-of-war above)
          const edgeM = 20;
          if (esx < edgeM || esx > w - edgeM || esy < edgeM || esy > h - edgeM) {
            const dx2 = esx - cx, dy2 = esy - cy;
            const maxR2 = Math.min(cx, cy) - edgeM;
            const dist2 = Math.sqrt(dx2 * dx2 + dy2 * dy2);
            if (dist2 > 0) {
              const cr = Math.min(dist2, maxR2) / dist2;
              esx = cx + dx2 * cr;
              esy = cy + dy2 * cr;
            }
          }

          if (!entityPositions[obj.entity_id]) entityPositions[obj.entity_id] = [];
          entityPositions[obj.entity_id].push({ obj, sx: esx, sy: esy, cam });
        }

        // Draw connection lines for shared entities across cameras
        for (const [eid, entries] of Object.entries(entityPositions)) {
          // Only link objects from DIFFERENT cameras
          const cams = new Set(entries.map(e => e.cam));
          if (cams.size < 2) continue;

          // Draw dashed line between each pair from different cameras
          for (let a = 0; a < entries.length; a++) {
            for (let b = a + 1; b < entries.length; b++) {
              if (entries[a].cam === entries[b].cam) continue;
              const ea = entries[a], eb = entries[b];
              ctx.save();
              ctx.beginPath();
              ctx.moveTo(ea.sx, ea.sy);
              ctx.lineTo(eb.sx, eb.sy);
              ctx.strokeStyle = "#00e87b55"; // accent green, translucent
              ctx.lineWidth = 1.5;
              ctx.setLineDash([6, 4]);
              ctx.stroke();
              ctx.setLineDash([]);

              // Midpoint label: shared entity ID
              const mx = (ea.sx + eb.sx) / 2;
              const my = (ea.sy + eb.sy) / 2;
              ctx.fillStyle = "#00e87b88";
              ctx.font = "bold 7px 'IBM Plex Mono', monospace";
              ctx.textAlign = "center";
              ctx.fillText(eid, mx, my - 4);
              ctx.restore();
            }
          }

          // If either is selected, pulse-highlight ALL instances
          const isAnySelected = entries.some(e => e.obj.track_id === selId);
          if (isAnySelected) {
            for (const e of entries) {
              if (e.obj.track_id === selId) continue; // already highlighted above
              const pulseR2 = 6 + (Math.sin(pulseTime * 2) + 1) * 0.5 * 4;
              ctx.beginPath();
              ctx.arc(e.sx, e.sy, pulseR2, 0, Math.PI * 2);
              ctx.strokeStyle = "#00e87baa";
              ctx.lineWidth = 1.5;
              ctx.stroke();
            }
          }
        }
      }

      // ── HUD overlay text ──
      ctx.fillStyle = "#3a3a5266";
      ctx.font = "bold 9px 'IBM Plex Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText("AWACS WORLD MAP", 10, 16);
      ctx.fillStyle = "#3a3a5244";
      ctx.font = "8px 'IBM Plex Mono', monospace";
      ctx.fillText(`RANGE: ${RANGE.toFixed(0)}m`, 10, 28);
      const yawDeg = ((yaw * 180 / Math.PI) % 360 + 360) % 360;
      ctx.fillText(`YAW: ${yawDeg.toFixed(0)}°`, 10, 40);
      if (Math.abs(virtualOffset) > 0.01) {
        const voDeg = ((virtualOffset * 180 / Math.PI) % 360 + 360) % 360;
        ctx.fillStyle = "#00e87b55";
        ctx.fillText(`PAN: ${voDeg > 180 ? (voDeg - 360).toFixed(0) : voDeg.toFixed(0)}°`, 10, 52);
      }
      // Right-click hint
      ctx.fillStyle = "#3a3a5222";
      ctx.font = "7px 'IBM Plex Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillText("RIGHT-DRAG: ROTATE VIEW", w - 10, h - 8);
    };

    draw();
    return () => {
      cancelAnimationFrame(frameRef.current);
      container.removeEventListener("wheel", handleWheel);
      container.removeEventListener("contextmenu", handleContextMenu);
      container.removeEventListener("mousedown", handleMouseDown);
      container.removeEventListener("mousemove", handleMouseMove);
      container.removeEventListener("mouseup", handleMouseUp);
      container.removeEventListener("mouseleave", handleMouseUp);
    };
  }, []);

  return (
    <div style={{ width: "100%", height: "100%", background: "#08080c" }}>
      <canvas ref={canvasRef} style={{ width: "100%", height: "100%", display: "block" }} />
    </div>
  );
}

/* ─── CAMERA FEED VIEWER ─────────────────────────────── */
function CameraFeed({ source, connected }) {
  const [error, setError] = useState(false);
  const url = source === "phone"
    ? `${BACKEND}/api/video/phone`
    : `${BACKEND}/api/video/webcam`;

  if (!connected) {
    return (
      <div style={{
        width: "100%", height: "100%", display: "flex", alignItems: "center",
        justifyContent: "center", background: "#08080c", color: T.textDim,
        fontFamily: T.mono, fontSize: 11,
      }}>
        <ScrambleText text="NOT CONNECTED" delay={200} duration={400} />
      </div>
    );
  }

  return (
    <div style={{ width: "100%", height: "100%", background: "#08080c", position: "relative" }}>
      {!error ? (
        <img
          src={url}
          onError={() => setError(true)}
          style={{
            width: "100%", height: "100%", objectFit: "contain",
            display: "block",
          }}
        />
      ) : (
        <div style={{
          width: "100%", height: "100%", display: "flex", flexDirection: "column",
          alignItems: "center", justifyContent: "center", color: T.textDim,
          fontFamily: T.mono, fontSize: 11, gap: 8,
        }}>
          <span style={{ fontSize: 24, opacity: 0.3 }}>◎</span>
          <ScrambleText text={source === "phone" ? "Phone not connected" : "Webcam unavailable"} delay={100} duration={500} />
          <button
            onClick={() => setError(false)}
            style={{
              fontFamily: T.mono, fontSize: 9, color: T.accent, background: T.accentDim,
              border: "none", borderRadius: 4, padding: "4px 12px", cursor: "pointer",
              marginTop: 4,
            }}
          >
            RETRY
          </button>
        </div>
      )}
      <div style={{
        position: "absolute", top: 8, left: 8, fontFamily: T.mono, fontSize: 9,
        color: T.textBright, background: "#000000aa", padding: "2px 8px",
        borderRadius: 3, letterSpacing: "0.06em",
      }}>
        <ScrambleText text={`${source === "phone" ? "iPHONE LiDAR" : "WEBCAM"} — ${error ? "NOT CONNECTED" : "LIVE"}`} delay={500} duration={600} />
      </div>
    </div>
  );
}

/* ─── TABBED VIEWER PANEL ────────────────────────────── */
function ViewerPanel({ objects, connected, system, isFullscreen, onToggleFullscreen, selectedId, focusObjectId, ghostTargets = [], ghostsEnabled = true, onToggleGhosts, ghostTtl = 30, onGhostTtlChange, virtualYawOffsetRef, recenteringRef, isRecentering, onRecenter, onRecenterDone, creationTs = 0 }) {
  const [activeTab, setActiveTab] = useState("3d");
  const [showGhostSettings, setShowGhostSettings] = useState(false);
  const tabs = [
    { id: "3d", label: "3D", icon: "⊡" },
    { id: "radar", label: "RADAR", icon: "◉" },
    { id: "webcam", label: "WEBCAM", icon: "◎" },
    { id: "phone", label: "iPHONE", icon: "◉" },
  ];

  const isLidar = system?.depth_source === "lidar";

  return (
    <div style={{
      ...S.panel,
      ...(isFullscreen ? { gridColumn: "1 / -1", gridRow: "1 / -1" } : {}),
    }}>
      {/* Tab bar */}
      <div style={{
        ...S.panelHeader,
        gap: 2, padding: "6px 10px",
        borderBottom: `1px solid ${T.panelBorder}`,
      }}>
        <div style={{ display: "flex", gap: 2 }}>
          {tabs.map((tab) => {
            const active = activeTab === tab.id;
            const disabled = tab.id === "phone" && !isLidar;
            return (
              <button
                key={tab.id}
                onClick={() => !disabled && setActiveTab(tab.id)}
                style={{
                  fontFamily: T.mono, fontSize: 9, fontWeight: 700,
                  letterSpacing: "0.06em",
                  color: disabled ? T.textDim + "55" : active ? T.bg : T.textDim,
                  background: active ? T.accent : "transparent",
                  border: `1px solid ${active ? T.accent : "transparent"}`,
                  borderRadius: 4, padding: "5px 12px",
                  cursor: disabled ? "not-allowed" : "pointer",
                  transition: "all 0.15s",
                  opacity: disabled ? 0.4 : 1,
                  display: "flex", alignItems: "center", gap: 5,
                }}
              >
                <span style={{ fontSize: 11 }}>{tab.icon}</span>
                {tab.label}
              </button>
            );
          })}
        </div>

        <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textDim }}>
          <ScrambleText 
            text={`${objects.length} tracked${system?.detection_fps ? ` · YOLO ${system.detection_fps}fps` : ""}`} 
            delay={300} 
            duration={500} 
          />
        </span>
      </div>

      {/* Content */}
      <div style={S.panelBody}>
        {activeTab === "3d" && (
          connected && (objects.length > 0 || ghostTargets.length > 0) ? (
            <PointCloudViewer objects={objects} selectedId={selectedId} focusObjectId={focusObjectId} ghostTargets={ghostTargets}
              ghostsEnabled={ghostsEnabled} ghostTtl={ghostTtl} cameraYaw={system?.camera_yaw || 0}
              virtualYawOffsetRef={virtualYawOffsetRef} recenteringRef={recenteringRef} onRecenterDone={onRecenterDone}
              creationTs={creationTs} />
          ) : (
            <div style={{ textAlign: "center", color: T.textDim }}>
              <div style={{
                width: 48, height: 48, border: `2px solid ${T.panelBorder}`,
                borderRadius: 8, margin: "0 auto 12px", display: "flex",
                alignItems: "center", justifyContent: "center", fontSize: 20,
              }}>⊡</div>
              <div style={{ fontFamily: T.mono, fontSize: 11, letterSpacing: "0.08em" }}>
                <ScrambleText text={connected ? "WAITING FOR OBJECTS" : "NO DATA STREAM"} delay={150} duration={500} />
              </div>
              <div style={{ fontFamily: T.mono, fontSize: 9, marginTop: 4 }}>
                <ScrambleText text={connected ? "Point camera at objects" : "Connect to start streaming"} delay={300} duration={500} />
              </div>
            </div>
          )
        )}
        {activeTab === "radar" && (
          connected ? (
            <RadarViewer objects={objects} selectedId={selectedId} cameraYaw={system?.camera_yaw || 0} ghostTargets={ghostTargets}
              ghostsEnabled={ghostsEnabled} ghostTtl={ghostTtl}
              virtualYawOffsetRef={virtualYawOffsetRef} recenteringRef={recenteringRef} onRecenterDone={onRecenterDone}
              creationTs={creationTs} />
          ) : (
            <div style={{ textAlign: "center", color: T.textDim }}>
              <div style={{ fontFamily: T.mono, fontSize: 11 }}>
                <ScrambleText text="NO DATA" delay={150} duration={400} />
              </div>
            </div>
          )
        )}
        {activeTab === "webcam" && <CameraFeed source="webcam" connected={connected} />}
        {activeTab === "phone" && <CameraFeed source="phone" connected={connected} />}

        {/* Fullscreen toggle */}
        <button
          onClick={onToggleFullscreen}
          title={isFullscreen ? "Exit fullscreen" : "Fullscreen"}
          style={{
            position: "absolute", bottom: 36, right: 10, zIndex: 10,
            fontFamily: T.mono, fontSize: 11, fontWeight: 700,
            color: T.textDim, background: "#00000066", backdropFilter: "blur(4px)",
            border: `1px solid ${T.panelBorder}`, borderRadius: 4,
            padding: "5px 8px", cursor: "pointer",
            transition: "color 0.15s, background 0.15s",
            lineHeight: 1,
          }}
          onMouseEnter={(e) => { e.target.style.color = T.textBright; e.target.style.background = "#000000aa"; }}
          onMouseLeave={(e) => { e.target.style.color = T.textDim; e.target.style.background = "#00000066"; }}
        >
          {isFullscreen ? "⊟" : "⊞"}
        </button>

        {/* Recenter button (visible when virtual offset is non-zero) */}
        {(activeTab === "3d" || activeTab === "radar") && (
          <button
            onClick={onRecenter}
            title="Recenter view to physical sensor forward"
            style={{
              position: "absolute", bottom: 36, right: activeTab === "3d" ? 170 : 42, zIndex: 10,
              fontFamily: T.mono, fontSize: 8, fontWeight: 700,
              color: isRecentering ? T.bg : T.accent,
              background: isRecentering ? T.accent : T.accentDim,
              border: `1px solid ${T.accent}`,
              borderRadius: 4, padding: "5px 8px", cursor: "pointer",
              transition: "all 0.2s", lineHeight: 1,
              letterSpacing: "0.06em",
            }}
          >
            ⊕ RECENTER
          </button>
        )}

        {/* Ghost toggle (below fullscreen button) */}
        {activeTab === "3d" && (
          <div style={{ position: "absolute", bottom: 36, right: 42, zIndex: 10, display: "flex", alignItems: "center", gap: 4 }}>
            {showGhostSettings && (
              <div style={{
                background: "#000000cc", backdropFilter: "blur(6px)",
                border: `1px solid ${T.panelBorder}`, borderRadius: 6,
                padding: "6px 10px", display: "flex", alignItems: "center", gap: 8,
              }}>
                <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textDim }}>TTL</span>
                <input
                  type="range" min={5} max={120} value={ghostTtl}
                  onChange={(e) => onGhostTtlChange?.(parseInt(e.target.value))}
                  style={{ width: 60, accentColor: T.purple, height: 3 }}
                />
                <span style={{ fontFamily: T.mono, fontSize: 9, color: T.purple, minWidth: 24, textAlign: "right" }}>{ghostTtl}s</span>
              </div>
            )}
            <button
              onClick={() => setShowGhostSettings(v => !v)}
              title="GhostBB Settings"
              style={{
                fontFamily: T.mono, fontSize: 9, fontWeight: 700,
                color: showGhostSettings ? T.bg : T.textDim,
                background: showGhostSettings ? T.purple : "#00000066",
                backdropFilter: "blur(4px)",
                border: `1px solid ${showGhostSettings ? T.purple : T.panelBorder}`,
                borderRadius: 4, padding: "5px 6px", cursor: "pointer",
                transition: "all 0.15s", lineHeight: 1,
              }}
            >⚙</button>
            <button
              onClick={onToggleGhosts}
              title={ghostsEnabled ? "Hide GhostBB" : "Show GhostBB"}
              style={{
                fontFamily: T.mono, fontSize: 9, fontWeight: 700,
                color: ghostsEnabled ? T.purple : T.textDim,
                background: ghostsEnabled ? `${T.purple}22` : "#00000066",
                backdropFilter: "blur(4px)",
                border: `1px solid ${ghostsEnabled ? T.purple : T.panelBorder}`,
                borderRadius: 4, padding: "5px 6px", cursor: "pointer",
                transition: "all 0.15s", lineHeight: 1,
              }}
            >
              ⬚
            </button>
          </div>
        )}
      </div>

      {/* Footer */}
      <div style={{
        padding: "5px 14px", borderTop: `1px solid ${T.panelBorder}`,
        fontFamily: T.mono, fontSize: 9, color: T.textDim,
        display: "flex", justifyContent: "space-between",
      }}>
        <span>
          <ScrambleText
            text={activeTab === "3d" ? "3D WIREFRAME VIEW" :
                  activeTab === "radar" ? "TACTICAL RADAR — TOP DOWN" :
                  activeTab === "webcam" ? "CAMERA FEED" :
                  "iPHONE LiDAR CAMERA FEED"}
            delay={500} duration={500}
          />
        </span>
        <span style={{ color: isLidar ? T.accent : T.warn }}>
          <ScrambleText text={isLidar ? "⬢ LiDAR" : "◈ AI DEPTH"} delay={600} duration={400} />
        </span>
      </div>
    </div>
  );
}

/* ─── UTILITY ────────────────────────────────────────── */
function classColor(name) {
  const map = {
    person: 0x00e87b, cup: 0x3090ff, bottle: 0xf0a030, chair: 0x8855ff,
    cell_phone: 0xff5577, laptop: 0x55ddff, book: 0xddaa33, mouse: 0xaa55ff,
    car: 0xff3333, truck: 0xff6600, bus: 0xffaa00, motorcycle: 0xffee00,
    bicycle: 0x00ffcc, dog: 0xcc66ff, skateboard: 0x66ccff, "sports ball": 0xff00ff
  };
  return map[name] || 0x888888;
}

function classColorCSS(name) {
  const c = classColor(name);
  return `#${c.toString(16).padStart(6, "0")}`;
}

function formatNum(n, d = 1) {
  return typeof n === "number" ? n.toFixed(d) : "—";
}

/* ─── VELOCITY CONFIGURATION ─────────────────────────── */
const VELOCITY_ALERTS = {
  person: 3.0,      // > 3 m/s (Sprint)
  dog: 8.0,
  car: 20.0,        // > 72 km/h
  truck: 18.0,
  bus: 18.0,
  motorcycle: 25.0,
  bicycle: 10.0,
  skateboard: 8.0,
  bottle: 1.0,      // Rolling fast
  "sports ball": 2.0,
  DEFAULT: 5.0
};

/* ─── UTILITY: SPEED FORMATTER ───────────────────────── */
function formatSpeed(ms, className) {
  if (ms == null) return "—";
  
  // Vehicles -> km/h
  if (["car", "truck", "bus", "motorcycle", "train"].includes(className)) {
    return `${(ms * 3.6).toFixed(1)} km/h`;
  }
  // Light vehicles -> km/h
  if (["bicycle", "skateboard"].includes(className)) {
    return `${(ms * 3.6).toFixed(1)} km/h`;
  }
  // Projectiles/Animals -> m/s
  return `${ms.toFixed(2)} m/s`;
}

/* ─── MINIMIZABLE PANEL WRAPPER ──────────────────────── */
function MPanel({ title, delay = 100, right, children, flex, style = {} }) {
  const [min, setMin] = useState(false);
  return (
    <div style={{ ...S.panel, flex, ...style, ...(min ? { flex: "0 0 auto" } : {}) }}>
      <div style={S.panelHeader}>
        <ScrambleText text={title} delay={delay} duration={500} style={S.panelTitle} />
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {right}
          <button onClick={() => setMin(m => !m)} style={{
            fontFamily: T.mono, fontSize: 10, color: T.textDim, background: "none",
            border: "none", cursor: "pointer", padding: "0 2px", lineHeight: 1,
          }}>{min ? "[+]" : "[-]"}</button>
        </div>
      </div>
      {!min && children}
    </div>
  );
}

/* ─── DATA ROW ──────────────────────────────────────── */
function SRow({ label, value, unit }) {
  return (
    <div style={{
      display: "flex", justifyContent: "space-between", padding: "3px 0",
      borderBottom: `1px solid ${T.panelBorder}22`,
    }}>
      <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textDim, letterSpacing: "0.04em" }}>{label}</span>
      <span style={{ fontFamily: T.mono, fontSize: 11, fontWeight: 700, color: T.textBright }}>
        {value}<span style={{ fontSize: 8, color: T.textDim, marginLeft: 3 }}>{unit}</span>
      </span>
    </div>
  );
}

/* ─── SECTION HEADER ────────────────────────────────── */
function SHead({ icon, label }) {
  return (
    <div style={{
      fontFamily: T.mono, fontSize: 9, fontWeight: 700, color: T.textDim,
      letterSpacing: "0.1em", padding: "6px 0 3px", display: "flex",
      alignItems: "center", gap: 5, borderBottom: `1px solid ${T.panelBorder}`,
    }}>
      <span style={{ fontSize: 11 }}>{icon}</span>{label}
    </div>
  );
}

/* ─── TABBED TELEMETRY PANEL ────────────────────────── */
function TelemetryTabs({ objects, selectedId, data, lockedEntityId, setLockedEntityId }) {
  const [tab, setTab] = useState("host");
  const prevSelRef = useRef(selectedId);

  // Auto-switch to TGT when selection changes
  useEffect(() => {
    if (selectedId != null && prevSelRef.current !== selectedId) setTab("tgt");
    prevSelRef.current = selectedId;
  }, [selectedId]);

  const telem = data?.telemetry ?? {};
  const accel = telem.accelerometer ?? {};
  const gyro = telem.gyroscope ?? {};
  const pose = telem.device_pose ?? {};
  const gps = telem.gps ?? {};
  const sys = data?.system ?? {};
  const scene = data?.scene ?? {};
  const selected = objects.find(o => o.track_id === selectedId) || (objects.length > 0 ? objects[0] : null);

  const tabs = [
    { id: "host", label: "HOST" },
    { id: "tgt", label: "TGT" },
    { id: "sys", label: "SYS" },
  ];

  return (
    <div style={{ ...S.panel, flex: 1, gridColumn: "1", gridRow: "2" }}>
      {/* Tab bar */}
      <div style={{
        display: "flex", alignItems: "center", padding: "4px 8px",
        borderBottom: `1px solid ${T.panelBorder}`, gap: 2, flexShrink: 0,
      }}>
        {tabs.map(t => (
          <button key={t.id} onClick={() => setTab(t.id)} style={{
            fontFamily: T.mono, fontSize: 9, fontWeight: 700, letterSpacing: "0.06em",
            color: tab === t.id ? T.bg : T.textDim,
            background: tab === t.id ? T.accent : "transparent",
            border: `1px solid ${tab === t.id ? T.accent : "transparent"}`,
            borderRadius: 3, padding: "3px 10px", cursor: "pointer",
            transition: "all 0.12s",
          }}>
            {t.label}
          </button>
        ))}
        <span style={{ marginLeft: "auto", fontFamily: T.mono, fontSize: 8, color: T.textDim }}>
          {telem.update_rate ?? 0} Hz
        </span>
      </div>

      <div className="no-scrollbar" style={{
        ...S.panelBody, ...S.scrollable,
        alignItems: "flex-start", padding: "4px 10px",
      }}>
        {/* ── HOST TAB: IMU / GPS ── */}
        {tab === "host" && (
          <div style={{ width: "100%" }}>
            <SHead icon="⊕" label="ACCELEROMETER" />
            <SRow label="X-AXIS" value={formatNum(accel.x, 4)} unit="m/s²" />
            <SRow label="Y-AXIS" value={formatNum(accel.y, 4)} unit="m/s²" />
            <SRow label="Z-AXIS" value={formatNum(accel.z, 4)} unit="m/s²" />
            <SRow label="MAGNITUDE" value={formatNum(Math.sqrt((accel.x||0)**2+(accel.y||0)**2+(accel.z||0)**2),4)} unit="m/s²" />

            <SHead icon="◎" label="GYROSCOPE" />
            <SRow label="PITCH" value={formatNum(gyro.pitch, 3)} unit="°/s" />
            <SRow label="ROLL" value={formatNum(gyro.roll, 3)} unit="°/s" />
            <SRow label="YAW" value={formatNum(gyro.yaw, 3)} unit="°/s" />

            <SHead icon="⊡" label="DEVICE POSE" />
            <SRow label="X" value={formatNum(pose.x, 4)} unit="m" />
            <SRow label="Y" value={formatNum(pose.y, 4)} unit="m" />
            <SRow label="Z" value={formatNum(pose.z, 4)} unit="m" />

            <SHead icon="◉" label="GPS LOCATION" />
            <SRow label="LATITUDE" value={formatNum(gps.lat, 7)} unit="°" />
            <SRow label="LONGITUDE" value={formatNum(gps.lon, 7)} unit="°" />
            <SRow label="ALTITUDE" value={formatNum(gps.alt, 1)} unit="m" />
          </div>
        )}

        {/* ── TGT TAB: Target Stats + Velocity ── */}
        {tab === "tgt" && (
          <div style={{ width: "100%" }}>
            {selected ? (
              <>
                <div style={{
                  fontFamily: T.mono, fontSize: 10, color: T.accent, marginBottom: 6,
                  display: "flex", alignItems: "center", gap: 6,
                }}>
                  <span style={{ width: 6, height: 6, borderRadius: "50%", background: classColorCSS(selected.class_name) }} />
                  {selected.class_name} #{selected.track_id}
                  {selected.track_id === selectedId && <span style={{ fontSize: 8, color: T.textDim }}>(SEL)</span>}
                </div>

                <SHead icon="⊕" label="POSITION" />
                <SRow label="X" value={formatNum(selected.position?.x, 4)} unit="m" />
                <SRow label="Y" value={formatNum(selected.position?.y, 4)} unit="m" />
                <SRow label="Z" value={formatNum(selected.position?.z, 4)} unit="m" />

                <SHead icon="◎" label="MOTION" />
                <SRow label="SPEED" value={formatSpeed(selected.speed_ms, selected.class_name)} unit="" />
                <SRow label="SCENE AVG" value={formatSpeed(scene.avg_scene_speed, "avg")} unit="" />
                <SRow label="HEADING" value={formatNum(selected.heading_deg, 1)} unit="°" />
                <SRow label="ACCEL" value={formatNum(selected.acceleration_ms2, 4)} unit="m/s²" />
                <SRow label="STATE" value={selected.movement_state ?? "—"} unit="" />

                <SHead icon="∿" label="VELOCITY MONITOR" />
                <VelocitySliders objects={objects} selectedId={selectedId} />

                <SHead icon="⌖" label="IDENTITY LOCK" />
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "4px 0", marginBottom: 8 }}>
                  <button 
                    disabled={!selected.entity_id}
                    onClick={() => setLockedEntityId(lockedEntityId === selected.entity_id ? null : selected.entity_id)}
                    style={{
                      fontFamily: T.mono, fontSize: 9, fontWeight: 700, letterSpacing: "0.05em",
                      color: lockedEntityId === selected.entity_id ? T.bg : (selected.entity_id ? T.accent : T.textDim),
                      background: lockedEntityId === selected.entity_id ? T.accent : "transparent",
                      border: `1px solid ${selected.entity_id ? T.accent : T.panelBorder}`,
                      borderRadius: 4, padding: "4px 10px", cursor: selected.entity_id ? "pointer" : "not-allowed",
                      transition: "all 0.15s"
                    }}
                  >
                    {lockedEntityId === selected.entity_id ? "UNLOCK ENTITY" : "ENGAGE LOCK-ON"}
                  </button>
                  <span style={{ fontFamily: T.mono, fontSize: 8, color: T.textDim }}>
                    {selected.entity_id ? `E-ID: ${selected.entity_id}` : "NO ENTITY DATA"}
                  </span>
                </div>

                <SHead icon="⊡" label="PATH ANALYSIS" />
                <SRow label="DISTANCE" value={formatNum(selected.distance_traveled_m, 3)} unit="m" />
                <SRow label="DISPLACE" value={formatNum(selected.displacement_m, 3)} unit="m" />
                <SRow label="EFFICNCY" value={formatNum(selected.path_efficiency, 3)} unit="" />
                <SRow label="DURATION" value={formatNum(selected.duration_s, 1)} unit="s" />
              </>
            ) : (
              <div style={{ textAlign: "center", color: T.textDim, fontFamily: T.mono, fontSize: 11, padding: 20, width: "100%" }}>
                <ScrambleText text="No target selected" delay={100} duration={400} />
              </div>
            )}
          </div>
        )}

        {/* ── SYS TAB: Network only ── */}
        {tab === "sys" && (
          <div style={{ width: "100%" }}>
            <SHead icon="◉" label="NETWORK" />
            <SRow label="WS PORT" value="8000" unit="" />
            <SRow label="CLIENTS" value="1" unit="" />
            <SRow label="PROTOCOL" value="WSS" unit="" />
            <SRow label="DEPTH" value={sys.depth_source?.toUpperCase() ?? "—"} unit="" />
            <SRow label="LEVEL" value={String(sys.level ?? 0)} unit="" />
          </div>
        )}
      </div>
    </div>
  );
}

/* ─── VELOCITY SLIDERS (inside TGT tab) ─────────────── */
function VelocitySliders({ objects, selectedId }) {
  const show = selectedId
    ? objects.filter(o => o.track_id === selectedId)
    : objects.slice(0, 4);
  const maxSpeed = Math.max(0.01, ...objects.map(o => o.speed_ms ?? 0));
  if (!show.length) return null;

  return (
    <div style={{ padding: "2px 0" }}>
      {show.map(obj => {
        const pct = Math.min(((obj.speed_ms ?? 0) / maxSpeed) * 100, 100);
        const color = classColorCSS(obj.class_name);
        return (
          <div key={obj.track_id} style={{ marginBottom: 5 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontFamily: T.mono, fontSize: 8, marginBottom: 2 }}>
              <span style={{ color: T.textDim }}>{obj.class_name} #{obj.track_id}</span>
              <span style={{ color: T.textBright, fontWeight: 700 }}>{formatSpeed(obj.speed_ms, obj.class_name)}</span>
            </div>
            <div style={{ height: 3, background: T.bg, borderRadius: 2, overflow: "hidden" }}>
              <div style={{
                width: `${pct}%`, height: "100%",
                background: `linear-gradient(90deg, ${color}44, ${color})`,
                borderRadius: 2, transition: "width 0.2s",
              }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

/* ─── EVENT LOG (scrolling terminal) ─────────────────── */
function EventLogPanel({ log, flex }) {
  const endRef = useRef(null);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [log]);

  return (
    <MPanel title="SYSTEM LOGS" delay={300} flex={flex}>
      <div style={{
        ...S.panelBody, alignItems: "flex-start", overflowY: "auto",
        justifyContent: "flex-start", width: "100%", padding: "6px 10px"
      }} className="no-scrollbar">
        <div style={{
          fontFamily: T.mono, fontSize: 9, color: T.textDim, width: "100%",
          lineHeight: 1.5,
        }}>
          {(!log || !log.length) ? (
            <div style={{ opacity: 0.5 }}>Waiting for events...</div>
          ) : (
            log.slice(-100).map((line, i) => (
              <div key={i} style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                {line}
              </div>
            ))
          )}
          <div ref={endRef} />
        </div>
      </div>
    </MPanel>
  );
}

/* ─── EVENT LOGGER HOOK ──────────────────────────────── */
function useEventLogger(data, connected, selectedId) {
  const [log, setLog] = useState([]);
  const prevRef = useRef({
    connected: false,
    ids: new Set(),
    objCache: {},          // track_id → last known object data (for loss context)
    entityMap: {},         // track_id → entity_id (detect Re-ID assignments)
    ghostIds: new Set(),   // entity_ids currently in fog of war
    sel: null,
    lastCheck: 0,
    alertCooldowns: {},
    depthSource: null,
    classesSeen: new Set(),
    milestoneHit: 0,       // highest active-count milestone reached
    totalEverSeen: 0,      // highest total-ever milestone reached
    fpsWarned: false,
  });

  const addLog = useCallback((msg, type = "info") => {
    const ts = new Date().toLocaleTimeString("en-US", { hour12: false });
    const prefix = { warn: "WARN", sys: "SYS ", reid: "REID" }[type] || "TRK ";
    const color = { warn: T.warn, sys: T.blue, reid: "#c084fc" }[type] || T.accent;
    const entry = (
      <span>
        <span style={{ color: T.textDim }}>[{ts}]</span>{" "}
        <span style={{ color, fontWeight: 700 }}>{prefix}</span> :: {msg}
      </span>
    );
    setLog(prev => [...prev.slice(-99), entry]);
  }, []);

  useEffect(() => {
    const now = Date.now();
    const currentObjs = data?.objects || [];
    const currentIds = new Set(currentObjs.map(o => o.track_id));
    const prevIds = prevRef.current.ids;
    const scene = data?.scene;
    const system = data?.system;

    // ── 1. Connection ──
    if (connected && !prevRef.current.connected) {
      addLog("CONNECTION ESTABLISHED", "sys");
      const src = system?.depth_source;
      if (src === "lidar") addLog("LIDAR DEPTH ONLINE — Level 2", "sys");
      else if (src === "midas") addLog("MiDaS DEPTH ACTIVE — Level 1", "sys");
      else addLog("MOCK SIMULATION ACTIVE — Level 0", "sys");
    }
    if (!connected && prevRef.current.connected) addLog("CONNECTION LOST — SIGNAL TERMINATED", "warn");

    // ── 2. Depth source change (mid-session upgrade / downgrade) ──
    if (system?.depth_source && prevRef.current.depthSource &&
        system.depth_source !== prevRef.current.depthSource) {
      addLog(`DEPTH SOURCE: ${prevRef.current.depthSource.toUpperCase()} → ${system.depth_source.toUpperCase()}`, "sys");
    }
    if (system?.depth_source) prevRef.current.depthSource = system.depth_source;

    // ── 3. Track acquisition / loss (enriched) ──
    if (now - prevRef.current.lastCheck > 200) {
      for (const id of currentIds) {
        if (!prevIds.has(id)) {
          const o = currentObjs.find(ob => ob.track_id === id);
          const cls = (o?.class_name || "unk").toUpperCase();
          const eid = o?.entity_id ? ` (${o.entity_id})` : "";
          const range = o?.position?.z != null ? ` at ${o.position.z.toFixed(1)}m` : "";
          const cam = o?.source_cam && o.source_cam !== "cam0" ? ` [${o.source_cam}]` : "";
          addLog(`ACQUIRED ${cls} #${id}${eid}${range}${cam}`);
        }
      }
      for (const id of prevIds) {
        if (!currentIds.has(id)) {
          const prev = prevRef.current.objCache[id];
          const cls = (prev?.class_name || "unk").toUpperCase();
          const dur = prev?.duration_s ? ` ${prev.duration_s.toFixed(0)}s tracked` : "";
          const dist = prev?.distance_traveled_m ? ` ${prev.distance_traveled_m.toFixed(1)}m traveled` : "";
          const sep = dur && dist ? "," : "";
          const detail = (dur || dist) ? ` —${dur}${sep}${dist}` : "";
          addLog(`LOST ${cls} #${id}${detail}`, "warn");
        }
      }
      prevRef.current.lastCheck = now;
      prevRef.current.ids = currentIds;
    }

    // Cache current objects for next-frame loss context
    const cache = {};
    currentObjs.forEach(o => { cache[o.track_id] = o; });
    prevRef.current.objCache = cache;

    // ── 4. Re-ID entity resolution ──
    currentObjs.forEach(obj => {
      if (!obj.entity_id) return;
      const prevEid = prevRef.current.entityMap[obj.track_id];
      if (!prevEid) {
        addLog(`ENTITY RESOLVED: #${obj.track_id} → ${obj.entity_id} (${obj.class_name})`, "reid");
      } else if (prevEid !== obj.entity_id) {
        addLog(`RE-ID: #${obj.track_id} reassigned ${prevEid} → ${obj.entity_id}`, "reid");
      }
      prevRef.current.entityMap[obj.track_id] = obj.entity_id;
    });
    // Prune stale entity map entries
    for (const tid of Object.keys(prevRef.current.entityMap)) {
      if (!currentIds.has(Number(tid))) delete prevRef.current.entityMap[tid];
    }

    // ── 5. Ghost target events (fog of war) ──
    const ghosts = data?.ghost_targets || [];
    const curGhostIds = new Set(ghosts.map(g => g.entity_id || `t${g.track_id}`));
    const prevGhosts = prevRef.current.ghostIds;
    for (const gid of curGhostIds) {
      if (!prevGhosts.has(gid)) {
        const g = ghosts.find(h => (h.entity_id || `t${h.track_id}`) === gid);
        const cls = (g?.class_name || "unk").toUpperCase();
        const reason = g?.loss_reason ? ` (${g.loss_reason})` : "";
        addLog(`GHOST ${cls} ${gid} — ${reason}`, "sys");
      }
    }
    for (const gid of prevGhosts) {
      if (!curGhostIds.has(gid)) {
        addLog(`GHOST ${gid} — cleared from fog`, "sys");
      }
    }
    prevRef.current.ghostIds = curGhostIds;

    // ── 6. Selection ──
    if (selectedId && selectedId !== prevRef.current.sel) {
      const obj = currentObjs.find(o => o.track_id === selectedId);
      const cls = (obj?.class_name || "unk").toUpperCase();
      const eid = obj?.entity_id ? ` (${obj.entity_id})` : "";
      addLog(`TARGET LOCKED: ${cls} #${selectedId}${eid}`, "sys");
    }

    // ── 7. Velocity alerts (enriched with formatted speed) ──
    currentObjs.forEach(obj => {
      const limit = VELOCITY_ALERTS[obj.class_name] || VELOCITY_ALERTS.DEFAULT;
      const lastAlert = prevRef.current.alertCooldowns[obj.track_id] || 0;
      if (obj.speed_ms > limit && (now - lastAlert > 2000)) {
        const spd = formatSpeed(obj.speed_ms, obj.class_name);
        addLog(`VELOCITY: ${obj.class_name} #${obj.track_id} at ${spd} (limit ${limit} m/s)`, "warn");
        prevRef.current.alertCooldowns[obj.track_id] = now;
      }
    });

    // ── 8. Scene density milestones ──
    const activeCount = scene?.total_objects_active || 0;
    const densityMilestones = [10, 25, 50, 100, 250, 500];
    for (const m of densityMilestones) {
      if (activeCount >= m && prevRef.current.milestoneHit < m) {
        addLog(`DENSITY MILESTONE: ${activeCount} active targets`, "sys");
        prevRef.current.milestoneHit = m;
      }
    }
    // Reset if count drops significantly
    if (activeCount < prevRef.current.milestoneHit / 2) {
      prevRef.current.milestoneHit = densityMilestones.filter(m => m <= activeCount).pop() || 0;
    }

    // ── 9. Cumulative tracking milestones ──
    const totalEver = scene?.total_objects_ever || 0;
    const everMilestones = [50, 100, 250, 500, 1000];
    for (const m of everMilestones) {
      if (totalEver >= m && prevRef.current.totalEverSeen < m) {
        addLog(`CUMULATIVE: ${totalEver} objects tracked lifetime`, "sys");
        prevRef.current.totalEverSeen = m;
      }
    }

    // ── 10. New class type detection ──
    if (prevRef.current.connected) {
      currentObjs.forEach(obj => {
        if (!prevRef.current.classesSeen.has(obj.class_name)) {
          prevRef.current.classesSeen.add(obj.class_name);
          addLog(`NEW CLASS: ${obj.class_name.toUpperCase()} detected`, "sys");
        }
      });
    } else {
      // Seed classes on first connect without logging each one
      currentObjs.forEach(obj => prevRef.current.classesSeen.add(obj.class_name));
    }

    // ── 11. FPS degradation warning ──
    if (scene?.fps && scene.fps < 10 && !prevRef.current.fpsWarned) {
      addLog(`LOW FPS: ${scene.fps.toFixed(0)} fps — performance degraded`, "warn");
      prevRef.current.fpsWarned = true;
    }
    if (scene?.fps && scene.fps >= 15) prevRef.current.fpsWarned = false;

    prevRef.current.connected = connected;
    prevRef.current.sel = selectedId;
  }, [data, connected, selectedId, addLog]);

  return log;
}

/* ─── OBJECT LIST PANEL ──────────────────────────────── */
function ObjectListPanel({ objects, selectedId, onSelect, focusObjectId, onFocus }) {
  if (!objects?.length) return (
    <div style={{ padding: 20, textAlign: "center", color: T.textDim, fontFamily: T.mono, fontSize: 11 }}>
      <div style={{ fontSize: 24, marginBottom: 4, opacity: 0.3 }}>⊘</div>
      <ScrambleText text="NO OBJECTS" delay={200} duration={400} />
    </div>
  );

  return (
    <div className="no-scrollbar" style={{ ...S.scrollable, padding: "4px 8px" }}>
      {objects.map((obj) => {
        const isSelected = obj.track_id === selectedId;
        const speedDisplay = formatSpeed(obj.speed_ms, obj.class_name);
        
        return (
          <div 
            key={obj.track_id} 
            onClick={() => onSelect(isSelected ? null : obj.track_id)}
            style={{
              display: "flex", alignItems: "center", gap: 10,
              padding: "6px 8px", borderRadius: 4, marginBottom: 2,
              background: isSelected ? T.panelHover : T.bg, 
              border: `1px solid ${isSelected ? T.accent : T.panelBorder}`,
              cursor: "pointer",
              transition: "all 0.15s",
            }}
          >
            <span style={{ width: 8, height: 8, borderRadius: "50%", flexShrink: 0, background: classColorCSS(obj.class_name) }} />
            <div style={{ flex: 1, minWidth: 0 }}>
              <div style={{ fontFamily: T.mono, fontSize: 11, fontWeight: 700, color: isSelected ? T.accent : T.textBright, display: "flex", justifyContent: "space-between" }}>
                <span>{obj.class_name} #{obj.track_id}</span>
                <span style={{ color: T.textDim, fontWeight: 400 }}>{speedDisplay}</span>
                <button
                  onClick={(e) => { e.stopPropagation(); onFocus?.(focusObjectId === obj.track_id ? null : obj.track_id); }}
                  title={focusObjectId === obj.track_id ? "Unfollow" : "Focus camera"}
                  style={{
                    background: "none", border: "none", cursor: "pointer", padding: "0 2px",
                    fontSize: 11, lineHeight: 1, color: focusObjectId === obj.track_id ? T.accent : T.textDim,
                    opacity: focusObjectId === obj.track_id ? 1 : 0.5,
                    transition: "all 0.15s",
                    flexShrink: 0,
                  }}
                >
                  {focusObjectId === obj.track_id ? "👁" : "—"}
                </button>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

/* ─── CLASS BREAKDOWN ────────────────────────────────── */
function ClassBreakdown({ scene }) {
  const classes = scene?.objects_by_class ?? {};
  const entries = Object.entries(classes);
  if (!entries.length) return null;
  const total = entries.reduce((s, [, v]) => s + v, 0) || 1;

  return (
    <div className="no-scrollbar" style={{ ...S.scrollable, padding: "4px 14px" }}>
      {entries.map(([name, count]) => (
        <div key={name} style={{ marginBottom: 6 }}>
          <div style={{
            display: "flex", justifyContent: "space-between",
            fontFamily: T.mono, fontSize: 10, marginBottom: 3,
          }}>
            <span style={{ color: classColorCSS(name) }}>{name}</span>
            <span style={{ color: T.textDim }}>{count}</span>
          </div>
          <div style={{
            height: 3, background: T.bg, borderRadius: 2, overflow: "hidden",
          }}>
            <div style={{
              width: `${(count / total) * 100}%`, height: "100%",
              background: classColorCSS(name), borderRadius: 2,
              transition: "width 0.3s",
            }} />
          </div>
        </div>
      ))}
    </div>
  );
}

/* ─── LOGO COMPONENT (Geometric Build) ─────────────── */
function VellumLogo({ size = 28, color = "#000000" }) {
  return (
    <svg 
      width={size} 
      height={size} 
      viewBox="0 0 100 100" 
      fill="none" 
      stroke={color} 
      strokeWidth="5" 
      strokeLinecap="round" 
      strokeLinejoin="round"
      xmlns="http://www.w3.org/2000/svg"
    >
      {/* Outer Circle */}
      <circle cx="50" cy="50" r="44" />
      {/* Horizontal Line */}
      <path d="M 6 50 L 94 50" />
      {/* Vertical Line (Center Cross) */}
      <path d="M 50 40 L 50 60" strokeLinecap="square"/>
      {/* Eye/Lens Curves */}
      <path d="M 6 50 Q 50 -10 94 50" />
      <path d="M 6 50 Q 50 110 94 50" />
    </svg>
  );
}

/* ─── ACCESS PORTAL COMPONENT ────────────────────────── */
function AccessPortal({ onUnlock }) {
  const [pin, setPin] = useState("");
  const [error, setError] = useState(false);
  const [loading, setLoading] = useState(false);

  const handleUnlock = (e) => {
    e.preventDefault();
    setLoading(true);
    
    // Fake network delay for "tactical" feel
    setTimeout(() => {
      if (pin === (import.meta.env.VITE_ACCESS_PIN || "")) {
        onUnlock();
      } else {
        setError(true);
        setLoading(false);
        setPin("");
      }
    }, 800);
  };

  return (
    <div style={{
      width: "100vw", height: "100vh", background: "#050508",
      display: "flex", flexDirection: "column", alignItems: "center",
      justifyContent: "center", color: T.textBright, fontFamily: T.mono,
      zIndex: 9999, position: "fixed", top: 0, left: 0
    }}>
      <div style={{ marginBottom: 40, opacity: error ? 0.5 : 1, transition: "opacity 0.2s" }}>
        <VellumLogo size={120} color={error ? T.error : T.textBright} />
      </div>

      <div style={{ marginBottom: 24, textAlign: "center" }}>
        <div style={{ fontSize: 24, fontWeight: 700, letterSpacing: "0.2em", marginBottom: 8 }}>
          VELLUM
        </div>
        <div style={{ fontSize: 10, color: T.textDim, letterSpacing: "0.15em" }}>
          SENSOR FUSION ENVIROMENT
        </div>
      </div>

      <form onSubmit={handleUnlock} style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 16 }}>
        <div style={{ position: "relative" }}>
          <input 
            type="password" 
            value={pin}
            onChange={(e) => { setPin(e.target.value); setError(false); }}
            placeholder="ACCESS CODE"
            maxLength={4}
            autoFocus
            style={{
              background: "transparent", border: `1px solid ${error ? T.error : T.panelBorder}`,
              borderRadius: 4, padding: "10px 20px", color: T.textBright,
              fontFamily: T.mono, fontSize: 14, textAlign: "center",
              letterSpacing: "0.5em", width: 200, outline: "none",
              transition: "border-color 0.2s"
            }}
          />
          {error && (
            <div style={{ 
              position: "absolute", top: "100%", left: 0, width: "100%", 
              textAlign: "center", color: T.error, fontSize: 9, marginTop: 8 
            }}>
              INVALID CREDENTIALS
            </div>
          )}
        </div>

        <button 
          type="submit" 
          disabled={loading || pin.length < 4}
          style={{
            background: loading ? T.textDim : T.accent, 
            color: T.bg, border: "none", borderRadius: 4,
            padding: "10px 30px", fontFamily: T.mono, fontSize: 11,
            fontWeight: 700, cursor: loading ? "wait" : "pointer",
            opacity: pin.length < 4 ? 0 : 1, pointerEvents: pin.length < 4 ? "none" : "auto",
            transition: "all 0.3s", letterSpacing: "0.1em"
          }}
        >
          {loading ? "AUTHENTICATING..." : "ENTER SYSTEM"}
        </button>
      </form>

      <div style={{ position: "absolute", bottom: 40, fontSize: 9, color: T.textDim }}>
        RESTRICTED ACCESS // LEVEL 4 CLEARANCE
      </div>
    </div>
  );
}

/* ─── STRESS TEST COMMAND BOX (MOCK MODE ONLY) ──────── */
function StressCommandBox() {
  const [commands, setCommands] = useState({});
  const [selected, setSelected] = useState("");
  const [status, setStatus] = useState(null); // {text, color, ts}
  const [open, setOpen] = useState(false);
  // Swarm-specific inputs
  const [swarmCount, setSwarmCount] = useState(150);
  const [swarmDuration, setSwarmDuration] = useState(10);
  const [swarmScene, setSwarmScene] = useState("all");
  const SCENE_OPTIONS = [
    { value: "all", label: "ALL" },
    { value: "outdoor", label: "OUTDOOR" },
    { value: "traffic", label: "TRAFFIC" },
  ];

  // Fetch available commands once
  useEffect(() => {
    fetch("/api/stress/commands")
      .then(r => r.json())
      .then(d => {
        if (d.commands && Object.keys(d.commands).length) {
          setCommands(d.commands);
          setSelected(Object.keys(d.commands)[0]);
        }
      })
      .catch(() => {});
  }, []);

  const fire = async () => {
    if (!selected) return;
    setStatus({ text: "FIRING...", color: T.warn, ts: Date.now() });
    try {
      const body = { command: selected };
      if (selected === "swarm") {
        body.count = Math.max(1, Math.min(500, Number(swarmCount) || 150));
        body.duration = Math.max(1, Math.min(120, Number(swarmDuration) || 10));
        body.scene = swarmScene;
      }
      const r = await fetch("/api/stress", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const d = await r.json();
      if (d.status === "ok") {
        setStatus({ text: `✓ ${selected.toUpperCase()}`, color: T.accent, ts: Date.now() });
      } else {
        setStatus({ text: d.message || "BUSY", color: T.error, ts: Date.now() });
      }
    } catch {
      setStatus({ text: "FAILED", color: T.error, ts: Date.now() });
    }
  };

  // Auto-clear status after 4s
  useEffect(() => {
    if (!status) return;
    const id = setTimeout(() => setStatus(null), 4000);
    return () => clearTimeout(id);
  }, [status?.ts]);

  const cmdKeys = Object.keys(commands);
  if (!cmdKeys.length) return null;

  return (
    <div style={{ position: "relative", display: "flex", alignItems: "center", gap: 6 }}>
      <span style={{ fontFamily: T.mono, fontSize: 9, color: T.purple, fontWeight: 700 }}>⚡ STRESS</span>

      {/* Dropdown trigger */}
      <div
        onClick={() => setOpen(v => !v)}
        style={{
          fontFamily: T.mono, fontSize: 10, color: T.textBright,
          background: T.bg, border: `1px solid ${open ? T.purple : T.panelBorder}`,
          borderRadius: 4, padding: "3px 8px", cursor: "pointer",
          minWidth: 100, userSelect: "none",
          transition: "border-color 0.15s",
        }}
      >
        {commands[selected]?.label || selected} ▾
      </div>

      {/* Dropdown list */}
      {open && (
        <div style={{
          position: "absolute", bottom: "calc(100% + 4px)", left: 50,
          background: T.panel, border: `1px solid ${T.panelBorder}`,
          borderRadius: 6, padding: 4, zIndex: 200, minWidth: 240,
          boxShadow: "0 -8px 32px #00000088",
        }}>
          {cmdKeys.map(k => (
            <div
              key={k}
              onClick={() => { setSelected(k); setOpen(false); }}
              style={{
                fontFamily: T.mono, fontSize: 10, padding: "5px 8px",
                cursor: "pointer", borderRadius: 4,
                color: k === selected ? T.purple : T.text,
                background: k === selected ? `${T.purple}18` : "transparent",
                transition: "background 0.1s",
              }}
              onMouseEnter={e => e.currentTarget.style.background = `${T.purple}18`}
              onMouseLeave={e => e.currentTarget.style.background = k === selected ? `${T.purple}18` : "transparent"}
            >
              <span style={{ fontWeight: 700 }}>{commands[k].label}</span>
              <span style={{ color: T.textDim, marginLeft: 8, fontSize: 9 }}>{commands[k].desc}</span>
            </div>
          ))}
        </div>
      )}

      {/* Swarm parameters (inline inputs when swarm is selected) */}
      {selected === "swarm" && (
        <>
          {/* Scene preset selector */}
          <div style={{ display: "flex", alignItems: "center", gap: 3 }}>
            {SCENE_OPTIONS.map(opt => (
              <button
                key={opt.value}
                onClick={() => setSwarmScene(opt.value)}
                style={{
                  fontFamily: T.mono, fontSize: 8, fontWeight: 700,
                  color: swarmScene === opt.value ? T.bg : T.textDim,
                  background: swarmScene === opt.value ? T.purple : "transparent",
                  border: `1px solid ${swarmScene === opt.value ? T.purple : T.panelBorder}`,
                  borderRadius: 3, padding: "2px 6px", cursor: "pointer",
                  transition: "all 0.15s",
                }}
              >
                {opt.label}
              </button>
            ))}
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 3 }}>
            <span style={{ fontFamily: T.mono, fontSize: 8, color: T.textDim }}>N</span>
            <input
              type="number"
              min={1} max={500}
              value={swarmCount}
              onChange={e => setSwarmCount(e.target.value)}
              onClick={e => e.stopPropagation()}
              style={{
                fontFamily: T.mono, fontSize: 10, color: T.textBright,
                background: T.bg, border: `1px solid ${T.panelBorder}`,
                borderRadius: 3, padding: "2px 4px", width: 48,
                outline: "none", textAlign: "center",
              }}
              onFocus={e => e.target.style.borderColor = T.purple}
              onBlur={e => e.target.style.borderColor = T.panelBorder}
            />
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 3 }}>
            <span style={{ fontFamily: T.mono, fontSize: 8, color: T.textDim }}>SEC</span>
            <input
              type="number"
              min={1} max={120}
              value={swarmDuration}
              onChange={e => setSwarmDuration(e.target.value)}
              onClick={e => e.stopPropagation()}
              style={{
                fontFamily: T.mono, fontSize: 10, color: T.textBright,
                background: T.bg, border: `1px solid ${T.panelBorder}`,
                borderRadius: 3, padding: "2px 4px", width: 40,
                outline: "none", textAlign: "center",
              }}
              onFocus={e => e.target.style.borderColor = T.purple}
              onBlur={e => e.target.style.borderColor = T.panelBorder}
            />
          </div>
        </>
      )}

      {/* Fire button */}
      <button
        onClick={fire}
        style={{
          fontFamily: T.mono, fontSize: 9, fontWeight: 700,
          color: T.bg, background: T.purple,
          border: "none", borderRadius: 4,
          padding: "4px 10px", cursor: "pointer",
          transition: "opacity 0.15s",
        }}
        onMouseEnter={e => e.currentTarget.style.opacity = "0.8"}
        onMouseLeave={e => e.currentTarget.style.opacity = "1"}
      >
        RUN
      </button>

      {/* Status flash */}
      {status && (
        <span style={{
          fontFamily: T.mono, fontSize: 9, fontWeight: 700,
          color: status.color, marginLeft: 4,
          animation: "blink 0.6s ease-in-out 1",
        }}>
          {status.text}
        </span>
      )}
    </div>
  );
}

/* ─── VIDEO REPLAY BUTTON (MOCK MODE ONLY) ──────────── */
function VideoReplayButton() {
  const [state, setState] = useState("idle"); // idle, uploading, active
  const [info, setInfo] = useState(null);      // {filename, resolution, fps, frames}
  const fileRef = useRef(null);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setState("uploading");
    setInfo(null);

    const form = new FormData();
    form.append("file", file);

    try {
      const r = await fetch("/api/video/upload_mock", { method: "POST", body: form });
      const d = await r.json();
      if (d.status === "ok") {
        setState("active");
        setInfo(d);
      } else {
        console.error("[Replay]", d.message);
        setState("idle");
      }
    } catch (err) {
      console.error("[Replay] Upload failed:", err);
      setState("idle");
    }
    // Reset input so same file can be re-uploaded
    if (fileRef.current) fileRef.current.value = "";
  };

  const handleStop = async () => {
    try {
      await fetch("/api/video/stop_replay", { method: "POST" });
      console.log("[Video Replay] Stopped active replay.");
    } catch {}
    setState("idle");
    setInfo(null);
  };

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
      <input
        ref={fileRef}
        type="file"
        accept="video/*"
        style={{ display: "none" }}
        onChange={handleUpload}
      />

      {state === "idle" && (
        <button
          onClick={() => fileRef.current?.click()}
          style={{
            fontFamily: T.mono, fontSize: 9, fontWeight: 700,
            color: T.textBright, background: "transparent",
            border: `1px solid ${T.panelBorder}`,
            borderRadius: 4, padding: "3px 8px", cursor: "pointer",
            transition: "all 0.15s",
          }}
          onMouseEnter={e => { e.currentTarget.style.borderColor = T.blue; e.currentTarget.style.color = T.blue; }}
          onMouseLeave={e => { e.currentTarget.style.borderColor = T.panelBorder; e.currentTarget.style.color = T.textBright; }}
        >
          ▶ REPLAY
        </button>
      )}

      {state === "uploading" && (
        <span style={{
          fontFamily: T.mono, fontSize: 9, fontWeight: 700, color: T.warn,
          animation: "blink 0.6s ease-in-out infinite",
        }}>
          UPLOADING...
        </span>
      )}

      {state === "active" && (
        <>
          <span style={{ fontFamily: T.mono, fontSize: 8, color: T.blue, fontWeight: 700 }}>
            ▶ {info?.filename?.slice(0, 18) || "REPLAY"}
          </span>
          <span style={{ fontFamily: T.mono, fontSize: 8, color: T.textDim }}>
            {info?.resolution} {info?.fps}fps
          </span>
          <button
            onClick={handleStop}
            style={{
              fontFamily: T.mono, fontSize: 8, fontWeight: 700,
              color: T.error, background: "transparent",
              border: `1px solid ${T.error}40`,
              borderRadius: 3, padding: "2px 6px", cursor: "pointer",
              transition: "all 0.15s",
            }}
            onMouseEnter={e => { e.currentTarget.style.background = `${T.error}20`; }}
            onMouseLeave={e => { e.currentTarget.style.background = "transparent"; }}
          >
            ■ STOP
          </button>
        </>
      )}
    </div>
  );
}

/* ─── TARGET ACQUISITION OVERLAY ─────────────────────── */
function TargetAcquisitionOverlay({ onClose }) {
  const [step, setStep] = useState("input"); // input, drawing, scanning, training, done, error
  const [className, setClassName] = useState("");
  const [progress, setProgress] = useState(0);
  const [log, setLog] = useState([]);
  const [jobId, setJobId] = useState(null);
  const [captureCount, setCaptureCount] = useState(0);
  const [drawnBbox, setDrawnBbox] = useState(null); // [x1, y1, x2, y2]
  const [isDrawing, setIsDrawing] = useState(false);
  const [drawStart, setDrawStart] = useState(null);
  const [drawEnd, setDrawEnd] = useState(null);
  
  const samplesRequired = 30;
  const captureIntervalRef = useRef(null);
  const pollIntervalRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  const addLog = (msg) => setLog(prev => [...prev.slice(-50), `> ${msg}`]);

  // Cleanup intervals on unmount
  useEffect(() => {
    return () => {
      if (captureIntervalRef.current) clearInterval(captureIntervalRef.current);
      if (pollIntervalRef.current) clearInterval(pollIntervalRef.current);
    };
  }, []);

  // Draw rectangle on canvas overlay
  useEffect(() => {
    if (step !== "drawing" || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    
    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Draw current selection
    if (drawStart && drawEnd) {
      const x = Math.min(drawStart.x, drawEnd.x);
      const y = Math.min(drawStart.y, drawEnd.y);
      const w = Math.abs(drawEnd.x - drawStart.x);
      const h = Math.abs(drawEnd.y - drawStart.y);
      
      // Semi-transparent overlay outside the box
      ctx.fillStyle = "rgba(0, 0, 0, 0.5)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.clearRect(x, y, w, h);
      
      // Draw box border
      ctx.strokeStyle = "#00e87b";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 5]);
      ctx.strokeRect(x, y, w, h);
      
      // Draw corner markers
      ctx.fillStyle = "#00e87b";
      const markerSize = 8;
      ctx.fillRect(x - markerSize/2, y - markerSize/2, markerSize, markerSize);
      ctx.fillRect(x + w - markerSize/2, y - markerSize/2, markerSize, markerSize);
      ctx.fillRect(x - markerSize/2, y + h - markerSize/2, markerSize, markerSize);
      ctx.fillRect(x + w - markerSize/2, y + h - markerSize/2, markerSize, markerSize);
    } else if (drawnBbox) {
      // Show confirmed bbox
      const [x1, y1, x2, y2] = drawnBbox;
      ctx.fillStyle = "rgba(0, 0, 0, 0.5)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.clearRect(x1, y1, x2 - x1, y2 - y1);
      ctx.strokeStyle = "#00e87b";
      ctx.lineWidth = 3;
      ctx.setLineDash([]);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
  }, [step, drawStart, drawEnd, drawnBbox]);

  const handleMouseDown = (e) => {
    if (step !== "drawing") return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    setIsDrawing(true);
    setDrawStart({ x, y });
    setDrawEnd({ x, y });
    setDrawnBbox(null);
  };

  const handleMouseMove = (e) => {
    if (!isDrawing || step !== "drawing") return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(e.clientX - rect.left, rect.width));
    const y = Math.max(0, Math.min(e.clientY - rect.top, rect.height));
    setDrawEnd({ x, y });
  };

  const handleMouseUp = () => {
    if (!isDrawing || !drawStart || !drawEnd) return;
    setIsDrawing(false);
    
    // Calculate final bbox (ensure positive width/height)
    const x1 = Math.round(Math.min(drawStart.x, drawEnd.x));
    const y1 = Math.round(Math.min(drawStart.y, drawEnd.y));
    const x2 = Math.round(Math.max(drawStart.x, drawEnd.x));
    const y2 = Math.round(Math.max(drawStart.y, drawEnd.y));
    
    // Minimum size check
    if (x2 - x1 > 20 && y2 - y1 > 20) {
      setDrawnBbox([x1, y1, x2, y2]);
      addLog(`REGION SELECTED: ${x2-x1}x${y2-y1} pixels`);
    } else {
      addLog("BOX TOO SMALL. DRAW A LARGER REGION.");
    }
    
    setDrawStart(null);
    setDrawEnd(null);
  };

  const goToDrawStep = (e) => {
    e.preventDefault();
    if (!className.trim()) return;
    setStep("drawing");
    addLog(`CLASS: ${className.toUpperCase()}`);
    addLog("DRAW A BOX AROUND YOUR TARGET OBJECT");
  };

  const startAcquisition = async () => {
    if (!drawnBbox) {
      addLog("ERROR: NO REGION SELECTED");
      return;
    }
    
    setStep("scanning");
    addLog(`INITIALIZING ACQUISITION FOR: ${className.toUpperCase()}`);
    
    try {
      // Create training job
      const res = await fetch(`${BACKEND}/api/train_custom`, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ action: "create", class_name: className, samples_required: samplesRequired })
      });
      const job = await res.json();
      if (job.status === "error") throw new Error(job.message);
      
      setJobId(job.job_id);
      addLog(`JOB CREATED: ${job.job_id}`);
      addLog(`CAPTURING ${samplesRequired} SAMPLES FROM SELECTED REGION...`);
      
      // Start automatic capture using the USER-DRAWN bbox
      let capturedFrames = 0;
      captureIntervalRef.current = setInterval(async () => {
        if (capturedFrames >= samplesRequired) {
          clearInterval(captureIntervalRef.current);
          return;
        }
        
        try {
          const captureRes = await fetch(`${BACKEND}/api/train_custom`, {
            method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ action: "capture", job_id: job.job_id, bbox: drawnBbox })
          });
          const result = await captureRes.json();
          if (result.status === "ok") {
            capturedFrames = result.samples;
            setCaptureCount(capturedFrames);
            setProgress((capturedFrames / samplesRequired) * 50);
            addLog(`FRAME ${capturedFrames}/${samplesRequired} CAPTURED`);
            
            if (capturedFrames >= samplesRequired) {
              clearInterval(captureIntervalRef.current);
              startTraining(job.job_id);
            }
          }
        } catch (err) {
          addLog(`CAPTURE ERROR: ${err.message}`);
        }
      }, 500);
      
    } catch(err) {
      addLog(`ERROR: ${err.message}`);
      setStep("error");
    }
  };

  const startTraining = async (jid) => {
    setStep("training");
    addLog("DATASET COMPLETE. INITIATING TRANSFER LEARNING...");
    
    try {
      // Start training
      await fetch(`${BACKEND}/api/train_custom`, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ action: "start", job_id: jid })
      });
      
      // Poll for training progress
      pollIntervalRef.current = setInterval(async () => {
        try {
          const res = await fetch(`${BACKEND}/api/train_custom`, {
            method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ action: "status", job_id: jid })
          });
          const status = await res.json();
          
          if (status.status === "training") {
            const trainingProgress = 50 + (status.epochs_completed / status.epochs_total) * 50;
            setProgress(trainingProgress);
            if (status.epochs_completed % 10 === 0) {
              addLog(`EPOCH ${status.epochs_completed}/${status.epochs_total} | LOSS: ${status.loss.toFixed(4)}`);
            }
          } else if (status.status === "complete") {
            clearInterval(pollIntervalRef.current);
            setProgress(100);
            setStep("done");
            addLog(`TRAINING COMPLETE! mAP: ${(status.mAP * 100).toFixed(1)}%`);
            addLog(`MODEL SAVED: ${status.model_path}`);
            addLog("RELOADING DETECTION MODEL...");
            setTimeout(onClose, 3000);
          } else if (status.status === "failed") {
            clearInterval(pollIntervalRef.current);
            setStep("error");
            addLog(`TRAINING FAILED: ${status.error_message}`);
          }
        } catch (err) {
          addLog(`POLL ERROR: ${err.message}`);
        }
      }, 2000);
      
    } catch(err) {
      addLog(`TRAINING ERROR: ${err.message}`);
      setStep("error");
    }
  };

  const skipToDemo = async () => {
    // For demo: simulate the process without real API
    setStep("scanning");
    addLog(`DEMO MODE: SIMULATING ${className.toUpperCase()} ACQUISITION`);
    
    for(let i = 1; i <= 20; i++) {
      setProgress((i/20) * 50);
      setCaptureCount(i);
      addLog(`CAPTURED FRAME ${i}/20... [OK]`);
      await new Promise(r => setTimeout(r, 100));
    }
    
    setStep("training");
    addLog("INITIATING NEURAL COMPILATION...");
    
    for(let i = 0; i <= 50; i++) {
      setProgress(50 + i);
      if (i % 10 === 0) addLog(`EPOCH ${i} | LOSS: ${(0.5 - i * 0.008).toFixed(4)}`);
      await new Promise(r => setTimeout(r, 100));
    }
    
    setStep("done");
    addLog("MODEL COMPILED. READY FOR DEPLOYMENT.");
    setTimeout(onClose, 2500);
  };

  return (
    <div style={{
      position: "fixed", top:0, left:0, width:"100vw", height:"100vh",
      background: "#08080cdd", backdropFilter: "blur(6px)", zIndex: 1000,
      display: "flex", alignItems: "center", justifyContent: "center",
      fontFamily: T.mono, color: T.textBright
    }}>
      <div style={{
        background: T.panel, border: `1px solid ${T.accent}`,
        borderRadius: 8, padding: 24, width: step === "drawing" ? 680 : 440,
        boxShadow: `0 0 40px ${T.accentDim}`,
        transition: "width 0.3s ease"
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderBottom: `1px solid ${T.panelBorder}`, paddingBottom: 12, marginBottom: 20 }}>
          <span style={{ fontSize: 14, fontWeight: 700, letterSpacing: "0.1em", color: T.accent }}>
            <ScrambleText text="TARGET ACQUISITION" />
          </span>
          <button onClick={onClose} style={{ background: "none", border: "none", color: T.textDim, cursor: "pointer", fontSize: 16 }}>✕</button>
        </div>
        
        {step === "input" && (
          <form onSubmit={goToDrawStep} style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div>
              <div style={{ fontSize: 10, color: T.textDim, marginBottom: 8, letterSpacing: "0.05em" }}>
                ENTER NEW CLASSIFICATION LABEL:
              </div>
              <input 
                autoFocus
                type="text" 
                value={className} 
                onChange={e => setClassName(e.target.value)} 
                placeholder="e.g. tactical_backpack"
                style={{
                  width: "100%", background: T.bg, border: `1px solid ${T.panelBorder}`,
                  color: T.textBright, padding: "10px 12px", fontFamily: T.mono,
                  fontSize: 12, borderRadius: 4, outline: "none"
                }}
              />
            </div>
            <div style={{ fontSize: 9, color: T.textDim, lineHeight: 1.5 }}>
              Next, you'll draw a box around your target object in the camera feed.
              Then we'll capture {samplesRequired} training frames and fine-tune the model.
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              <button type="submit" disabled={!className} style={{
                flex: 1, background: className ? T.accent : T.textDim, color: T.bg,
                border: "none", padding: "10px", borderRadius: 4,
                fontFamily: T.mono, fontWeight: 700, cursor: className ? "pointer" : "not-allowed",
                letterSpacing: "0.1em", transition: "background 0.2s"
              }}>
                CONTINUE TO DRAW BOX
              </button>
              <button type="button" onClick={skipToDemo} disabled={!className} style={{
                background: "transparent", color: className ? T.textDim : T.bg,
                border: `1px solid ${T.panelBorder}`, padding: "10px 12px", borderRadius: 4,
                fontFamily: T.mono, fontSize: 9, cursor: className ? "pointer" : "not-allowed",
              }}>
                DEMO
              </button>
            </div>
          </form>
        )}

        {step === "drawing" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div style={{ fontSize: 10, color: T.accent, letterSpacing: "0.1em" }}>
              DRAW A BOX AROUND: {className.toUpperCase()}
            </div>
            
            {/* Video feed with canvas overlay for drawing */}
            <div style={{ position: "relative", width: 640, height: 480, background: T.bg, borderRadius: 4, overflow: "hidden" }}>
              <img 
                ref={videoRef}
                src={`${BACKEND}/api/video/webcam`}
                alt="Camera Feed"
                style={{ width: "100%", height: "100%", objectFit: "cover" }}
              />
              <canvas
                ref={canvasRef}
                width={640}
                height={480}
                style={{ 
                  position: "absolute", top: 0, left: 0, 
                  cursor: isDrawing ? "crosshair" : "crosshair",
                  userSelect: "none"
                }}
                onMouseDown={handleMouseDown}
                onMouseMove={handleMouseMove}
                onMouseUp={handleMouseUp}
                onMouseLeave={handleMouseUp}
              />
              
              {/* Instructions overlay */}
              {!drawnBbox && !isDrawing && (
                <div style={{
                  position: "absolute", top: "50%", left: "50%", transform: "translate(-50%, -50%)",
                  background: "rgba(0,0,0,0.7)", padding: "12px 20px", borderRadius: 4,
                  fontSize: 11, color: T.textBright, textAlign: "center", pointerEvents: "none"
                }}>
                  CLICK AND DRAG TO DRAW A BOX<br/>
                  <span style={{ fontSize: 9, color: T.textDim }}>around the object you want to train</span>
                </div>
              )}
            </div>
            
            {/* Control buttons */}
            <div style={{ display: "flex", gap: 8, justifyContent: "space-between" }}>
              <button 
                onClick={() => { setDrawnBbox(null); setDrawStart(null); setDrawEnd(null); }}
                style={{
                  background: "transparent", color: T.textDim,
                  border: `1px solid ${T.panelBorder}`, padding: "8px 16px", borderRadius: 4,
                  fontFamily: T.mono, fontSize: 9, cursor: "pointer"
                }}
              >
                CLEAR BOX
              </button>
              <button 
                onClick={startAcquisition}
                disabled={!drawnBbox}
                style={{
                  background: drawnBbox ? T.accent : T.textDim, color: T.bg,
                  border: "none", padding: "8px 20px", borderRadius: 4,
                  fontFamily: T.mono, fontWeight: 700, fontSize: 10,
                  cursor: drawnBbox ? "pointer" : "not-allowed",
                  letterSpacing: "0.1em"
                }}
              >
                START CAPTURE ({samplesRequired} FRAMES)
              </button>
            </div>
            
            {/* Log */}
            <div className="no-scrollbar" style={{ 
              background: T.bg, border: `1px solid ${T.panelBorder}`, borderRadius: 4,
              height: 60, padding: 8, overflowY: "auto", fontSize: 9, color: T.textDim,
              display: "flex", flexDirection: "column", gap: 2
            }}>
              {log.map((l, i) => <div key={i}>{l}</div>)}
            </div>
          </div>
        )}

        {(step === "scanning" || step === "training" || step === "done" || step === "error") && (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div style={{ fontSize: 10, color: step === "error" ? "#ff4444" : T.accent, letterSpacing: "0.1em" }}>
              {step === "scanning" ? `PHASE 1: SPATIAL CAPTURE (${captureCount}/${samplesRequired})` : 
               step === "training" ? "PHASE 2: NEURAL COMPILATION" : 
               step === "done" ? "ACQUISITION COMPLETE" : "ACQUISITION FAILED"}
            </div>
            
            {/* Progress Bar */}
            <div style={{ height: 6, background: T.bg, borderRadius: 3, overflow: "hidden" }}>
              <div style={{ 
                height: "100%", width: `${progress}%`, 
                background: step === "error" ? "#ff4444" : T.accent,
                transition: "width 0.2s linear" 
              }} />
            </div>
            
            {/* Terminal Log */}
            <div className="no-scrollbar" style={{ 
              background: T.bg, border: `1px solid ${T.panelBorder}`, borderRadius: 4,
              height: 150, padding: 8, overflowY: "auto", fontSize: 9, color: T.textDim,
              display: "flex", flexDirection: "column", gap: 4
            }}>
              {log.map((l, i) => <div key={i}>{l}</div>)}
            </div>
            
            {step === "error" && (
              <button onClick={onClose} style={{
                background: T.accent, color: T.bg, border: "none", padding: "8px 16px",
                borderRadius: 4, fontFamily: T.mono, fontWeight: 700, cursor: "pointer"
              }}>
                CLOSE
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

/* ─── MAIN APP ───────────────────────────────────────── */
export default function App() {
  const [locked, setLocked] = useState(!!import.meta.env.VITE_ACCESS_PIN); // Login State — set VITE_ACCESS_PIN to enable
  const [data, setData] = useState(null);
  const [connected, setConnected] = useState(false);
  const [wsStatus, setWsStatus] = useState("DISCONNECTED");
  const [hudEnabled, setHudEnabled] = useState(false);
  const [targetInput, setTargetInput] = useState("");
  const [activeTarget, setActiveTarget] = useState(null);
  const [viewerFullscreen, setViewerFullscreen] = useState(false);
  const [showTargetHelper, setShowTargetHelper] = useState(false);
  const [camIndex, setCamIndex] = useState(0);
  
  // New States
  const [selectedId, setSelectedId] = useState(null); 
  const [focusObjectId, setFocusObjectId] = useState(null);
  const [lockedEntityId, setLockedEntityId] = useState(null);
  const [showTrainingUI, setShowTrainingUI] = useState(false);
  const [ghostsEnabled, setGhostsEnabled] = useState(true);
  const [ghostTtl, setGhostTtl] = useState(30);
  
  const wsRef = useRef(null);
  const reconnectRef = useRef(null);
  const [uptime, setUptime] = useState("00:00:00");

  // Virtual yaw offset for manual panning (ref for zero-rerender hot path)
  const virtualYawOffsetRef = useRef(0);
  const recenteringRef = useRef(false);
  const [isRecentering, setIsRecentering] = useState(false);

  // Event Logger Hook
  const eventLog = useEventLogger(data, connected, selectedId);

  // Uptime Timer
  useEffect(() => {
    const start = Date.now();
    const t = setInterval(() => {
      const diff = Math.floor((Date.now() - start) / 1000);
      const h = Math.floor(diff / 3600).toString().padStart(2, "0");
      const m = Math.floor((diff % 3600) / 60).toString().padStart(2, "0");
      const s = (diff % 60).toString().padStart(2, "0");
      setUptime(`${h}:${m}:${s}`);
    }, 1000);
    return () => clearInterval(t);
  }, []);

// Auto-unlock if the locked entity completely vanishes from both active and ghost lists
  useEffect(() => {
    if (lockedEntityId && data) {
      const activeObjs = data.objects || [];
      const ghostObjs = data.ghost_targets || [];
      
      const stillExists = activeObjs.some(o => o.entity_id === lockedEntityId) || 
                          ghostObjs.some(g => g.entity_id === lockedEntityId);
                          
      if (!stillExists) {
        setLockedEntityId(null);
        setSelectedId(null);
      }
    }
  }, [data, lockedEntityId]);

  // API calls
  const toggleHud = async () => {
    const next = !hudEnabled;
    try {
      await fetch(`${BACKEND}/api/hud`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: next }),
      });
      setHudEnabled(next);
    } catch {}
  };

  const setTarget = async (t) => {
    try {
      await fetch(`${BACKEND}/api/target`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target: t || "" }),
      });
      setActiveTarget(t || null);
    } catch {}
  };

  const changeCam = async (delta) => {
    let newIdx = camIndex + delta;
    if (newIdx < 0) newIdx = 0;
    if (newIdx > 5) newIdx = 5;
    setCamIndex(newIdx);
    await fetch(`${BACKEND}/api/webcam/index`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ index: newIdx }),
    });
  };

  const connect = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.onerror = null;
      wsRef.current.close();
      wsRef.current = null;
    }

    try {
      const ws = new WebSocket(WS_URL);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;
      setWsStatus("CONNECTING");

      ws.onopen = () => {
        setConnected(true);
        setWsStatus("CONNECTED");
        clearTimeout(reconnectRef.current);
      };

      ws.onmessage = (e) => {
        try {
          const decoded = (e.data instanceof ArrayBuffer)
            ? msgpackDecode(new Uint8Array(e.data))
            : JSON.parse(e.data);
          setData(decoded);
        } catch {}
      };

      ws.onclose = () => {
        setConnected(false);
        setData(null);
        setWsStatus("DISCONNECTED");
        clearTimeout(reconnectRef.current);
        reconnectRef.current = setTimeout(connect, RECONNECT_INTERVAL);
      };

      ws.onerror = () => {};
    } catch {
      setWsStatus("ERROR");
      clearTimeout(reconnectRef.current);
      reconnectRef.current = setTimeout(connect, RECONNECT_INTERVAL);
    }
  }, []);

  useEffect(() => {
    if (!locked) connect(); // Only connect after unlock
    return () => {
      clearTimeout(reconnectRef.current);
      wsRef.current?.close();
    };
  }, [connect, locked]);

  useEffect(() => {
    if (!showTargetHelper) return;
    const handler = (e) => {
      if (!e.target.closest("[data-target-helper]")) setShowTargetHelper(false);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [showTargetHelper]);

  // Show Login Screen if Locked
  if (locked) {
    return <AccessPortal onUnlock={() => setLocked(false)} />;
  }

  // Parse Data & Apply "Lock-On" filter logic
  const system = data?.system;
  const creationTs = data?.creation_ts || 0;
  const rawObjects = data?.objects ?? [];
  const rawGhosts = data?.ghost_targets ?? []; 

  const objects = lockedEntityId 
    ? rawObjects.filter(o => o.entity_id === lockedEntityId)
    : rawObjects;
    
  const ghostTargets = lockedEntityId
    ? rawGhosts.filter(g => g.entity_id === lockedEntityId)
    : rawGhosts;

  const fps = system?.fps ?? 0;
  const pointCount = objects.length * 150;

  const isLidar = system?.depth_source === "lidar";
  const statusColor = connected ? T.accent : T.error;
  const statusBg = connected ? T.accentDim : "#f0404022"; 

  return (
    <div style={S.app}>
      {S.global}
      <div style={S.header}>
        <div style={S.headerLeft}>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <VellumLogo size={45} color={T.textBright} />
            <ScrambleHover text="VELLUM" style={S.logo} />
          </div>
          <span style={S.badge(statusColor, statusBg)}>
            <ScrambleText text={connected ? "ONLINE" : "OFFLINE"} delay={200} duration={400} />
          </span>
          <span style={S.badge(T.blue, T.blueDim)}>
            <ScrambleText text={`LEVEL ${system?.level ?? 0}`} delay={350} duration={400} />
          </span>
        </div>

        <div style={S.headerStats}>
          <div style={S.stat}>
            <ScrambleText text="FPS" delay={100} duration={300} style={S.statLabel} />
            <span style={S.statValue}>{Math.round(fps)}</span>
          </div>
          <div style={S.stat}>
            <ScrambleText text="UPTIME" delay={150} duration={300} style={S.statLabel} />
            <span style={S.statValue}>{uptime}</span>
          </div>
          <div style={S.stat}>
            <ScrambleText text="POINTS" delay={200} duration={300} style={S.statLabel} />
            <span style={S.statValue}>
              {pointCount > 1000 ? `${(pointCount / 1000).toFixed(1)}k` : pointCount}
            </span>
          </div>
        </div>

        <div style={S.headerActions}>
          <div style={{ position: "relative", display: "flex", alignItems: "center", gap: 2 }} data-target-helper>
            <div style={{
              display: "flex", alignItems: "center", gap: 4,
              border: `1px solid ${activeTarget ? T.accent : T.panelBorder}`,
              borderRadius: 6, padding: "0 4px 0 10px", background: activeTarget ? T.accentDim : "transparent",
            }}>
              <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textDim }}>⊕</span>
              <input
                type="text"
                placeholder="track..."
                value={targetInput}
                onChange={(e) => setTargetInput(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") setTarget(targetInput); }}
                style={{
                  fontFamily: T.mono, fontSize: 10, color: T.textBright,
                  background: "transparent", border: "none", outline: "none",
                  width: 60, padding: "7px 0",
                }}
              />
              {activeTarget ? (
                <button onClick={() => { setTargetInput(""); setTarget(""); }}
                  style={{ fontFamily: T.mono, fontSize: 9, color: T.error, background: "none",
                           border: "none", cursor: "pointer", padding: "4px" }}>✕</button>
              ) : (
                <button onClick={() => setTarget(targetInput)}
                  style={{ fontFamily: T.mono, fontSize: 9, color: T.accent, background: "none",
                           border: "none", cursor: "pointer", padding: "4px" }}>↵</button>
              )}
            </div>
            <button
              onClick={() => setShowTargetHelper(v => !v)}
              style={{
                fontFamily: T.mono, fontSize: 10, fontWeight: 700,
                color: showTargetHelper ? T.bg : T.textDim,
                background: showTargetHelper ? T.blue : "transparent",
                border: `1px solid ${showTargetHelper ? T.blue : T.panelBorder}`,
                borderRadius: 4, width: 24, height: 30, cursor: "pointer",
                display: "flex", alignItems: "center", justifyContent: "center",
                transition: "all 0.15s",
              }}
            >?</button>
            {showTargetHelper && (
              <div style={{
                position: "absolute", top: "calc(100% + 6px)", right: 0, zIndex: 100,
                background: T.panel, border: `1px solid ${T.panelBorder}`,
                borderRadius: 6, padding: 8, width: 280, maxHeight: 320,
                overflowY: "auto", boxShadow: "0 8px 32px #00000088",
              }}>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 3 }}>
                  {COCO_CLASSES.map((cls) => (
                    <button
                      key={cls}
                      onClick={() => { setTargetInput(cls); setTarget(cls); setShowTargetHelper(false); }}
                      style={{
                        fontFamily: T.mono, fontSize: 9, color: cls === activeTarget ? T.bg : T.text,
                        background: cls === activeTarget ? T.accent : T.bg,
                        border: `1px solid ${T.panelBorder}`, borderRadius: 3,
                        padding: "3px 7px", cursor: "pointer", transition: "all 0.1s",
                      }}
                    >
                      {cls}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textDim }}>CAM</span>
            <div style={S.camStepper}>
              <button style={S.camBtn} onClick={() => changeCam(-1)}>‹</button>
              <span style={{ fontFamily: T.mono, fontSize: 10, color: T.textBright, width: 14, textAlign: "center" }}>{camIndex}</span>
              <button style={S.camBtn} onClick={() => changeCam(1)}>›</button>
            </div>
          </div>

          <button style={S.btn(hudEnabled)} onClick={toggleHud}>◎ HUD</button>
          <button style={S.btn(connected)} onClick={() => { if (connected) wsRef.current?.close(); else connect(); }}>
            ◉ {connected ? "CONNECTED" : "CONNECT"}
          </button>
        </div>
      </div>

      {/* ── GRID ── */}
      <div style={S.grid}>
        {/* Left Column: Viewer & Telemetry */}
        <ViewerPanel
          objects={objects} connected={connected} system={system}
          isFullscreen={viewerFullscreen} selectedId={selectedId} focusObjectId={focusObjectId}
          onToggleFullscreen={() => setViewerFullscreen(f => !f)}
          ghostTargets={ghostTargets}
          ghostsEnabled={ghostsEnabled} onToggleGhosts={() => setGhostsEnabled(g => !g)}
          ghostTtl={ghostTtl} onGhostTtlChange={setGhostTtl}
          virtualYawOffsetRef={virtualYawOffsetRef}
          recenteringRef={recenteringRef}
          isRecentering={isRecentering}
          onRecenter={() => { recenteringRef.current = true; setIsRecentering(true); }}
          onRecenterDone={() => setIsRecentering(false)}
          creationTs={creationTs}
        />
        
        {/* Right Column (Flex): Objects, Class, Log */}
        {!viewerFullscreen && (
          <div style={{ display: "flex", flexDirection: "column", gap: 3, gridColumn: "2", gridRow: "1 / -1" }}>
            <MPanel title="TRACKED OBJECTS" delay={100} flex={1}
              right={<span style={{ fontFamily: T.mono, fontSize: 9, color: T.accent }}>{objects.length} active</span>}
            >
              <div style={{ ...S.panelBody, alignItems: "flex-start" }}>
                <ObjectListPanel objects={objects} selectedId={selectedId} onSelect={setSelectedId} focusObjectId={focusObjectId} onFocus={setFocusObjectId} />
              </div>
            </MPanel>

            <MPanel title="CLASSIFICATION" delay={200} flex={0.6}>
              <div style={{ ...S.panelBody, alignItems: "flex-start" }}>
                <ClassBreakdown scene={data?.scene} />
              </div>
            </MPanel>

            <EventLogPanel log={eventLog} flex={0.8} />
          </div>
        )}

        {/* Bottom Left: Unified Telemetry */}
        {!viewerFullscreen && (
          <TelemetryTabs 
            objects={objects} 
            selectedId={selectedId} 
            data={data} 
            lockedEntityId={lockedEntityId}
            setLockedEntityId={setLockedEntityId}
          />
        )}
      </div>

      {/* ── FOOTER ── */}
      <div style={S.footer}>
        <div style={{ display: "flex", gap: 16, alignItems: "center" }}>
          <span style={S.footerAction} onClick={() => setShowTrainingUI(true)}><ScrambleText text="◎ LEARN" delay={500} duration={350} /></span>
          <span style={S.footerAction}><ScrambleText text="◎ SNAP" delay={600} duration={350} /></span>
          <span style={S.footerAction}><ScrambleText text="↓ EXPORT" delay={700} duration={350} /></span>
          <span style={{...S.footerAction, color: T.error}} onClick={async () => { 
            if (confirm("Purge all tracking data, Re-ID, and analytics?")) { 
              try { 
                const r = await fetch("/api/db/wipe", { method: "POST" }); 
                if (r.ok) { 
                  setData(null); // Clear frontend state immediately and fix event stale data flashes
                  console.log("[Vellum] Frontend state reset after purge");
                }
              } catch(e) { console.error("Purge failed:", e); } 
            } 
          }}><ScrambleText text="⊘ PURGE" delay={750} duration={350} /></span>
          {system?.depth_source === "mock" && (
            <div style={{ marginLeft: 12, borderLeft: `1px solid ${T.panelBorder}`, paddingLeft: 12, display: "flex", alignItems: "center", gap: 12 }}>
              <StressCommandBox />
              <div style={{ borderLeft: `1px solid ${T.panelBorder}`, paddingLeft: 10 }}>
                <VideoReplayButton />
              </div>
            </div>
          )}
          {system?.depth_source === "midas" && system?.source_name === "Video Replay" && (
            <div style={{ marginLeft: 12, borderLeft: `1px solid ${T.panelBorder}`, paddingLeft: 12 }}>
              <VideoReplayButton />
            </div>
          )}
        </div>
        <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textDim }}>
          <ScrambleText text="V.0.4 // 5137" delay={800} duration={400} />
        </span>
      </div>

      {showTrainingUI && <TargetAcquisitionOverlay onClose={() => setShowTrainingUI(false)} />}
    </div>
  );
}