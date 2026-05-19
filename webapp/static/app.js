/**
 * 3D Body Scan Viewer — Three.js frontend
 *
 * Handles:
 * - File upload (PLY) via FormData → POST /upload
 * - Rendering original / mirrored / aligned point clouds
 * - OrbitControls for rotation, zoom, pan
 * - Toggle visibility of each cloud
 * - Screenshot capture
 */

// ---------------------------------------------------------------------------
// Three.js scene setup
// ---------------------------------------------------------------------------

const viewport = document.getElementById("viewport");

// Scene
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1a1a2e);

// Camera
const camera = new THREE.PerspectiveCamera(
  60,
  viewport.clientWidth / viewport.clientHeight,
  0.01,
  100
);
camera.position.set(1.5, 1.0, 1.5);

// Renderer
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(viewport.clientWidth, viewport.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
viewport.appendChild(renderer.domElement);

// Controls
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0, 0);

// Lights (for any mesh objects)
const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
scene.add(ambientLight);
const directionalLight = new THREE.DirectionalLight(0xffffff, 0.4);
directionalLight.position.set(5, 5, 5);
scene.add(directionalLight);

// Grid helper (subtle)
const gridHelper = new THREE.GridHelper(3, 30, 0x333355, 0x222244);
gridHelper.position.y = -0.5;
scene.add(gridHelper);

// Cloud containers
const cloudGroups = {
  original: new THREE.Group(),
  mirrored: new THREE.Group(),
  aligned: new THREE.Group(),
};
Object.values(cloudGroups).forEach(g => scene.add(g));

// ---------------------------------------------------------------------------
// Resize handler
// ---------------------------------------------------------------------------

function onResize() {
  const w = viewport.clientWidth;
  const h = viewport.clientHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
window.addEventListener("resize", onResize);

// Also observe viewport size changes
const resizeObserver = new ResizeObserver(onResize);
resizeObserver.observe(viewport);

// ---------------------------------------------------------------------------
// Point cloud rendering
// ---------------------------------------------------------------------------

/**
 * Create a THREE.Points object from vertex + color arrays.
 * @param {number[][]} vertices - Array of [x, y, z] coordinates
 * @param {number[][]} colors   - Array of [r, g, b] in 0-1 range
 * @returns {THREE.Points}
 */
function createPointCloud(vertices, colors) {
  const positions = new Float32Array(vertices.length * 3);
  const colArr = new Float32Array(vertices.length * 3);

  for (let i = 0; i < vertices.length; i++) {
    positions[i * 3]     = vertices[i][0];
    positions[i * 3 + 1] = vertices[i][1];
    positions[i * 3 + 2] = vertices[i][2];

    colArr[i * 3]     = colors[i][0];
    colArr[i * 3 + 1] = colors[i][1];
    colArr[i * 3 + 2] = colors[i][2];
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colArr, 3));

  const material = new THREE.PointsMaterial({
    size: 0.008,
    vertexColors: true,
    sizeAttenuation: true,
    depthWrite: false,
  });

  return new THREE.Points(geometry, material);
}

/**
 * Center a point cloud at origin and scale to fit in a unit bounding box.
 */
function centerAndScale(vertices) {
  if (vertices.length === 0) return vertices;

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (const v of vertices) {
    minX = Math.min(minX, v[0]); minY = Math.min(minY, v[1]); minZ = Math.min(minZ, v[2]);
    maxX = Math.max(maxX, v[0]); maxY = Math.max(maxY, v[1]); maxZ = Math.max(maxZ, v[2]);
  }

  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const cz = (minZ + maxZ) / 2;

  let size = 0;
  for (const v of vertices) {
    const dx = v[0] - cx, dy = v[1] - cy, dz = v[2] - cz;
    size = Math.max(size, Math.sqrt(dx * dx + dy * dy + dz * dz));
  }

  if (size === 0) return vertices;

  const scale = 1.0 / size;
  return vertices.map(v => [(v[0] - cx) * scale, (v[1] - cy) * scale, (v[2] - cz) * scale]);
}

/**
 * Clear all clouds from scene.
 */
function clearClouds() {
  for (const key of Object.keys(cloudGroups)) {
    while (cloudGroups[key].children.length > 0) {
      const child = cloudGroups[key].children[0];
      child.geometry?.dispose();
      child.material?.dispose();
      cloudGroups[key].remove(child);
    }
  }
}

/**
 * Load and render a point cloud from server data.
 */
function loadCloud(groupKey, data) {
  if (!data || !data.vertices || data.vertices.length === 0) return;

  clearClouds();

  // Center and scale
  const scaledVerts = centerAndScale(data.vertices);
  let colors = data.colors || new Array(scaledVerts.length).fill([0.6, 0.6, 0.6]);

  const pointCloud = createPointCloud(scaledVerts, colors);
  cloudGroups[groupKey].add(pointCloud);

  // Update camera to fit
  updateCameraTarget(scaledVerts);

  return scaledVerts;
}

/**
 * Update camera target and position to fit all visible clouds.
 */
function updateCameraTarget(allVertices) {
  if (allVertices.length === 0) return;

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (const v of allVertices) {
    minX = Math.min(minX, v[0]); minY = Math.min(minY, v[1]); minZ = Math.min(minZ, v[2]);
    maxX = Math.max(maxX, v[0]); maxY = Math.max(maxY, v[1]); maxZ = Math.max(maxZ, v[2]);
  }

  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const cz = (minZ + maxZ) / 2;

  let size = 0;
  for (const v of allVertices) {
    const dx = v[0] - cx, dy = v[1] - cy, dz = v[2] - cz;
    size = Math.max(size, Math.sqrt(dx * dx + dy * dy + dz * dz));
  }

  if (size === 0) return;

  controls.target.set(cx, cy, cz);
  camera.position.set(cx + size * 1.5, cy + size * 1.0, cz + size * 2.0);
  camera.near = size * 0.01;
  camera.far = size * 100;
  camera.updateProjectionMatrix();
}

// ---------------------------------------------------------------------------
// UI Event handlers
// ---------------------------------------------------------------------------

const fileInput = document.getElementById("fileInput");
const btnUpload = document.getElementById("btnUpload");
const statusPanel = document.getElementById("statusPanel");
const statusText = document.getElementById("statusText");
const controlsPanel = document.getElementById("controlsPanel");
const legendPanel = document.getElementById("legendPanel");
const infoText = document.getElementById("infoText");

// Enable upload button when file selected
fileInput.addEventListener("change", () => {
  btnUpload.disabled = !fileInput.files.length;
});

// Upload handler
btnUpload.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) return;

  // Build form data
  const formData = new FormData();
  formData.append("file", file);
  formData.append("segment", document.getElementById("optSegment").checked ? "true" : "false");
  formData.append("mirror", document.getElementById("optMirror").checked ? "true" : "false");
  formData.append("align", document.getElementById("optAlign").checked ? "true" : "false");

  // Show loading state
  btnUpload.disabled = true;
  btnUpload.textContent = "Przetwarzanie...";
  statusPanel.style.display = "block";
  statusText.innerHTML = '⏳ Przesyłanie i przetwarzanie...';

  try {
    const response = await fetch("/upload", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || `HTTP ${response.status}`);
    }

    const data = await response.json();

    // Update status
    statusText.innerHTML = `
      ✅ Gotowe!<br>
      Plik: ${data.filename}<br>
      Punkty: ${data.num_points.toLocaleString()}<br>
      Segmentacja: ${data.segmented ? "✅" : "❌"}<br>
      Odbicie: ${data.mirrored ? "✅" : "❌"}<br>
      ICP: ${data.aligned ? "✅" : "❌"}
    `;

    // Render clouds
    if (data.original) {
      loadCloud("original", data.original);
      document.getElementById("showOriginal").checked = true;
      cloudGroups.original.visible = true;
    }

    if (data.mirrored) {
      loadCloud("mirrored", data.mirrored);
      document.getElementById("showMirrored").checked = true;
      cloudGroups.mirrored.visible = true;
    }

    if (data.aligned) {
      loadCloud("aligned", data.aligned);
      document.getElementById("showAligned").checked = true;
      cloudGroups.aligned.visible = true;
    }

    // Show controls and legend
    controlsPanel.style.display = "block";
    infoText.innerHTML = `Sesja: ${data.session_id}<br>Punkty: ${data.num_points.toLocaleString()}`;

    // Show segmentation legend if applicable
    if (data.segmented && data.original?.labels) {
      legendPanel.style.display = "block";
      const labels = data.original.labels;
      const partNames = ["head", "shoulders", "upper_arm", "forearm", "thigh", "shin", "pelvis", "chest"];
      const colors = [
        "#ff0000", "#ff8c00", "#32cd32", "#4169e1",
        "#ffd700", "#9932cc", "#00ced1", "#ff69b4"
      ];

      let legendHTML = "";
      for (let i = 0; i < partNames.length; i++) {
        const count = labels.filter(l => l === i).length;
        const pct = ((count / labels.length) * 100).toFixed(1);
        legendHTML += `<div style="display:flex;align-items:center;margin:4px 0;">
          <span style="width:16px;height:16px;background:${colors[i]};border-radius:3px;margin-right:8px;display:inline-block;"></span>
          <span>${partNames[i]}: ${count.toLocaleString()} (${pct}%)</span>
        </div>`;
      }
      document.getElementById("legendContent").innerHTML = legendHTML;
    } else {
      legendPanel.style.display = "none";
    }

  } catch (err) {
    statusText.innerHTML = `❌ Błąd: ${err.message}`;
    console.error(err);
  } finally {
    btnUpload.disabled = false;
    btnUpload.textContent = "Prześlij i przetwórz";
  }
});

// Toggle visibility handlers
document.getElementById("showOriginal").addEventListener("change", (e) => {
  cloudGroups.original.visible = e.target.checked;
});
document.getElementById("showMirrored").addEventListener("change", (e) => {
  cloudGroups.mirrored.visible = e.target.checked;
});
document.getElementById("showAligned").addEventListener("change", (e) => {
  cloudGroups.aligned.visible = e.target.checked;
});

// Reset camera
document.getElementById("btnResetCamera").addEventListener("click", () => {
  controls.reset();
  camera.position.set(1.5, 1.0, 1.5);
  controls.target.set(0, 0, 0);
});

// Screenshot
document.getElementById("btnScreenshot").addEventListener("click", () => {
  renderer.render(scene, camera);
  const link = document.createElement("a");
  link.download = "body_scan_screenshot.png";
  link.href = renderer.domElement.toDataURL("image/png");
  link.click();
});

// ---------------------------------------------------------------------------
// Animation loop
// ---------------------------------------------------------------------------

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();
