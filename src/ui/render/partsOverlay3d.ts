/**
 * 3D New vs. Old Anatomical Parts Overlay for CHIMERA's vocal tract.
 *
 * Highlights and labels the 13 physical vocal-tract structures simulated in the Rust engine,
 * clearly distinguishing:
 *   - NEW / UPGRADED ("new", emerald #2ee8a5): Spoken-English biomimetic cavities, walls,
 *     glottal closure/duct physics, and 3D lip-baffle / torso propagation added on top of the
 *     constructor voice.
 *   - OLD / BASELINE ("old", sky-blue #60a5fa): Original constructor vocal-tract cavities and
 *     articulators present in the baseline CHIMERA model.
 *
 * Works in both Realistic (BodyParts3D CT + BioTranslucentTract) and Vector 3D modes,
 * and renders genuine translucent 3D side-cavity meshes for newly modeled cavities that did
 * not previously have dedicated 3D geometry (sphenoid sinus, epiglottic vallecula, bilateral
 * piriform fossae, pharyngeal mucosal resonator, 3D lip-baffle wavefront, trachea radiation,
 * and maxillary sinus).
 */
import * as THREE from "three";
import type { HumanArtic, HumanFrame } from "../../wasm/types.ts";
import type { VoiceModel } from "../analysis.ts";

export type PartsMapMode = "off" | "all" | "new" | "old";
export type PartCategory = "new" | "old";

export interface PartSpec {
  id: string;
  category: PartCategory;
  /** Short badge chip ("新" / "升" / "旧") */
  badge: "新" | "升" | "旧";
  zh: string;
  en: string;
  shortLabel: string;
  /** Preferred label column so posterior structures stay left and anterior stay right */
  side: "left" | "right";
  /** Concise physical / acoustic mechanism shown on hover/click */
  detail: string;
  /** Optional female/child-specific note shown when body.openPhase >= 0.02 */
  femaleDetail?: string;
}

export const ANATOMY_PARTS: readonly PartSpec[] = [
  // ---- NEW / UPGRADED Spoken-English Physical Structures (7) ----
  {
    id: "sphenoid",
    category: "new",
    badge: "新",
    zh: "蝶窦",
    en: "Sphenoid Sinus",
    shortLabel: "蝶窦 Sphenoid",
    side: "left",
    detail: "7.0 cm³ 鼻顶后侧赫姆霍兹腔 · ~0.9–1.1 kHz 鼻腔反共振（Spoken EN 新增）",
  },
  {
    id: "mucosa",
    category: "new",
    badge: "新",
    zh: "咽壁黏膜 & 热黏损",
    en: "Pharynx Mucosa + RC Loss",
    shortLabel: "咽壁黏膜/热损",
    side: "left",
    detail: "650 Hz 非辐射咽壁黏膜谐振器 (R=18000, Q=0.9) + >2.8 kHz 被动热黏壁损 + 3.20 软组织壁",
  },
  {
    id: "vallecula",
    category: "new",
    badge: "新",
    zh: "会厌谷",
    en: "Epiglottic Vallecula",
    shortLabel: "会厌谷 Vallecula",
    side: "left",
    detail: "0.50 cm³ 舌根-会厌侧腔 · ~5.0–5.5 kHz 反共振（Spoken EN 新增）",
  },
  {
    id: "piriform",
    category: "new",
    badge: "升",
    zh: "梨状窝 (双侧)",
    en: "Piriform Fossa L/R",
    shortLabel: "梨状窝 Fossa",
    side: "left",
    detail: "喉上 ~2.6 cm 双侧旁支腔 + 说话人左右非对称双反共振分支",
    femaleDetail: "女声解剖浅腔 0.80×（~1.45 cm，反共振移至 ~4.8 kHz 避开女声 F4）",
  },
  {
    id: "zipper-glottis",
    category: "new",
    badge: "升",
    zh: "拉链声门 & 声带腔",
    en: "Zipper Glottis + Duct",
    shortLabel: "拉链声门 Glottis",
    side: "left",
    detail: "Birkholz-Titze ΔP 拉链声门 · 1.58× LF 加速闭合 · Holmberg OQ · 周期同步 Re² 喷流气声",
    femaleDetail: "女声短声带腔 0.20k/0.80× 狭缝 + CT 肌 >180 Hz 高音 OQ 变薄 (0.36)",
  },
  {
    id: "trachea-rad",
    category: "new",
    badge: "新",
    zh: "气管胸壁辐射",
    en: "Trachea / Chest Rad",
    shortLabel: "气管胸壁辐射",
    side: "left",
    detail: "气管与胸壁低频声辐射耦合 (trachea_rad = 0.18)，增强真声胸腔体量感（Spoken EN 新增）",
  },
  {
    id: "lip-baffle",
    category: "new",
    badge: "升",
    zh: "3D头障唇辐射",
    en: "3D Lip Baffle + Torso",
    shortLabel: "3D头障唇辐射",
    side: "right",
    detail: "Flanagan 远场 dU/dt=p/L_r 辐射 + 0.62 有限球头障板 + 3D 躯干衍射/指向性/13.5 kHz 空气吸收",
  },

  // ---- OLD / BASELINE Constructor Vocal Tract Structures (6) ----
  {
    id: "nasal-cavity",
    category: "old",
    badge: "旧",
    zh: "鼻腔与鼻甲",
    en: "Nasal Cavity",
    shortLabel: "鼻腔 Nasal",
    side: "right",
    detail: "原有 11.4 cm 鼻腔多段声管与三组鼻甲（Spoken EN 同步优化为 3.8 kHz 开放鼻腔低通）",
  },
  {
    id: "maxillary",
    category: "old",
    badge: "旧",
    zh: "上颌窦",
    en: "Maxillary Sinus",
    shortLabel: "上颌窦 Maxillary",
    side: "right",
    detail: "原有 14.0 cm³ 鼻旁赫姆霍兹共振腔（接入鼻腔中段 45% 处）",
  },
  {
    id: "velum-palate",
    category: "old",
    badge: "旧",
    zh: "硬腭与软腭",
    en: "Palate & Velum",
    shortLabel: "软腭 Velum",
    side: "right",
    detail: "原有硬腭隔板与腭咽耦合阀 (velum_port)，控制鼻音 /m n ŋ/ 开放与口音闭合",
  },
  {
    id: "oral-tongue",
    category: "old",
    badge: "旧",
    zh: "口腔与舌体",
    en: "Oral Cavity & Tongue",
    shortLabel: "口腔/舌 Oral",
    side: "right",
    detail: "原有 8.3 cm 口腔声管与舌体/舌尖构音几何（BodyParts3D CT 实模 + 实时面积函数）",
  },
  {
    id: "teeth-jet",
    category: "old",
    badge: "旧",
    zh: "切牙擦音区",
    en: "Incisors / Teeth Jet",
    shortLabel: "切牙擦音 Teeth",
    side: "right",
    detail: "原有切牙射流湍流源 (/s ʃ f θ/)；现配套 4 阶 Kolmogorov 耗散与 10.8 kHz 切牙上限",
  },
  {
    id: "trachea-lungs",
    category: "old",
    badge: "旧",
    zh: "气管与肺腔",
    en: "Trachea & Lungs",
    shortLabel: "气管/肺 Trachea",
    side: "right",
    detail: "原有 17 cm 声门下气管-主支气管声管与肺部气压源 (lungs / lung_port)",
  },
];

export interface PartAnchor3D {
  spec: PartSpec;
  pos: THREE.Vector3;
  active: boolean;
}

export interface ProjectedPartHit {
  spec: PartSpec;
  ax: number;
  ay: number;
  pillX: number;
  pillY: number;
  pillW: number;
  pillH: number;
  active: boolean;
}

const COL_NEW_HEX = 0x2ee8a5;
const COL_OLD_HEX = 0x60a5fa;
export const COL_NEW_CSS = "#2ee8a5";
export const COL_OLD_CSS = "#60a5fa";

interface BeaconEntry {
  spec: PartSpec;
  group: THREE.Group;
  dot: THREE.Mesh;
  ring: THREE.Mesh;
  dotMat: THREE.MeshBasicMaterial;
  ringMat: THREE.MeshBasicMaterial;
  pos: THREE.Vector3;
  active: boolean;
}

/**
 * 3D geometry & glowing beacons representing CHIMERA's NEW vs OLD vocal tract structures.
 * Attach `overlay.group` to the head/root group in either RealisticAnatomy3D or Anatomy3D.
 */
export class AnatomyPartsOverlay3D {
  readonly group = new THREE.Group();

  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];
  private readonly beacons: BeaconEntry[] = [];

  // Dedicated translucent 3D cavity / acoustic field meshes
  private readonly newCavityMat: THREE.MeshPhysicalMaterial;
  private readonly oldCavityMat: THREE.MeshPhysicalMaterial;
  private readonly waveMat: THREE.MeshBasicMaterial;
  private readonly mucosaMat: THREE.MeshBasicMaterial;

  private readonly sphenoidMesh: THREE.Mesh;
  private readonly valleculaMesh: THREE.Mesh;
  private readonly piriformL: THREE.Mesh;
  private readonly piriformR: THREE.Mesh;
  private readonly mucosaMesh: THREE.Mesh;
  private readonly glottisCollar: THREE.Mesh;
  private readonly lipWaveInner: THREE.Mesh;
  private readonly lipWaveOuter: THREE.Mesh;
  private readonly tracheaRadRings: THREE.Mesh[] = [];
  private readonly maxillaryMesh: THREE.Mesh;

  private readonly newStructureMeshes: THREE.Object3D[] = [];
  private readonly oldStructureMeshes: THREE.Object3D[] = [];

  private pulsePhase = 0;

  constructor() {
    this.group.name = "anatomy-parts-overlay-3d";
    this.group.visible = false;

    this.newCavityMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(COL_NEW_HEX),
      emissive: new THREE.Color(0x0fa968),
      emissiveIntensity: 0.45,
      roughness: 0.25,
      metalness: 0.0,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.oldCavityMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(COL_OLD_HEX),
      emissive: new THREE.Color(0x1d4ed8),
      emissiveIntensity: 0.35,
      roughness: 0.28,
      metalness: 0.0,
      transparent: true,
      opacity: 0.26,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.waveMat = new THREE.MeshBasicMaterial({
      color: COL_NEW_HEX,
      transparent: true,
      opacity: 0.22,
      wireframe: true,
      depthWrite: false,
    });
    this.mucosaMat = new THREE.MeshBasicMaterial({
      color: COL_NEW_HEX,
      transparent: true,
      opacity: 0.28,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.materials.push(this.newCavityMat, this.oldCavityMat, this.waveMat, this.mucosaMat);

    // 1. NEW: Sphenoid sinus (7 cm³ ellipsoid at posterior nasal roof)
    const sphGeo = new THREE.SphereGeometry(1, 18, 14);
    this.geometries.push(sphGeo);
    this.sphenoidMesh = new THREE.Mesh(sphGeo, this.newCavityMat);
    this.sphenoidMesh.name = "part-new-sphenoid";
    this.sphenoidMesh.renderOrder = 8;
    this.group.add(this.sphenoidMesh);
    this.newStructureMeshes.push(this.sphenoidMesh);

    // 2. NEW: Epiglottic vallecula pocket (0.5 cm³ crescent pocket between tongue root & epiglottis)
    const valGeo = new THREE.SphereGeometry(1, 16, 12);
    this.geometries.push(valGeo);
    this.valleculaMesh = new THREE.Mesh(valGeo, this.newCavityMat);
    this.valleculaMesh.name = "part-new-vallecula";
    this.valleculaMesh.renderOrder = 8;
    this.group.add(this.valleculaMesh);
    this.newStructureMeshes.push(this.valleculaMesh);

    // 3. NEW/UPGRADED: Bilateral Piriform Fossae L/R (teardrop capsules flanking epilarynx)
    const pirGeo = new THREE.CapsuleGeometry(0.36, 1.15, 8, 14);
    this.geometries.push(pirGeo);
    this.piriformL = new THREE.Mesh(pirGeo, this.newCavityMat);
    this.piriformR = new THREE.Mesh(pirGeo, this.newCavityMat);
    this.piriformL.name = "part-new-piriform-l";
    this.piriformR.name = "part-new-piriform-r";
    this.piriformL.renderOrder = 8;
    this.piriformR.renderOrder = 8;
    this.group.add(this.piriformL, this.piriformR);
    this.newStructureMeshes.push(this.piriformL, this.piriformR);

    // 4. NEW: Posterior pharyngeal mucosal damping sleeve (partial curved cylinder along pharynx back wall)
    const mucGeo = new THREE.CylinderGeometry(1.15, 1.05, 4.4, 18, 1, true, Math.PI * 0.72, Math.PI * 0.56);
    this.geometries.push(mucGeo);
    this.mucosaMesh = new THREE.Mesh(mucGeo, this.mucosaMat);
    this.mucosaMesh.name = "part-new-mucosa";
    this.mucosaMesh.renderOrder = 7;
    this.group.add(this.mucosaMesh);
    this.newStructureMeshes.push(this.mucosaMesh);

    // 5. NEW/UPGRADED: Zipper Glottis & female short-duct collar ring around vocal folds
    const glGeo = new THREE.TorusGeometry(0.95, 0.085, 10, 28);
    this.geometries.push(glGeo);
    this.glottisCollar = new THREE.Mesh(glGeo, this.mucosaMat);
    this.glottisCollar.rotation.x = Math.PI / 2;
    this.glottisCollar.name = "part-new-zipper-glottis";
    this.glottisCollar.renderOrder = 9;
    this.group.add(this.glottisCollar);
    this.newStructureMeshes.push(this.glottisCollar);

    // 6. NEW/UPGRADED: 3D Finite-Head Lip Baffle hemispherical acoustic radiation wavefronts
    const waveInnerGeo = new THREE.SphereGeometry(1.05, 16, 10, -Math.PI * 0.42, Math.PI * 0.84, Math.PI * 0.18, Math.PI * 0.64);
    const waveOuterGeo = new THREE.SphereGeometry(1.85, 16, 10, -Math.PI * 0.42, Math.PI * 0.84, Math.PI * 0.18, Math.PI * 0.64);
    this.geometries.push(waveInnerGeo, waveOuterGeo);
    this.lipWaveInner = new THREE.Mesh(waveInnerGeo, this.waveMat);
    this.lipWaveOuter = new THREE.Mesh(waveOuterGeo, this.waveMat);
    this.lipWaveInner.name = "part-new-lip-baffle-inner";
    this.lipWaveOuter.name = "part-new-lip-baffle-outer";
    this.lipWaveInner.renderOrder = 8;
    this.lipWaveOuter.renderOrder = 8;
    this.group.add(this.lipWaveInner, this.lipWaveOuter);
    this.newStructureMeshes.push(this.lipWaveInner, this.lipWaveOuter);

    // 7. NEW: Trachea / chest-wall outer acoustic radiation rings
    const trRadGeo = new THREE.TorusGeometry(1.32, 0.055, 8, 28);
    this.geometries.push(trRadGeo);
    for (let i = 0; i < 2; i++) {
      const m = new THREE.Mesh(trRadGeo, this.mucosaMat);
      m.rotation.x = Math.PI / 2;
      m.name = `part-new-trachea-rad-${i}`;
      m.renderOrder = 8;
      this.tracheaRadRings.push(m);
      this.group.add(m);
      this.newStructureMeshes.push(m);
    }

    // 8. OLD: Maxillary sinus (14 cm³ lateral nasal Helmholtz cavity)
    const maxGeo = new THREE.SphereGeometry(1, 16, 12);
    this.geometries.push(maxGeo);
    this.maxillaryMesh = new THREE.Mesh(maxGeo, this.oldCavityMat);
    this.maxillaryMesh.name = "part-old-maxillary";
    this.maxillaryMesh.renderOrder = 7;
    this.group.add(this.maxillaryMesh);
    this.oldStructureMeshes.push(this.maxillaryMesh);

    // 9. Per-part glowing 3D anchor beacons (dot + thin camera-facing halo ring)
    const dotGeo = new THREE.SphereGeometry(0.18, 12, 10);
    const haloGeo = new THREE.RingGeometry(0.28, 0.37, 24);
    this.geometries.push(dotGeo, haloGeo);

    for (const spec of ANATOMY_PARTS) {
      const hex = spec.category === "new" ? COL_NEW_HEX : COL_OLD_HEX;
      const dotMat = new THREE.MeshBasicMaterial({
        color: hex,
        transparent: true,
        opacity: 0.95,
        depthTest: false,
      });
      const ringMat = new THREE.MeshBasicMaterial({
        color: hex,
        transparent: true,
        opacity: 0.62,
        side: THREE.DoubleSide,
        depthTest: false,
      });
      this.materials.push(dotMat, ringMat);

      const g = new THREE.Group();
      g.name = `beacon-${spec.id}`;
      const dot = new THREE.Mesh(dotGeo, dotMat);
      const ring = new THREE.Mesh(haloGeo, ringMat);
      dot.renderOrder = 12;
      ring.renderOrder = 11;
      g.add(dot, ring);
      this.group.add(g);

      this.beacons.push({
        spec,
        group: g,
        dot,
        ring,
        dotMat,
        ringMat,
        pos: new THREE.Vector3(),
        active: true,
      });
    }
  }

  update(
    model: VoiceModel,
    f: HumanFrame,
    _a: HumanArtic,
    facing: 1 | -1,
    mode: PartsMapMode,
    spokenActive: boolean,
    hoveredId: string | null,
    camera: THREE.Camera | null,
    dt: number,
  ): void {
    const show = mode !== "off";
    this.group.visible = show;
    if (!show) return;

    this.pulsePhase += Math.max(0.001, Math.min(0.05, dt)) * 3.0;
    const pulse = 0.5 + 0.5 * Math.sin(this.pulsePhase);
    const k = model.tract.scale;
    const isFemaleOrChild = model.bodyParams.openPhase >= 0.02;
    const showNew = mode === "all" || mode === "new";
    const showOld = mode === "all" || mode === "old";

    // Live coordinates derived directly from HumanFrame geometry
    const gl = f.glottis;
    const vHalf = Math.floor(f.velum.length / 2);
    const vTop = f.velum[Math.max(0, vHalf - 1)] ?? { x: -0.6 * k, y: 9.7 * k };
    const vBot = f.velum[Math.min(f.velum.length - 1, vHalf)] ?? { x: -0.6 * k, y: 9.3 * k };
    const velumX = (vTop.x + vBot.x) * 0.5;
    const velumY = (vTop.y + vBot.y) * 0.5;

    const upLip = f.upperLip[Math.min(f.upperLip.length - 1, 6)] ?? { x: 7.5 * k, y: 8.6 * k };
    const loLip = f.lowerLip[Math.min(f.lowerLip.length - 1, 6)] ?? { x: 7.4 * k, y: 7.4 * k };
    const lipX = (upLip.x + loLip.x) * 0.5;
    const lipY = (upLip.y + loLip.y) * 0.5;

    const utFront = f.upperTeeth[0] ?? { x: 6.1 * k, y: 8.1 * k };

    // Mid-pharynx posterior wall anchor from airway grid (around ~50-60% of pharynx height)
    const phIdx = Math.min(f.grid.length - 1, Math.max(2, Math.floor(f.grid.length * 0.26)));
    const phGrid = f.grid[phIdx];
    const phBackX = phGrid ? phGrid.outer.x - 0.15 * k : -1.45 * k;
    const phBackY = phGrid ? phGrid.outer.y : 5.4 * k;

    // ---- Position dedicated 3D meshes ----
    // 1. Sphenoid sinus (posterior nasal roof, ~20% along nasal tract)
    const sphX = -0.55 * k;
    const sphY = 12.65 * k;
    const sphZ = -facing * 0.55 * k;
    this.sphenoidMesh.position.set(sphX, sphY, sphZ);
    this.sphenoidMesh.scale.set(0.95 * k, 0.78 * k, 0.85 * k);

    // 2. Epiglottic vallecula (~4.2 cm above glottis, anterior pocket between tongue root and epiglottis)
    const valX = gl.x + 0.55 * k;
    const valY = gl.y + 4.15 * k;
    this.valleculaMesh.position.set(valX, valY, 0);
    this.valleculaMesh.scale.set(0.42 * k, 0.50 * k, 0.78 * k);

    // 3. Piriform fossae L/R (~2.6 cm above glottis, bilateral pouches; 0.80x depth on female/child!)
    const fossaScaleY = isFemaleOrChild && spokenActive ? 0.80 : 1.0;
    const pirX = gl.x - 0.55 * k;
    const pirY = gl.y + 2.55 * k;
    const pirZ = 1.18 * k;
    this.piriformL.position.set(pirX, pirY, -pirZ);
    this.piriformR.position.set(pirX, pirY, pirZ);
    this.piriformL.scale.set(k, k * fossaScaleY, k);
    this.piriformR.scale.set(k, k * fossaScaleY, k);

    // 4. Posterior pharyngeal mucosal damping sleeve
    this.mucosaMesh.position.set(phBackX + 0.95 * k, phBackY, 0);
    this.mucosaMesh.scale.setScalar(k);

    // 5. Zipper Glottis collar around vocal folds
    const glY = gl.y + 0.12 * k;
    const glScaleZ = isFemaleOrChild && spokenActive ? 0.82 : 1.0;
    this.glottisCollar.position.set(gl.x + 0.05 * k, glY, 0);
    this.glottisCollar.scale.set(k, k * glScaleZ, k);

    // 6. 3D Finite-Head Lip Baffle acoustic wavefronts expanding in front of the lips (+x)
    const waveDrift = 1.0 + 0.08 * pulse;
    this.lipWaveInner.position.set(lipX + 0.25 * k, lipY, 0);
    this.lipWaveOuter.position.set(lipX + 0.35 * k, lipY, 0);
    this.lipWaveInner.scale.setScalar(k * waveDrift);
    this.lipWaveOuter.scale.setScalar(k * (1.0 + 0.05 * (1 - pulse)));

    // 7. Trachea / chest-wall radiation rings
    for (let i = 0; i < this.tracheaRadRings.length; i++) {
      const m = this.tracheaRadRings[i];
      m.position.set(gl.x - 0.1 * k, gl.y - (1.85 + i * 0.95) * k, 0);
      m.scale.setScalar(k * (1.0 + 0.05 * pulse));
    }

    // 8. OLD: Maxillary sinus lateral to mid-nasal cavity (~45% nasal length)
    const maxX = 3.35 * k;
    const maxY = 11.75 * k;
    const maxZ = -facing * 1.65 * k;
    this.maxillaryMesh.position.set(maxX, maxY, maxZ);
    this.maxillaryMesh.scale.set(1.22 * k, 1.05 * k, 0.95 * k);

    // ---- Material brightness (dim NEW meshes subtly when user switches to Legacy mode) ----
    const newOpacityMul = spokenActive ? 1.0 : 0.32;
    this.newCavityMat.opacity = (0.30 + 0.08 * pulse) * newOpacityMul;
    this.newCavityMat.emissiveIntensity = (0.38 + 0.18 * pulse) * newOpacityMul;
    this.waveMat.opacity = (0.20 + 0.08 * pulse) * newOpacityMul;
    this.mucosaMat.opacity = (0.24 + 0.08 * pulse) * newOpacityMul;
    this.oldCavityMat.opacity = 0.26;

    for (const m of this.newStructureMeshes) m.visible = showNew;
    for (const m of this.oldStructureMeshes) m.visible = showOld;

    // ---- Position all 13 anchor beacons ----
    const posMap: Record<string, [number, number, number]> = {
      sphenoid: [sphX, sphY, sphZ],
      mucosa: [phBackX, phBackY + 0.6 * k, 0],
      vallecula: [valX, valY, 0],
      piriform: [pirX, pirY, facing * pirZ * 0.72],
      "zipper-glottis": [gl.x + 0.05 * k, glY, 0],
      "trachea-rad": [gl.x - 0.1 * k, gl.y - 2.35 * k, 0],
      "lip-baffle": [lipX + 1.55 * k, lipY, 0],

      "nasal-cavity": [3.9 * k, 13.05 * k, 0],
      maxillary: [maxX, maxY, maxZ],
      "velum-palate": [velumX, velumY, 0],
      "oral-tongue": [f.tongueCenter.x + 0.35 * k, f.tongueCenter.y + 0.95 * k, 0],
      "teeth-jet": [utFront.x, utFront.y - 0.1 * k, 0],
      "trachea-lungs": [gl.x - 0.1 * k, gl.y - 3.65 * k, 0],
    };

    for (const b of this.beacons) {
      const visible = b.spec.category === "new" ? showNew : showOld;
      b.group.visible = visible;
      if (!visible) continue;
      const p = posMap[b.spec.id];
      if (p) b.pos.set(p[0], p[1], p[2]);
      b.group.position.copy(b.pos);
      const isHover = hoveredId === b.spec.id;
      const sc = k * (isHover ? 1.55 : 1.0);
      b.group.scale.setScalar(sc);
      if (camera) {
        b.ring.quaternion.copy(camera.quaternion);
      }
      b.active = b.spec.category === "old" || spokenActive;
      const baseAlpha = b.active ? 1.0 : 0.42;
      b.dotMat.opacity = isHover ? 1.0 : 0.92 * baseAlpha;
      b.ringMat.opacity = isHover ? 0.98 : (0.45 + 0.25 * pulse) * baseAlpha;
    }
  }

  /** Returns the currently visible 3D part anchors for 2D projection & leader-line callouts. */
  visibleAnchors(): PartAnchor3D[] {
    if (!this.group.visible) return [];
    const out: PartAnchor3D[] = [];
    for (const b of this.beacons) {
      if (!b.group.visible) continue;
      out.push({ spec: b.spec, pos: b.pos, active: b.active });
    }
    return out;
  }

  dispose(): void {
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
  }
}

/**
 * Draw non-overlapping New vs. Old anatomical callouts, leader lines, legend strip,
 * and hover/click physics detail card on the 2D canvas overlay.
 * Returns the projected hitboxes for pointer hover/click picking.
 */
export function drawPartsOverlay(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  anchors: readonly PartAnchor3D[],
  project: (x: number, y: number, z: number) => [number, number],
  opts: {
    mode: PartsMapMode;
    spokenActive: boolean;
    isFemaleOrChild: boolean;
    hudVisible: boolean;
    hoveredId: string | null;
    pinnedId: string | null;
  },
): ProjectedPartHit[] {
  if (opts.mode === "off" || anchors.length === 0 || w < 220 || h < 200) return [];

  ctx.save();
  ctx.textBaseline = "middle";

  const pad = 12;
  const compact = w < 520;
  const topSafe = opts.hudVisible ? (compact ? 116 : 138) : 44;
  const bottomSafe = h - (opts.hudVisible ? 58 : 22);
  const pillH = 20;
  const minGap = 23;

  // ---- Top-center compact legend bar (shows New vs Old color key + counts) ----
  {
    const newCount = ANATOMY_PARTS.filter((p) => p.category === "new").length;
    const oldCount = ANATOMY_PARTS.filter((p) => p.category === "old").length;
    const legendTextNew = opts.spokenActive ? `新增/升级 NEW (${newCount})` : `新增/升级 NEW (${newCount} · Legacy关)`;
    const legendTextOld = `原有基础 OLD (${oldCount})`;
    ctx.font = '600 11px "Archivo", system-ui, sans-serif';
    const showNewLegend = opts.mode === "all" || opts.mode === "new";
    const showOldLegend = opts.mode === "all" || opts.mode === "old";
    const wNew = showNewLegend ? ctx.measureText(legendTextNew).width + 18 : 0;
    const wOld = showOldLegend ? ctx.measureText(legendTextOld).width + 18 : 0;
    const sep = showNewLegend && showOldLegend ? 12 : 0;
    const legW = wNew + wOld + sep + 16;
    const legH = 22;
    // Place centered at top when it fits cleanly between MUSCLE LOAD & NERVES, else directly below topSafe-28
    const fitsTopCenter = !opts.hudVisible || w >= 720;
    const lx = fitsTopCenter ? Math.round((w - legW) * 0.5) : pad;
    const ly = fitsTopCenter ? 14 : Math.max(14, topSafe - 26);

    if (lx >= 4 && lx + legW <= w - 4) {
      ctx.fillStyle = "rgba(6, 8, 12, 0.84)";
      ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
      ctx.lineWidth = 1;
      ctx.fillRect(lx, ly, legW, legH);
      ctx.strokeRect(lx + 0.5, ly + 0.5, legW - 1, legH - 1);

      let curX = lx + 10;
      const cy = ly + legH * 0.5;
      if (showNewLegend) {
        ctx.fillStyle = COL_NEW_CSS;
        ctx.beginPath();
        ctx.arc(curX + 3, cy, 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = opts.spokenActive ? "#e6fff5" : "#a8c7bc";
        ctx.textAlign = "left";
        ctx.fillText(legendTextNew, curX + 12, cy + 0.5);
        curX += wNew + sep;
      }
      if (showOldLegend) {
        ctx.fillStyle = COL_OLD_CSS;
        ctx.beginPath();
        ctx.arc(curX + 3, cy, 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#e2efff";
        ctx.textAlign = "left";
        ctx.fillText(legendTextOld, curX + 12, cy + 0.5);
      }
    }
  }

  // ---- Project every visible anchor and split into left / right columns ----
  interface RawRow {
    anchor: PartAnchor3D;
    ax: number;
    ay: number;
    side: "left" | "right";
    labelText: string;
    pillW: number;
    y: number;
  }

  ctx.font = '600 11px "Archivo", system-ui, sans-serif';
  const leftRows: RawRow[] = [];
  const rightRows: RawRow[] = [];

  for (const anchor of anchors) {
    const [ax, ay] = project(anchor.pos.x, anchor.pos.y, anchor.pos.z);
    if (!Number.isFinite(ax) || !Number.isFinite(ay)) continue;
    if (ax < -40 || ax > w + 40 || ay < -40 || ay > h + 40) continue;
    const labelText = compact ? anchor.spec.zh : anchor.spec.shortLabel;
    const tw = ctx.measureText(labelText).width;
    const pillW = Math.ceil(tw + 32); // 18px badge chip + padding
    const row: RawRow = {
      anchor,
      ax,
      ay,
      side: anchor.spec.side,
      labelText,
      pillW,
      y: Math.max(topSafe + pillH * 0.5, Math.min(bottomSafe - pillH * 0.5, ay)),
    };
    if (row.side === "left") leftRows.push(row);
    else rightRows.push(row);
  }

  // Iterative non-overlapping vertical relaxation inside [topSafe, bottomSafe]
  const relaxColumn = (rows: RawRow[]) => {
    if (rows.length === 0) return;
    rows.sort((a, b) => a.ay - b.ay);
    const lo = topSafe + pillH * 0.5;
    const hi = Math.max(lo, bottomSafe - pillH * 0.5);
    const step = rows.length > 1 ? Math.min(minGap, Math.max(19, (hi - lo) / (rows.length - 1))) : minGap;
    for (let pass = 0; pass < 4; pass++) {
      // Forward push down
      for (let i = 1; i < rows.length; i++) {
        if (rows[i].y - rows[i - 1].y < step) {
          rows[i].y = rows[i - 1].y + step;
        }
      }
      // Clamp bottom and push up
      if (rows[rows.length - 1].y > hi) rows[rows.length - 1].y = hi;
      for (let i = rows.length - 2; i >= 0; i--) {
        if (rows[i + 1].y - rows[i].y < step) {
          rows[i].y = rows[i + 1].y - step;
        }
      }
      if (rows[0].y < lo) rows[0].y = lo;
    }
  };

  relaxColumn(leftRows);
  relaxColumn(rightRows);

  const activeInspectId = opts.hoveredId ?? opts.pinnedId;
  const hits: ProjectedPartHit[] = [];

  const drawCol = (rows: RawRow[], side: "left" | "right") => {
    for (const r of rows) {
      const isNew = r.anchor.spec.category === "new";
      const accent = isNew ? COL_NEW_CSS : COL_OLD_CSS;
      const isFocus = activeInspectId === r.anchor.spec.id;
      const dimmed = activeInspectId !== null && !isFocus;
      const alpha = dimmed ? 0.45 : r.anchor.active ? 1.0 : 0.62;

      const pillX = side === "left" ? pad : w - pad - r.pillW;
      const pillY = Math.round(r.y - pillH * 0.5);
      const edgeX = side === "left" ? pillX + r.pillW : pillX;
      const elbowX = side === "left" ? Math.min(r.ax - 8, edgeX + 14) : Math.max(r.ax + 8, edgeX - 14);

      ctx.save();
      ctx.globalAlpha = alpha;

      // Leader line (anchor dot -> elbow -> pill edge)
      ctx.strokeStyle = isFocus ? accent : isNew ? "rgba(46, 232, 165, 0.62)" : "rgba(96, 165, 250, 0.60)";
      ctx.lineWidth = isFocus ? 1.6 : 1.0;
      ctx.beginPath();
      ctx.moveTo(r.ax, r.ay);
      ctx.lineTo(elbowX, r.y);
      ctx.lineTo(edgeX, r.y);
      ctx.stroke();

      // Anchor dot + focus halo
      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(r.ax, r.ay, isFocus ? 4.2 : 2.8, 0, Math.PI * 2);
      ctx.fill();
      if (isFocus) {
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(r.ax, r.ay, 8, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Pill body
      ctx.fillStyle = isFocus ? "rgba(8, 16, 18, 0.94)" : "rgba(6, 9, 13, 0.84)";
      ctx.strokeStyle = isFocus ? accent : isNew ? "rgba(46, 232, 165, 0.48)" : "rgba(96, 165, 250, 0.48)";
      ctx.lineWidth = isFocus ? 1.4 : 1.0;
      ctx.fillRect(pillX, pillY, r.pillW, pillH);
      ctx.strokeRect(pillX + 0.5, pillY + 0.5, r.pillW - 1, pillH - 1);

      // Left color-coded badge chip ("新" / "升" / "旧")
      ctx.fillStyle = isNew ? "rgba(46, 232, 165, 0.22)" : "rgba(96, 165, 250, 0.22)";
      ctx.fillRect(pillX + 1, pillY + 1, 18, pillH - 2);
      ctx.font = '700 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = accent;
      ctx.textAlign = "center";
      ctx.fillText(r.anchor.spec.badge, pillX + 10, pillY + pillH * 0.5 + 0.5);

      // Label text (>= 11px, crisp high-contrast off-white)
      ctx.font = '600 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = "#f5f7fa";
      ctx.textAlign = "left";
      ctx.fillText(r.labelText, pillX + 24, pillY + pillH * 0.5 + 0.5);

      ctx.restore();

      hits.push({
        spec: r.anchor.spec,
        ax: r.ax,
        ay: r.ay,
        pillX,
        pillY,
        pillW: r.pillW,
        pillH,
        active: r.anchor.active,
      });
    }
  };

  drawCol(leftRows, "left");
  drawCol(rightRows, "right");

  // ---- Hover / Click Inspector Card (floating cleanly above bottom footer) ----
  if (activeInspectId) {
    const hit = hits.find((item) => item.spec.id === activeInspectId);
    if (hit) {
      const sp = hit.spec;
      const isNew = sp.category === "new";
      const accent = isNew ? COL_NEW_CSS : COL_OLD_CSS;
      const statusTag = isNew ? (opts.spokenActive ? "Spoken EN 已启用" : "Legacy 模式关闭") : "原有基础底座";
      const titleLine = `[${sp.badge}] ${sp.zh} · ${sp.en}  (${statusTag})`;
      const detailLine = opts.isFemaleOrChild && sp.femaleDetail ? `${sp.detail} ｜ ${sp.femaleDetail}` : sp.detail;

      const cardW = Math.min(w - pad * 2, 540);
      const cardH = 44;
      const cx = Math.round((w - cardW) * 0.5);
      const cy = Math.max(topSafe, bottomSafe - cardH - 4);

      ctx.fillStyle = "rgba(6, 10, 14, 0.94)";
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.2;
      ctx.fillRect(cx, cy, cardW, cardH);
      ctx.strokeRect(cx + 0.5, cy + 0.5, cardW - 1, cardH - 1);

      ctx.fillStyle = accent;
      ctx.fillRect(cx + 1, cy + 1, 3, cardH - 2);

      ctx.font = '700 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = accent;
      ctx.textAlign = "left";
      ctx.fillText(titleLine, cx + 12, cy + 14, cardW - 22);

      ctx.font = '500 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = "#eef2f7";
      ctx.fillText(detailLine, cx + 12, cy + 31, cardW - 22);
    }
  }

  ctx.restore();
  return hits;
}

/** Hit-test pointer coordinates against projected 3D part pills and anchor dots. */
export function hitTestPartsOverlay(hits: readonly ProjectedPartHit[], sx: number, sy: number): string | null {
  // Check label pills first (exact box)
  for (const h of hits) {
    if (sx >= h.pillX && sx <= h.pillX + h.pillW && sy >= h.pillY && sy <= h.pillY + h.pillH) {
      return h.spec.id;
    }
  }
  // Then check 3D anchor dots (14px radius)
  let best: string | null = null;
  let bestD = 14;
  for (const h of hits) {
    const d = Math.hypot(h.ax - sx, h.ay - sy);
    if (d < bestD) {
      bestD = d;
      best = h.spec.id;
    }
  }
  return best;
}
