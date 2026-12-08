/**
 * Live translucent glass-mucosa Throat, Pharynx, Larynx, Palate, Dental Arches, Lips & Cutaway Face Shell.
 * Driven 100% in real time from CHIMERA's HumanFrame & HumanArtic so the translucent throat and mouth
 * wrap anatomically around the real BodyParts3D CT tongue, extrinsic muscles, hyoid bone, and epiglottis.
 *
 * Uses a near-side cutaway window + Fresnel glass transparency so internal wet CT organs stay razor-sharp
 * while curved throat walls, palate, teeth, and moving lips glow with crisp translucent edge highlights.
 */
import * as THREE from "three";
import type { HumanArtic, HumanFrame } from "../../wasm/types.ts";
import type { TelemetryMessage } from "../../worklet/protocol.ts";
import type { VoiceModel } from "../analysis.ts";
import { applyFresnelGlass } from "./bioMaterials.ts";
import { buildProfile } from "./profile.ts";
import type { Vec } from "./geom.ts";

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/** Resample 2D polyline uniformly by arc length into `n` points. */
function sample2D(pts: Vec[], n: number, out: Vec[]): void {
  const m = pts.length;
  if (m === 0) return;
  if (m === 1) {
    for (let i = 0; i < n; i++) out[i] = { x: pts[0].x, y: pts[0].y };
    return;
  }
  const cum = new Float64Array(m);
  for (let i = 1; i < m; i++) cum[i] = cum[i - 1] + Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
  const tot = Math.max(1e-6, cum[m - 1]);
  let j = 0;
  for (let i = 0; i < n; i++) {
    const d = (i / (n - 1)) * tot;
    while (j < m - 2 && cum[j + 1] < d) j++;
    const seg = Math.max(1e-6, cum[j + 1] - cum[j]);
    const t = clamp((d - cum[j]) / seg, 0, 1);
    out[i] = { x: pts[j].x + (pts[j + 1].x - pts[j].x) * t, y: pts[j].y + (pts[j + 1].y - pts[j].y) * t };
  }
}

const AIRWAY_SEGS = 54;
const AIRWAY_ARC = 24;
const LIP_SEGS = 28;
const LIP_RAD = 14;
const VELUM_SEGS = 20;
const VELUM_RAD = 14;
const PROFILE_SEGS = 44;
const PROFILE_ARC = 18;
const ARCH_SEGS = 24;
const ARCH_RAD = 10;

export class BioTranslucentTract {
  readonly group = new THREE.Group();

  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];

  private readonly throatGlassMat: THREE.MeshPhysicalMaterial;
  private readonly lipGlassMat: THREE.MeshPhysicalMaterial;
  private readonly velumGlassMat: THREE.MeshPhysicalMaterial;
  private readonly toothGlassMat: THREE.MeshPhysicalMaterial;
  private readonly skinGlassMat: THREE.MeshPhysicalMaterial;
  private readonly foldMat: THREE.MeshPhysicalMaterial;

  // Dynamic cutaway airway shell (larynx + pharynx + oral cavity)
  private readonly airwayGeom: THREE.BufferGeometry;
  private readonly airwayPos: Float32Array;

  // Translucent trachea cylinder + rings below glottis
  private readonly tracheaMesh: THREE.Mesh;
  private readonly tracheaRings: THREE.Mesh[] = [];

  // Dynamic translucent upper & lower lips
  private readonly upLipGeom: THREE.BufferGeometry;
  private readonly upLipPos: Float32Array;
  private readonly loLipGeom: THREE.BufferGeometry;
  private readonly loLipPos: Float32Array;
  private readonly lipSample: Vec[] = new Array(LIP_SEGS + 1);

  // Dynamic translucent soft palate & uvula
  private readonly velumGeom: THREE.BufferGeometry;
  private readonly velumPos: Float32Array;
  private readonly velumSample: Vec[] = new Array(VELUM_SEGS + 1);

  // Translucent upper & lower dental arches
  private readonly upTeethGeom: THREE.BufferGeometry;
  private readonly upTeethPos: Float32Array;
  private readonly loTeethGeom: THREE.BufferGeometry;
  private readonly loTeethPos: Float32Array;

  // Subtle translucent cutaway face/chin/neck contour
  private readonly faceGeom: THREE.BufferGeometry;
  private readonly facePos: Float32Array;
  private readonly profileSample: Vec[] = new Array(PROFILE_SEGS + 1);

  // Live vibrating vocal folds inside translucent larynx
  private readonly foldL: THREE.Mesh;
  private readonly foldR: THREE.Mesh;

  private readonly tmp = new THREE.Vector3();

  constructor() {
    // ---- Translucent Fresnel Glass-Mucosa Materials
    this.throatGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xe88ca0),
      roughness: 0.16,
      metalness: 0.0,
      clearcoat: 0.9,
      clearcoatRoughness: 0.1,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.throatGlassMat, 0xff8ea6, 0.06, 0.44, 1.9);

    this.lipGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xf07892),
      roughness: 0.18,
      metalness: 0.0,
      clearcoat: 0.95,
      clearcoatRoughness: 0.1,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.lipGlassMat, 0xff9cb2, 0.12, 0.56, 1.8);

    this.velumGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xf0a2b0),
      roughness: 0.2,
      clearcoat: 0.9,
      clearcoatRoughness: 0.12,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.velumGlassMat, 0xffb8c6, 0.14, 0.52, 1.8);

    this.toothGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xf5efe6),
      roughness: 0.18,
      clearcoat: 0.85,
      clearcoatRoughness: 0.12,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.toothGlassMat, 0xfff8f0, 0.12, 0.50, 1.7);

    this.skinGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xc89aa8),
      roughness: 0.22,
      clearcoat: 0.7,
      clearcoatRoughness: 0.18,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.skinGlassMat, 0xd8b8ff, 0.025, 0.28, 2.3);

    this.foldMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xfff0ec),
      roughness: 0.2,
      clearcoat: 0.9,
      emissive: new THREE.Color(0xff5272),
      emissiveIntensity: 0.22,
    });

    this.materials.push(this.throatGlassMat, this.lipGlassMat, this.velumGlassMat, this.toothGlassMat, this.skinGlassMat, this.foldMat);

    // Helper for indexed grid BufferGeometry
    const makeGrid = (rows: number, cols: number, flip = false): { geom: THREE.BufferGeometry; pos: Float32Array } => {
      const pos = new Float32Array((rows + 1) * (cols + 1) * 3);
      const idx: number[] = [];
      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          const a = i * (cols + 1) + j;
          const b = (i + 1) * (cols + 1) + j;
          const c = (i + 1) * (cols + 1) + j + 1;
          const d = i * (cols + 1) + j + 1;
          if (flip) idx.push(a, d, b, b, d, c);
          else idx.push(a, b, d, b, c, d);
        }
      }
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      geom.setIndex(idx);
      this.geometries.push(geom);
      return { geom, pos };
    };

    // 1. Cutaway Airway / Throat Shell
    {
      const g = makeGrid(AIRWAY_SEGS, AIRWAY_ARC);
      this.airwayGeom = g.geom;
      this.airwayPos = g.pos;
      const mesh = new THREE.Mesh(this.airwayGeom, this.throatGlassMat);
      mesh.frustumCulled = false;
      mesh.renderOrder = 4;
      this.group.add(mesh);
    }

    // 2. Translucent Trachea Tube & Cartilage Rings below glottis
    {
      const trGeo = new THREE.CylinderGeometry(0.92, 0.88, 4.2, 24, 1, true, Math.PI * 0.28, Math.PI * 1.44);
      const rGeo = new THREE.TorusGeometry(0.94, 0.1, 8, 22, Math.PI * 1.44);
      this.geometries.push(trGeo, rGeo);
      this.tracheaMesh = new THREE.Mesh(trGeo, this.throatGlassMat);
      this.tracheaMesh.renderOrder = 3;
      this.group.add(this.tracheaMesh);
      for (let i = 0; i < 5; i++) {
        const ring = new THREE.Mesh(rGeo, this.toothGlassMat);
        ring.rotation.x = Math.PI / 2;
        ring.rotation.z = Math.PI * 0.78;
        ring.renderOrder = 3;
        this.tracheaRings.push(ring);
        this.group.add(ring);
      }
    }

    // 3. Translucent Sculpted Upper & Lower Lips
    {
      const up = makeGrid(LIP_SEGS, LIP_RAD, true);
      this.upLipGeom = up.geom;
      this.upLipPos = up.pos;
      const upM = new THREE.Mesh(this.upLipGeom, this.lipGlassMat);
      upM.frustumCulled = false;
      upM.renderOrder = 5;
      this.group.add(upM);

      const lo = makeGrid(LIP_SEGS, LIP_RAD, true);
      this.loLipGeom = lo.geom;
      this.loLipPos = lo.pos;
      const loM = new THREE.Mesh(this.loLipGeom, this.lipGlassMat);
      loM.frustumCulled = false;
      loM.renderOrder = 5;
      this.group.add(loM);
    }

    // 4. Translucent Soft Palate & Uvula
    {
      const v = makeGrid(VELUM_SEGS, VELUM_RAD);
      this.velumGeom = v.geom;
      this.velumPos = v.pos;
      const vm = new THREE.Mesh(this.velumGeom, this.velumGlassMat);
      vm.frustumCulled = false;
      vm.renderOrder = 4;
      this.group.add(vm);
    }

    // 5. Translucent Upper & Lower Dental Arches
    {
      const ut = makeGrid(ARCH_SEGS, ARCH_RAD, true);
      this.upTeethGeom = ut.geom;
      this.upTeethPos = ut.pos;
      const um = new THREE.Mesh(this.upTeethGeom, this.toothGlassMat);
      um.frustumCulled = false;
      um.renderOrder = 3;
      this.group.add(um);

      const lt = makeGrid(ARCH_SEGS, ARCH_RAD, true);
      this.loTeethGeom = lt.geom;
      this.loTeethPos = lt.pos;
      const lm = new THREE.Mesh(this.loTeethGeom, this.toothGlassMat);
      lm.frustumCulled = false;
      lm.renderOrder = 3;
      this.group.add(lm);
    }

    // 6. Subtle Translucent Cutaway Face / Chin / Anterior Throat Profile Shell
    {
      const fc = makeGrid(PROFILE_SEGS, PROFILE_ARC);
      this.faceGeom = fc.geom;
      this.facePos = fc.pos;
      const fm = new THREE.Mesh(this.faceGeom, this.skinGlassMat);
      fm.frustumCulled = false;
      fm.renderOrder = 6;
      this.group.add(fm);
    }

    // 7. Vibrating Vocal Folds inside translucent larynx
    const foldGeo = new THREE.CapsuleGeometry(0.14, 0.95, 6, 12);
    this.geometries.push(foldGeo);
    this.foldL = new THREE.Mesh(foldGeo, this.foldMat);
    this.foldR = new THREE.Mesh(foldGeo, this.foldMat);
    this.foldL.rotation.z = Math.PI / 2;
    this.foldR.rotation.z = Math.PI / 2;
    this.group.add(this.foldL, this.foldR);
  }

  /** Update a translucent horseshoe lip or dental arch buffer. */
  private updateArch(
    geom: THREE.BufferGeometry,
    pos: Float32Array,
    segs: number,
    rad: number,
    frontX: number,
    frontY: number,
    backX: number,
    backY: number,
    halfW: number,
    rxBase: number,
    ryBase: number,
    cutNear: boolean,
  ): void {
    const cols = rad + 1;
    // If cutNear, keep far side (-z) and anterior midline slightly past 0 so near side stays open
    const tStart = cutNear ? -1.0 : -1.0;
    const tEnd = cutNear ? 0.55 : 1.0;
    for (let i = 0; i <= segs; i++) {
      const u = i / segs;
      const s = tStart + (tEnd - tStart) * u; // -1 (far corner) .. 0 (midline) .. +1 (near corner)
      const absS = Math.abs(s);
      const arch = 1 - absS * absS;
      const cx = backX + (frontX - backX) * arch;
      const cy = backY + (frontY - backY) * arch;
      const cz = s * halfW;

      // Tangent along arch
      const dx = -2 * s * (frontX - backX);
      const dy = -2 * s * (frontY - backY);
      const dz = halfW;
      const tl = Math.max(1e-6, Math.hypot(dx, dy, dz));
      const tx = dx / tl, ty = dy / tl, tz = dz / tl;

      // Normal roughly in XZ plane outward + Y up
      const nx = tz, ny = 0, nz = -tx;
      const nl = Math.max(1e-6, Math.hypot(nx, ny, nz));
      const b1x = nx / nl, b1y = 0, b1z = nz / nl;
      const b2x = 0, b2y = 1, b2z = 0;

      const cap = i === 0 || i === segs ? 0.0 : 1.0;
      const taper = 0.55 + 0.45 * Math.cos(absS * Math.PI * 0.48);
      const rx = cap * rxBase * taper;
      const ry = cap * ryBase * taper;

      for (let j = 0; j <= rad; j++) {
        const phi = (j / rad) * Math.PI * 2;
        const cs = Math.cos(phi), sn = Math.sin(phi);
        const k = (i * cols + j) * 3;
        pos[k] = cx + b1x * rx * cs + b2x * ry * sn;
        pos[k + 1] = cy + b1y * rx * cs + b2y * ry * sn;
        pos[k + 2] = cz + b1z * rx * cs + b2z * ry * sn;
      }
    }
    geom.attributes.position.needsUpdate = true;
    geom.computeVertexNormals();
  }

  update(model: VoiceModel, f: HumanFrame, a: HumanArtic, tele: TelemetryMessage | null, facing: 1 | -1): void {
    const k = model.tract.scale;
    const grid = f.grid;
    if (grid.length < 4) return;

    // 1. ---- Translucent Cutaway Throat & Oral Cavity Airway Shell (from f.grid!)
    // Open on the viewer side (+z when facing=1, -z when facing=-1) so internal wet CT tongue is unobstructed
    {
      const cols = AIRWAY_ARC + 1;
      // Angle phi = 0 is outer wall (back of pharynx / roof of palate), PI is inner wall (tongue/anterior larynx)
      // Far side is -z*facing; keep ~225° wrap covering back/roof/floor/far-cheek while opening near side!
      const phiStart = facing > 0 ? -Math.PI * 0.30 : -Math.PI * 0.95;
      const phiEnd = facing > 0 ? Math.PI * 0.95 : Math.PI * 0.30;

      for (let i = 0; i <= AIRWAY_SEGS; i++) {
        const u = i / AIRWAY_SEGS;
        const gf = u * (grid.length - 1);
        const gi = Math.min(grid.length - 2, Math.floor(gf));
        const frac = gf - gi;
        const g0 = grid[gi], g1 = grid[gi + 1];

        const ix = g0.inner.x + (g1.inner.x - g0.inner.x) * frac;
        const iy = g0.inner.y + (g1.inner.y - g0.inner.y) * frac;
        const ox = g0.outer.x + (g1.outer.x - g0.outer.x) * frac;
        const oy = g0.outer.y + (g1.outer.y - g0.outer.y) * frac;
        const mx = (ix + ox) * 0.5;
        const my = (iy + oy) * 0.5;
        const dx = ox - mx;
        const dy = oy - my;
        const dHalf = Math.max(0.28 * k, Math.hypot(dx, dy));
        const area = Math.max(0.25 * k * k, g0.area + (g1.area - g0.area) * frac);
        // True anatomical elliptical half-width clamped to realistic oral/pharyngeal breadth
        const zRad = clamp(area / (Math.PI * dHalf) * 1.15, 0.95 * k, 2.85 * k);
        const nx = dx / Math.max(1e-5, Math.hypot(dx, dy));
        const ny = dy / Math.max(1e-5, Math.hypot(dx, dy));

        for (let j = 0; j <= AIRWAY_ARC; j++) {
          const phi = phiStart + ((phiEnd - phiStart) * j) / AIRWAY_ARC;
          // cos(phi) along outer-inner axis, sin(phi) along -z*facing (far side)
          const cs = Math.cos(phi);
          const sn = Math.sin(phi);
          const idx = (i * cols + j) * 3;
          this.airwayPos[idx] = mx + nx * dHalf * 1.12 * cs;
          this.airwayPos[idx + 1] = my + ny * dHalf * 1.12 * cs;
          this.airwayPos[idx + 2] = -facing * sn * zRad;
        }
      }
      this.airwayGeom.attributes.position.needsUpdate = true;
      this.airwayGeom.computeVertexNormals();
    }

    // 2. ---- Translucent Trachea & Vocal Folds at Glottis
    const gl = f.glottis;
    this.tracheaMesh.position.set(gl.x - 0.1 * k, gl.y - 1.9 * k, 0);
    this.tracheaMesh.scale.setScalar(k);
    this.tracheaMesh.rotation.y = facing > 0 ? Math.PI * 0.55 : -Math.PI * 0.55;
    for (let i = 0; i < this.tracheaRings.length; i++) {
      this.tracheaRings[i].position.set(gl.x - 0.1 * k, gl.y - (0.55 + i * 0.65) * k, 0);
      this.tracheaRings[i].scale.setScalar(k);
    }

    let open = 0.14 * k;
    let voicing = 0;
    if (tele) {
      voicing = clamp(tele.t.voicing, 0, 1);
      const area = tele.t.glottalArea.length ? tele.t.glottalArea[tele.t.glottalArea.length - 1] : 0;
      open = clamp(0.08 + area * 0.9, 0.05, 0.45) * k;
    }
    this.foldL.position.set(gl.x + 0.05 * k, gl.y + 0.1 * k, -open);
    this.foldR.position.set(gl.x + 0.05 * k, gl.y + 0.1 * k, open);
    this.foldL.scale.setScalar(k);
    this.foldR.scale.setScalar(k);
    this.foldMat.emissiveIntensity = 0.16 + voicing * 0.85;

    // 3. ---- Translucent Sculpted Upper & Lower Lips (live lipAp, lipProt, lipWidth!)
    const upLipTip = f.upperLip[Math.min(f.upperLip.length - 1, 6)];
    const loLipTip = f.lowerLip[Math.min(f.lowerLip.length - 1, 6)];
    const lipHalfW = (1.65 + 1.15 * a.lipWidth) * k;
    const cornerX = (upLipTip.x + loLipTip.x) * 0.5 - (1.45 + 0.35 * a.lipProt) * k;
    const cornerY = (upLipTip.y + loLipTip.y) * 0.5;
    this.updateArch(
      this.upLipGeom, this.upLipPos, LIP_SEGS, LIP_RAD,
      upLipTip.x + 0.15 * k, upLipTip.y + 0.22 * k,
      cornerX, cornerY + 0.08 * k,
      lipHalfW, 0.48 * k, 0.42 * k, false,
    );
    this.updateArch(
      this.loLipGeom, this.loLipPos, LIP_SEGS, LIP_RAD,
      loLipTip.x + 0.12 * k, loLipTip.y - 0.24 * k,
      cornerX, cornerY - 0.08 * k,
      lipHalfW, 0.52 * k, 0.46 * k, false,
    );

    // 4. ---- Translucent Soft Palate & Uvula (live a.velum!)
    sample2D(f.velum, VELUM_SEGS + 1, this.velumSample);
    {
      const cols = VELUM_RAD + 1;
      for (let i = 0; i <= VELUM_SEGS; i++) {
        const u = i / VELUM_SEGS;
        const pt = this.velumSample[i];
        const prev = this.velumSample[Math.max(0, i - 1)];
        const next = this.velumSample[Math.min(VELUM_SEGS, i + 1)];
        let tx = next.x - prev.x, ty = next.y - prev.y;
        const tl = Math.max(1e-6, Math.hypot(tx, ty));
        tx /= tl; ty /= tl;
        const nx = -ty, ny = tx;
        const cap = i === 0 || i === VELUM_SEGS ? 0.0 : 1.0;
        const isUvula = u > 0.65;
        const wRad = cap * (isUvula ? 0.45 : 1.85 * (1 - 0.62 * u)) * k;
        const hRad = cap * (isUvula ? 0.38 : 0.34) * k;
        for (let j = 0; j <= VELUM_RAD; j++) {
          const phi = (j / VELUM_RAD) * Math.PI * 2;
          const idx = (i * cols + j) * 3;
          this.velumPos[idx] = pt.x + nx * Math.sin(phi) * hRad;
          this.velumPos[idx + 1] = pt.y + ny * Math.sin(phi) * hRad;
          this.velumPos[idx + 2] = Math.cos(phi) * wRad;
        }
      }
      this.velumGeom.attributes.position.needsUpdate = true;
      this.velumGeom.computeVertexNormals();
    }

    // 5. ---- Translucent Upper & Lower Dental Arches (lower rotates with jaw!)
    const G = buildProfile(model, f, a);
    const utFront = f.upperTeeth[0] ?? { x: 6.1 * k, y: 8.1 * k };
    const ltFront = G.lowerTeeth[0] ?? { x: 5.9 * k, y: 7.0 * k };
    this.updateArch(
      this.upTeethGeom, this.upTeethPos, ARCH_SEGS, ARCH_RAD,
      utFront.x, utFront.y - 0.15 * k,
      utFront.x - 3.6 * k, utFront.y + 0.1 * k,
      2.35 * k, 0.30 * k, 0.44 * k, true,
    );
    this.updateArch(
      this.loTeethGeom, this.loTeethPos, ARCH_SEGS, ARCH_RAD,
      ltFront.x, ltFront.y + 0.15 * k,
      ltFront.x - 3.4 * k, ltFront.y + 0.25 * k,
      2.18 * k, 0.28 * k, 0.40 * k, true,
    );

    // 6. ---- Subtle Translucent Cutaway Face / Chin / Anterior Throat Profile Shell
    // Combines lower throat/chin (G.skinLower) through mouth into upper lip/nose bridge (G.skinUpper)
    // Swept only across the far hemisphere (-z*facing) so it frames the anatomy cleanly like a medical cutaway!
    {
      const combined: Vec[] = [];
      // Keep only the neck -> chin -> lips -> nose region (y from -1.5*k to 13.5*k)
      for (const p of G.skinLower) {
        if (p.y >= -1.8 * k && p.y <= 13.5 * k) combined.push(p);
      }
      for (const p of G.skinUpper) {
        if (p.y >= 7.5 * k && p.y <= 13.5 * k) combined.push(p);
      }
      if (combined.length >= 4) {
        sample2D(combined, PROFILE_SEGS + 1, this.profileSample);
        const cols = PROFILE_ARC + 1;
        for (let i = 0; i <= PROFILE_SEGS; i++) {
          const p = this.profileSample[i];
          const u = i / PROFILE_SEGS;
          // Sweep from anterior midline (angle 0) back around the far cheek/neck side (angle ~0.62*PI)
          const wRad = (4.6 + 1.1 * Math.sin(u * Math.PI)) * k;
          for (let j = 0; j <= PROFILE_ARC; j++) {
            const v = j / PROFILE_ARC;
            const th = v * Math.PI * 0.58;
            const x = p.x - (1 - Math.cos(th)) * 5.2 * k;
            const z = -facing * Math.sin(th) * wRad;
            const idx = (i * cols + j) * 3;
            this.facePos[idx] = x;
            this.facePos[idx + 1] = p.y;
            this.facePos[idx + 2] = z;
          }
        }
        this.faceGeom.attributes.position.needsUpdate = true;
        this.faceGeom.computeVertexNormals();
      }
    }
  }

  dispose(): void {
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
  }
}
