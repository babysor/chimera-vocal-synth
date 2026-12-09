/**
 * Optional pure-physical cloned speaker presets (Chassis v5.2: 67-dim VoiceProfile +
 * full 2x2 vowel-space affine + f0Gain, fitted with Dual SV WavLM-SV + ECAPA2, GPU LPC-14
 * bandwidth supervision & 3-band Boersma HNR on 48 kHz TSP studio voices:
 * 36 unseen sentences: ECAPA2 0.2356 / ID 69.4% (Female 100.0% 18/18!), WavLM-SV 0.8027 / ID 80.6%,
 * UTMOS 3.669, Whisper WER 8.08%) while keeping the default voice bit-identical.
 */
import type { VoiceProfile, VowelAffine } from "../wasm/types.ts";
import type { BodyName } from "../worklet/protocol.ts";

export interface VoicePresetItem {
  id: string;
  label: string;
  body: BodyName;
  f0Hz: number;
  accent: number;
  profile: VoiceProfile;
}

export interface ProfilePlanExtras {
  vowelAffine?: VowelAffine;
  f0Decl?: number;
  vowelDurScale?: number;
  endBreath?: number;
  f0Gain?: number;
}

const finite = (x: number | undefined, lo: number, hi: number): number | undefined =>
  typeof x === "number" && Number.isFinite(x) ? Math.min(hi, Math.max(lo, x)) : undefined;

/** Extract Chassis v5 planner & prosody fields from a VoiceProfile (mirrors Rust `VoiceProfile::vowel_affine`). */
export function profilePlanExtras(p: VoiceProfile): ProfilePlanExtras {
  const af: VowelAffine = {
    tbXx: finite(p.vowelTbXx ?? p.vowelTbXX, 0.6, 1.4) ?? 1.0,
    tbYy: finite(p.vowelTbYy ?? p.vowelTbYY, 0.6, 1.4) ?? 1.0,
    tbXy: finite(p.vowelTbXy ?? p.vowelTbXY, -0.45, 0.45) ?? 0.0,
    tbYx: finite(p.vowelTbYx ?? p.vowelTbYX, -0.45, 0.45) ?? 0.0,
    tbXShift: finite(p.vowelTbXShift, -0.5, 0.5) ?? 0.0,
    tbYShift: finite(p.vowelTbYShift, -0.45, 0.45) ?? 0.0,
    jawScale: finite(p.vowelJawScale, 0.6, 1.45) ?? 1.0,
    jawShift: finite(p.vowelJawShift, -0.3, 0.3) ?? 0.0,
    lipRound: finite(p.vowelLipRound, 0.5, 1.5) ?? 1.0,
    rootShift: finite(p.vowelRootShift, -0.5, 0.5) ?? 0.0,
    rhoticCurl: finite(p.rhoticCurl, 0.55, 1.45) ?? 1.0,
  };
  const hasAffine =
    af.tbXx !== 1 || af.tbYy !== 1 || af.tbXy !== 0 || af.tbYx !== 0 ||
    af.tbXShift !== 0 || af.tbYShift !== 0 || af.jawScale !== 1 ||
    af.jawShift !== 0 || af.lipRound !== 1 || af.rootShift !== 0 || af.rhoticCurl !== 1;
  const out: ProfilePlanExtras = {};
  if (hasAffine) out.vowelAffine = af;
  const f0Decl = finite(p.f0Decl, 0.04, 0.36);
  const vowelDurScale = finite(p.vowelDurScale, 0.75, 1.35);
  const endBreath = finite(p.endBreath, 0.62, 1.05);
  const f0Gain = finite(p.f0Gain, 0.6, 1.75);
  if (f0Decl !== undefined) out.f0Decl = f0Decl;
  if (vowelDurScale !== undefined) out.vowelDurScale = vowelDurScale;
  if (endBreath !== undefined) out.endBreath = endBreath;
  if (f0Gain !== undefined) out.f0Gain = f0Gain;
  return out;
}

export const CLONED_VOICE_PRESETS: readonly VoicePresetItem[] = [
  {
    id: "ml",
    label: "ML \u00b7 Deep Baritone ~83 Hz",
    body: "male",
    f0Hz: 85.57,
    accent: 0.1328,
    profile: {
      base: "male", name: "ML_Deep Baritone (~83 Hz)", f0Hz: 85.57, accent: 0.1328, pharynxScale: 1.07097, oralScale: 1.05255,
      tracheaScale: 1.08088, nasalScale: 1.10498, valleculaScale: 0.59164, nasalCoupling: 1.12363, pharynxWallR: 0.80637,
      oralWallR: 1.34077, wallMassScale: 1.05156, thermalLossScale: 0.7713, lipRadiation: 1.42582, tracheaRad: 0.07898,
      larynxOffset: 0.0851, epilarynx: 0.75546, rootOffset: -0.01752, tension: 0.64371, brightness: 0.29197, breathiness: 0.06544,
      oqDelta: -0.02486, zipperWedgeMs: 0.28505, returnFilletMs: 0.04885, skew2: 0.57519, sheenScale: 0.60827,
      tailCreak: 0.42099, mucosaR: 1.75441, mucosaHz: 548.3, pharynxAreaScale: 0.81115, oralAreaScale: 0.93349,
      lipAreaScale: 0.89404, dpCouple: 0.54155, onsetCouple: 0.75618, f0PerCm: 0.49833, sphenoidScale: 1.73904,
      mucosalLag: 0.01816, oralAreaTaper: 0.02029, fossaScale: 0.83503, fossaAreaScale: 1.59701, glottalNoiseScale: 1.40033,
      posteriorGap: 0.02082, sourceDrift: 0.01296, effortSharp: 0.26041, effortOq: -0.19971, sheenBandScale: 0.98131,
      f0TiltCouple: 0.52359, tractCos1: -0.13166, tractCos2: 0.03821, tractCos3: 0.09789, tractCos4: -0.02109,
      tractCos5: 0.08482, tractCos6: 0.14526, tractCos7: 0.21389, tractCos8: -0.09272, lipBaffle: 0.85078, thermalHz: 2390.87,
      openAspLow: 0.10943, vowelTbXx: 1.13203, vowelTbYy: 0.8696, vowelTbXy: 0.01095, vowelTbYx: -0.02566, vowelTbXShift: -0.06567,
      vowelTbYShift: -0.02643, vowelJawScale: 1.20014, vowelLipRound: 1.07988, rhoticCurl: 0.96913, f0Decl: 0.13102,
      vowelDurScale: 0.9705, endBreath: 0.82802, f0Gain: 0.93885,
    },
  },
  {
    id: "mf",
    label: "MF \u00b7 Warm Male ~114 Hz",
    body: "male",
    f0Hz: 121.72,
    accent: 0.2367,
    profile: {
      base: "male", name: "MF_Warm Dark Male (~114 Hz)", f0Hz: 121.72, accent: 0.2367, pharynxScale: 0.98011,
      oralScale: 1.03065, tracheaScale: 1.04379, nasalScale: 1.07908, valleculaScale: 1.37482, nasalCoupling: 1.43843,
      pharynxWallR: 0.67155, oralWallR: 1.37649, wallMassScale: 1.26951, thermalLossScale: 1.46933, lipRadiation: 1.78601,
      tracheaRad: 0.09528, larynxOffset: -0.31464, epilarynx: 0.77436, rootOffset: 0.22997, tension: 0.68589,
      brightness: 0.27914, breathiness: 0.08635, oqDelta: -0.04406, zipperWedgeMs: 0.22191, returnFilletMs: 0.08322,
      skew2: 0.55136, sheenScale: 1.02331, tailCreak: 0.37545, mucosaR: 0.94021, mucosaHz: 650.94, pharynxAreaScale: 1.05801,
      oralAreaScale: 1.02326, lipAreaScale: 1.04079, dpCouple: 1.08044, onsetCouple: 0.84121, f0PerCm: 0.57598,
      sphenoidScale: 1.66569, mucosalLag: 0.00761, oralAreaTaper: -0.12637, fossaScale: 0.85088, fossaAreaScale: 0.63428,
      glottalNoiseScale: 1.33754, sourceDrift: 0.0051, effortSharp: 0.53941, effortOq: -0.17248, openAspiration: 0.5415,
      sheenBandScale: 0.95778, f0TiltCouple: -0.1681, returnJitter: 0.07872, tractCos1: -0.15261, tractCos2: -0.05379,
      tractCos3: -0.09459, tractCos4: 0.04523, tractCos5: -0.15594, tractCos6: -0.11955, tractCos7: -0.06765,
      tractCos8: 0.01202, lipBaffle: 0.75426, thermalHz: 2205.88, vowelTbXx: 1.05174, vowelTbYy: 0.99474, vowelTbXy: -0.08515,
      vowelTbYx: 0.20594, vowelTbXShift: 0.04421, vowelTbYShift: -0.13647, vowelJawScale: 0.88934, vowelLipRound: 1.1771,
      rhoticCurl: 1.02402, f0Decl: 0.31406, vowelDurScale: 1.11227, endBreath: 0.73072, f0Gain: 1.2,
    },
  },
  {
    id: "mh",
    label: "MH \u00b7 Bright Tenor ~137 Hz",
    body: "male",
    f0Hz: 136.86,
    accent: 0.1662,
    profile: {
      base: "male", name: "MH_Bright Tenor (~137 Hz)", f0Hz: 136.86, accent: 0.1662, pharynxScale: 1.05838, oralScale: 1.00705,
      tracheaScale: 1.06845, nasalScale: 1.00893, valleculaScale: 1.53996, nasalCoupling: 0.95747, pharynxWallR: 0.90823,
      oralWallR: 0.95598, wallMassScale: 1.22689, thermalLossScale: 0.89581, lipRadiation: 1.91991, tracheaRad: 0.23065,
      larynxOffset: 0.23109, epilarynx: 0.91626, rootOffset: 0.08214, tension: 0.48763, brightness: 0.26522, breathiness: 0.07225,
      oqDelta: -0.01112, zipperWedgeMs: 0.20077, returnFilletMs: 0.06622, skew2: 0.60035, sheenScale: 1.47677,
      tailCreak: 0.14802, mucosaR: 0.78507, mucosaHz: 512.17, pharynxAreaScale: 0.80838, oralAreaScale: 1.0078,
      lipAreaScale: 1.01026, dpCouple: 0.68713, onsetCouple: 0.63606, f0PerCm: 0.5067, sphenoidScale: 1.62433,
      mucosalLag: -0.00512, oralAreaTaper: 0.05093, fossaScale: 0.66426, fossaAreaScale: 1.6785, glottalNoiseScale: 0.82437,
      posteriorGap: 0.00234, sourceDrift: 0.00797, effortSharp: 0.52378, effortOq: -0.25575, sheenBandScale: 1.41829,
      f0TiltCouple: 0.44789, returnJitter: 0.03497, tractCos1: -0.00824, tractCos2: -0.0294, tractCos3: -0.12526,
      tractCos4: 0.02573, tractCos5: -0.22007, tractCos6: 0.12671, tractCos7: 0.15626, tractCos8: 0.12035, lipBaffle: 0.58631,
      thermalHz: 3013.62, vowelTbXx: 1.20429, vowelTbYy: 0.94359, vowelTbXy: 0.11834, vowelTbYx: 0.18924, vowelTbXShift: -0.27461,
      vowelTbYShift: -0.04618, vowelJawScale: 0.90229, vowelLipRound: 1.06598, rhoticCurl: 1.22469, f0Decl: 0.19641,
      vowelDurScale: 0.91429, endBreath: 0.66054, f0Gain: 0.76211,
    },
  },
  {
    id: "fi",
    label: "FI \u00b7 Low Alto ~160 Hz",
    body: "female",
    f0Hz: 150.06,
    accent: 0.2906,
    profile: {
      base: "female", name: "FI_Low Alto (~160 Hz)", f0Hz: 150.06, accent: 0.2906, pharynxScale: 0.97396, oralScale: 1.09976,
      tracheaScale: 0.9388, nasalScale: 1.18514, valleculaScale: 1.18966, nasalCoupling: 0.76184, pharynxWallR: 0.64466,
      oralWallR: 0.91397, wallMassScale: 1.29619, thermalLossScale: 0.69385, lipRadiation: 1.56982, tracheaRad: 0.1586,
      larynxOffset: -0.18664, epilarynx: 0.87612, rootOffset: -0.12221, tension: 0.68421, brightness: 0.43218,
      breathiness: 0.08092, oqDelta: -0.03341, zipperWedgeMs: 0.21899, returnFilletMs: 0.08457, skew2: 0.58753,
      sheenScale: 1.81545, tailCreak: 0.45808, mucosaR: 1.78196, mucosaHz: 554.48, pharynxAreaScale: 0.99353,
      oralAreaScale: 1.16048, lipAreaScale: 1.03093, dpCouple: 0.431, onsetCouple: 0.67164, f0PerCm: 0.36975,
      sphenoidScale: 1.62372, mucosalLag: 0.04061, oralAreaTaper: 0.11207, fossaScale: 0.8745, fossaAreaScale: 0.83208,
      glottalNoiseScale: 0.601, effortSharp: 0.32843, effortOq: -0.32318, sheenBandScale: 1.1079, f0TiltCouple: 0.51452,
      returnJitter: 0.04045, tractCos1: -0.14539, tractCos2: 0.09839, tractCos3: -0.17877, tractCos4: 0.10262,
      tractCos5: 0.20085, tractCos6: 0.18609, tractCos7: 0.20915, tractCos8: -0.20137, lipBaffle: 0.81552, thermalHz: 4190.7,
      openAspLow: 0.5723, vowelTbXx: 1.03543, vowelTbYy: 0.77105, vowelTbXy: 0.29764, vowelTbYx: -0.2075, vowelTbXShift: 0.29562,
      vowelTbYShift: 0.13185, vowelJawScale: 0.96457, vowelLipRound: 1.14855, rhoticCurl: 1.015, f0Decl: 0.10626,
      vowelDurScale: 0.88431, endBreath: 0.96146, f0Gain: 1.37132,
    },
  },
  {
    id: "fa",
    label: "FA \u00b7 Bright Female ~188 Hz",
    body: "female",
    f0Hz: 181.58,
    accent: 0.2485,
    profile: {
      base: "female", name: "FA_Bright Crisp Female (~188 Hz)", f0Hz: 181.58, accent: 0.2485, pharynxScale: 1.00486,
      oralScale: 1.0409, tracheaScale: 1.09441, nasalScale: 1.06892, valleculaScale: 1.48729, nasalCoupling: 0.81589,
      pharynxWallR: 0.76135, oralWallR: 0.75275, wallMassScale: 0.96402, thermalLossScale: 1.44973, lipRadiation: 1.16775,
      tracheaRad: 0.11743, larynxOffset: -0.26872, epilarynx: 0.62485, rootOffset: 0.18956, tension: 0.55616,
      brightness: 0.19696, breathiness: 0.07807, oqDelta: -0.03946, chinkScale: 0.19537, zipperWedgeMs: 0.30328,
      returnFilletMs: 0.15497, skew2: 0.62695, sheenScale: 1.32342, tailCreak: 0.36738, mucosaR: 1.21146, mucosaHz: 510.47,
      pharynxAreaScale: 0.98205, oralAreaScale: 1.16795, lipAreaScale: 1.01897, dpCouple: 0.522, onsetCouple: 0.47303,
      f0PerCm: 0.74869, sphenoidScale: 0.88671, mucosalLag: 0.01585, oralAreaTaper: 0.01295, fossaScale: 0.67799,
      fossaAreaScale: 1.62689, glottalNoiseScale: 1.04749, posteriorGap: 0.04355, sourceDrift: 0.00505, effortSharp: 0.36609,
      effortOq: -0.34775, openAspiration: 0.64507, sheenBandScale: 0.79026, f0TiltCouple: 0.10669, returnJitter: 0.01055,
      tractCos1: 0.13143, tractCos2: 0.12084, tractCos3: -0.21742, tractCos4: 0.04306, tractCos5: 0.03438, tractCos6: 0.09361,
      tractCos7: 0.18719, tractCos8: 0.1871, lipBaffle: 0.83685, thermalHz: 4365.46, openAspLow: 0.48286, vowelTbXx: 1.07409,
      vowelTbYy: 0.8537, vowelTbXy: 0.05238, vowelTbYx: -0.09145, vowelTbXShift: -0.154, vowelTbYShift: 0.00683,
      vowelJawScale: 0.8691, vowelLipRound: 0.8351, rhoticCurl: 1.27427, f0Decl: 0.30155, vowelDurScale: 0.97146,
      endBreath: 0.78406, f0Gain: 1.29351,
    },
  },
  {
    id: "fc",
    label: "FC \u00b7 Soft Soprano ~234 Hz",
    body: "female",
    f0Hz: 239.41,
    accent: 0.2446,
    profile: {
      base: "female", name: "FC_Soft High Soprano (~234 Hz)", f0Hz: 239.41, accent: 0.2446, pharynxScale: 1.14523,
      oralScale: 0.97927, tracheaScale: 0.93368, nasalScale: 0.9455, valleculaScale: 1.08293, nasalCoupling: 1.48178,
      pharynxWallR: 0.65474, oralWallR: 1.43546, wallMassScale: 1.35386, thermalLossScale: 0.873, lipRadiation: 1.55567,
      tracheaRad: 0.21763, larynxOffset: 0.06325, epilarynx: 0.9335, rootOffset: 0.17787, tension: 0.71524, brightness: 0.2496,
      breathiness: 0.06729, oqDelta: -0.01992, chinkScale: 0.01992, zipperWedgeMs: 0.2362, returnFilletMs: 0.12345,
      skew2: 0.62358, sheenScale: 0.32234, tailCreak: 0.34608, mucosaR: 1.48472, mucosaHz: 698.1, pharynxAreaScale: 0.89829,
      oralAreaScale: 1.16041, lipAreaScale: 1.027, dpCouple: 0.81167, onsetCouple: 0.80244, f0PerCm: 0.34633,
      sphenoidScale: 0.85553, mucosalLag: 0.00808, oralAreaTaper: 0.08435, fossaScale: 1.08588, fossaAreaScale: 0.70397,
      glottalNoiseScale: 0.55434, sourceDrift: 0.03849, effortSharp: 0.37516, effortOq: -0.35591, openAspiration: 0.05711,
      sheenBandScale: 0.80094, f0TiltCouple: 0.59268, returnJitter: 0.00747, tractCos1: 0.16673, tractCos2: 0.05759,
      tractCos3: -0.10484, tractCos4: -0.017, tractCos5: 0.00856, tractCos6: 0.1333, tractCos7: 0.14459, tractCos8: 0.11726,
      lipBaffle: 1.30211, thermalHz: 2044.53, openAspLow: 0.20863, vowelTbXx: 1.07218, vowelTbYy: 0.78631, vowelTbXy: 0.10539,
      vowelTbYx: -0.15659, vowelTbXShift: 0.15526, vowelTbYShift: -0.09628, vowelJawScale: 0.87239, vowelLipRound: 0.84712,
      rhoticCurl: 1.32836, f0Decl: 0.27084, vowelDurScale: 1.09843, endBreath: 0.76579, f0Gain: 0.78402,
    },
  },
];

export function voicePresetById(id: string): VoicePresetItem | undefined {
  return CLONED_VOICE_PRESETS.find((p) => p.id === id);
}
