/**
 * Optional pure-physical cloned speaker presets (Chassis v7: 85-slot VoiceProfile +
 * 16-mode epilarynx-unlocked cosine tract + asymmetric double piriform fossa + subglottal trachea area +
 * LF openSkew + voicePoleHz + phraseRough + articZeta/articSpeed/overlap/velumCoart + sibilantBandScale +
 * full 2x2 vowel-space affine + analytical per-vowel/sonorant phoneShift, initialized by 3-Member
 * DifferentiableForwardSurrogate v7 + PhysicalVoiceEncoder v7 and refined on 48 kHz TSP studio voices:
 * 36 unseen sentences: ECAPA2 0.3177 / 6-Spk ID 94.4% (34/36!), WavLM-SV 0.8015 / ID 86.1% (31/36),
 * Female ECAPA2 0.3490 / SV 0.8137, UTMOS 3.584, Whisper WER 9.43%) while keeping default bit-identical.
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
  phoneShift?: Record<string, Record<string, number>>;
  f0Decl?: number;
  vowelDurScale?: number;
  endBreath?: number;
  f0Gain?: number;
  articSpeed?: number;
  overlap?: number;
  velumCoart?: number;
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
  if (p.phoneShift && Object.keys(p.phoneShift).length > 0) out.phoneShift = p.phoneShift;
  const f0Decl = finite(p.f0Decl, 0.04, 0.36);
  const vowelDurScale = finite(p.vowelDurScale, 0.75, 1.35);
  const endBreath = finite(p.endBreath, 0.62, 1.05);
  const f0Gain = finite(p.f0Gain, 0.6, 1.75);
  const articSpeed = finite(p.articSpeed, 0.72, 1.42);
  const overlap = finite(p.overlap, 0.75, 1.3);
  const velumCoart = finite(p.velumCoart, 0.0, 2.2);
  if (f0Decl !== undefined) out.f0Decl = f0Decl;
  if (vowelDurScale !== undefined) out.vowelDurScale = vowelDurScale;
  if (endBreath !== undefined) out.endBreath = endBreath;
  if (f0Gain !== undefined) out.f0Gain = f0Gain;
  if (articSpeed !== undefined) out.articSpeed = articSpeed;
  if (overlap !== undefined) out.overlap = overlap;
  if (velumCoart !== undefined) out.velumCoart = velumCoart;
  return out;
}

export const CLONED_VOICE_PRESETS: readonly VoicePresetItem[] = [
  {
    id: "ml",
    label: "ML · Deep Baritone ~83 Hz",
    body: "male",
    f0Hz: 88.44,
    accent: 0.2054,
    profile: {
      base: "male", name: "ML_Deep Baritone (~83 Hz)", f0Hz: 88.44, accent: 0.2054, pharynxScale: 1.0707,
      oralScale: 1.10662, tracheaScale: 0.98412, nasalScale: 1.18887, valleculaScale: 1.45899, nasalCoupling: 1.02127,
      pharynxWallR: 0.56981, oralWallR: 0.66981, wallMassScale: 1.19127, thermalLossScale: 1.12155, lipRadiation: 1.8635,
      tracheaRad: 0.25191, larynxOffset: 0.04946, epilarynx: 0.85245, rootOffset: -0.06968, tension: 0.71168,
      brightness: 0.52102, breathiness: 0.07609, oqDelta: -0.02142, chinkScale: 0.66927, zipperWedgeMs: 0.12115,
      returnFilletMs: 0.06896, skew2: 0.73304, sheenScale: 1.082, tailCreak: 0.48703, mucosaR: 1.23352,
      mucosaHz: 607.51885, pharynxAreaScale: 1.01358, oralAreaScale: 0.91667, lipAreaScale: 1.06563, dpCouple: 0.78136,
      onsetCouple: 0.44355, f0PerCm: 0.37699, sphenoidScale: 1.06857, mucosalLag: 0.02348, oralAreaTaper: 0.13589,
      fossaScale: 0.93951, fossaAreaScale: 1.85731, jitterFloor: 0.00429, shimmerFloor: 0.00544,
      glottalNoiseScale: 0.73229, posteriorGap: 0.06274, sourceDrift: 0.10316, effortSharp: 0.74578, effortOq: -0.27828,
      openAspiration: 2.57072, sheenBandScale: 1.25105, f0TiltCouple: 0.60877, returnJitter: 0.07951, tractCos1: -0.04517,
      tractCos2: 0.17075, tractCos3: -0.02032, tractCos4: -0.09975, tractCos5: -0.17049, tractCos6: 0.21693,
      tractCos7: 0.08602, tractCos8: -0.19778, lipBaffle: 1.04648, thermalHz: 3974.48298, vowelTbXx: 0.97408,
      vowelTbYy: 0.81871, vowelTbXy: -0.09343, vowelTbYx: 0.11409, vowelTbXShift: -0.08708, vowelTbYShift: -0.13324,
      vowelJawScale: 0.93585, vowelLipRound: 0.96658, rhoticCurl: 1.11562, f0Decl: 0.14143, vowelDurScale: 0.99452,
      endBreath: 0.75491, f0Gain: 1.46904, tractCos9: 0.05279, tractCos10: -0.06989, tractCos11: 0.06697,
      tractCos12: -0.01854, tractCos13: -0.00078, tractCos14: -0.09167, tractCos15: -0.05034, tractCos16: -0.19012,
      oralMucosa: 0.07548, teethNoiseScale: 0.85042, constrictionNoiseScale: 0.66934, fossaAsym: 1.18569,
      tracheaAreaScale: 0.68024, openSkew: 1.3425, voicePoleHz: 41.80666, phraseRough: 0.08659, articZeta: 1.47015,
      sibilantBandScale: 0.8232, articSpeed: 1.03699, overlap: 1.03688, velumCoart: 1.18583,
    },
  },
  {
    id: "mf",
    label: "MF · Warm Male ~114 Hz",
    body: "male",
    f0Hz: 116.96,
    accent: 0.2922,
    profile: {
      base: "male", name: "MF_Warm Dark Male (~114 Hz)", f0Hz: 116.96, accent: 0.2922, pharynxScale: 0.97805,
      oralScale: 0.99272, tracheaScale: 1.03635, nasalScale: 0.96348, valleculaScale: 0.33573, nasalCoupling: 1.39528,
      pharynxWallR: 0.67519, oralWallR: 0.66465, wallMassScale: 1.11097, thermalLossScale: 1.58631, lipRadiation: 1.15603,
      tracheaRad: 0.32349, larynxOffset: -0.36718, epilarynx: 0.9443, rootOffset: -0.04624, tension: 0.72742,
      brightness: 0.30563, breathiness: 0.07458, oqDelta: -0.04255, chinkScale: 0.00452, zipperWedgeMs: 0.20968,
      returnFilletMs: 0.07355, skew2: 0.74258, sheenScale: 1.64303, tailCreak: 0.44706, mucosaR: 1.07274,
      mucosaHz: 527.40843, pharynxAreaScale: 1.00901, oralAreaScale: 1.06206, lipAreaScale: 0.98539, dpCouple: 0.76335,
      onsetCouple: 0.73079, f0PerCm: 0.41176, sphenoidScale: 0.2563, mucosalLag: 0.00352, oralAreaTaper: -0.04245,
      fossaScale: 1.22647, fossaAreaScale: 1.38239, jitterFloor: 0.00254, shimmerFloor: 0.02711,
      glottalNoiseScale: 1.51624, posteriorGap: 0.0281, sourceDrift: 0.09172, effortSharp: 0.60935, effortOq: -0.39979,
      openAspiration: 0.20141, sheenBandScale: 0.71888, f0TiltCouple: -0.12877, tractCos1: 0.14489, tractCos2: 0.15211,
      tractCos3: -0.06037, tractCos4: 0.13648, tractCos5: -0.05974, tractCos6: 0.19627, tractCos7: -0.0499,
      tractCos8: -0.2182, lipBaffle: 0.61941, thermalHz: 3561.82146, openAspLow: 0.05426, vowelTbXx: 1.09632,
      vowelTbYy: 0.82931, vowelTbXy: -0.16899, vowelTbYx: 0.04195, vowelTbXShift: -0.13979, vowelTbYShift: -0.13371,
      vowelJawScale: 1.16058, vowelLipRound: 0.91785, rhoticCurl: 1.12336, f0Decl: 0.13285, vowelDurScale: 1.12385,
      endBreath: 0.93657, f0Gain: 1.11632, tractCos9: 0.07875, tractCos10: 0.12983, tractCos11: -0.00125,
      tractCos12: -0.13983, tractCos13: -0.13674, tractCos14: 0.08552, tractCos15: -0.0232, tractCos16: -0.05645,
      oralMucosa: 0.04404, teethNoiseScale: 0.5021, constrictionNoiseScale: 0.6715, fossaAsym: 0.96111,
      tracheaAreaScale: 0.69477, openSkew: 0.65496, voicePoleHz: 44.47857, phraseRough: 0.195, articZeta: 1.47571,
      sibilantBandScale: 0.899, articSpeed: 0.85642, overlap: 0.91747, velumCoart: 1.08662,
    },
  },
  {
    id: "mh",
    label: "MH · Bright Tenor ~137 Hz",
    body: "male",
    f0Hz: 132.7,
    accent: 0.1328,
    profile: {
      base: "male", name: "MH_Bright Tenor (~137 Hz)", f0Hz: 132.7, accent: 0.1328, pharynxScale: 0.96867,
      oralScale: 1.0319, tracheaScale: 1.19491, nasalScale: 1.01401, valleculaScale: 0.9223, nasalCoupling: 0.82003,
      pharynxWallR: 0.56129, oralWallR: 0.68061, wallMassScale: 1.08397, thermalLossScale: 0.94938, lipRadiation: 1.52884,
      tracheaRad: 0.22032, larynxOffset: -0.25056, epilarynx: 0.78894, rootOffset: -0.12501, tension: 0.62297,
      brightness: 0.27797, breathiness: 0.05665, oqDelta: -0.02101, zipperWedgeMs: 0.24192, returnFilletMs: 0.08124,
      skew2: 0.69224, sheenScale: 1.44832, tailCreak: 0.38301, mucosaR: 1.18858, mucosaHz: 628.4904,
      pharynxAreaScale: 0.80877, oralAreaScale: 1.0867, lipAreaScale: 0.94163, dpCouple: 0.64596, onsetCouple: 0.81787,
      f0PerCm: 0.38774, sphenoidScale: 1.37783, mucosalLag: 0.00678, oralAreaTaper: -0.08856, fossaScale: 0.7137,
      fossaAreaScale: 1.47634, shimmerFloor: 0.02496, glottalNoiseScale: 1.5131, posteriorGap: 0.02052,
      sourceDrift: 0.06401, effortSharp: 0.70731, effortOq: -0.21438, openAspiration: 0.0642, sheenBandScale: 0.78889,
      f0TiltCouple: -0.06831, returnJitter: 0.00075, tractCos1: -0.07129, tractCos2: -0.09174, tractCos3: -0.09098,
      tractCos4: 0.04813, tractCos5: -0.21164, tractCos6: -0.03027, tractCos7: 0.15939, tractCos8: -0.01339,
      lipBaffle: 0.62196, thermalHz: 4625.88272, openAspLow: 1.26039, vowelTbXx: 1.219, vowelTbYy: 1.0524,
      vowelTbXy: -0.02891, vowelTbYx: -0.01038, vowelTbXShift: 0.03275, vowelTbYShift: -0.10438, vowelJawScale: 1.05669,
      vowelLipRound: 1.17787, rhoticCurl: 1.07683, f0Decl: 0.15575, vowelDurScale: 1.04821, endBreath: 0.77102,
      f0Gain: 0.78321, tractCos9: 0.15324, tractCos10: 0.10964, tractCos11: 0.16159, tractCos12: 0.06994,
      tractCos13: 0.12059, tractCos14: 0.09738, tractCos15: -0.04581, tractCos16: 0.08153, teethNoiseScale: 1.26431,
      constrictionNoiseScale: 1.30991, fossaAsym: 1.14894, tracheaAreaScale: 1.12333, openSkew: 1.23158,
      voicePoleHz: 54.11625, phraseRough: 0.27981, articZeta: 1.3539, sibilantBandScale: 0.84786, articSpeed: 1.04433,
      overlap: 1.00965, velumCoart: 1.33343,
    },
  },
  {
    id: "fi",
    label: "FI · Low Alto ~160 Hz",
    body: "female",
    f0Hz: 174.66,
    accent: 0.3549,
    profile: {
      base: "female", name: "FI_Low Alto (~160 Hz)", f0Hz: 174.66, accent: 0.3549, pharynxScale: 1.05072,
      oralScale: 1.02161, tracheaScale: 1.01476, nasalScale: 0.94659, valleculaScale: 1.45508, nasalCoupling: 1.46118,
      pharynxWallR: 1.01567, oralWallR: 0.67317, wallMassScale: 1.29752, thermalLossScale: 1.31581, lipRadiation: 1.08614,
      tracheaRad: 0.33491, larynxOffset: -0.17251, epilarynx: 0.71155, rootOffset: -0.18339, tension: 0.64762,
      brightness: 0.35396, breathiness: 0.08647, oqDelta: 0.00054, chinkScale: 0.18559, zipperWedgeMs: 0.13685,
      returnFilletMs: 0.07546, skew2: 0.7776, sheenScale: 0.93155, tailCreak: 0.49035, mucosaR: 1.23809,
      mucosaHz: 592.17683, pharynxAreaScale: 0.87765, oralAreaScale: 0.99826, lipAreaScale: 1.16137, dpCouple: 0.59166,
      onsetCouple: 0.23495, f0PerCm: 0.64704, sphenoidScale: 1.65262, mucosalLag: 0.00421, oralAreaTaper: -0.03604,
      fossaScale: 0.97725, fossaAreaScale: 0.63716, jitterFloor: 0.00571, shimmerFloor: 0.00677,
      glottalNoiseScale: 0.73787, sourceDrift: 0.0462, effortSharp: 0.75877, effortOq: -0.25135, openAspiration: 0.48708,
      sheenBandScale: 0.84621, f0TiltCouple: 0.67498, returnJitter: 0.04707, tractCos1: 0.11186, tractCos2: 0.21039,
      tractCos3: -0.2218, tractCos4: 0.17014, tractCos5: 0.00312, tractCos6: 0.20546, tractCos7: 0.09629,
      tractCos8: -0.19644, lipBaffle: 0.85052, thermalHz: 3473.16734, vowelTbXx: 1.15101, vowelTbYy: 0.91817,
      vowelTbXy: 0.1233, vowelTbYx: 0.13431, vowelTbXShift: -0.01784, vowelTbYShift: -0.15941, vowelJawScale: 1.0068,
      vowelLipRound: 0.9356, rhoticCurl: 1.21391, f0Decl: 0.25417, vowelDurScale: 1.04262, endBreath: 1.00757,
      f0Gain: 1.56961, tractCos9: -0.02497, tractCos10: -0.14044, tractCos11: 0.08268, tractCos12: -0.00524,
      tractCos13: -0.10174, tractCos14: -0.00887, tractCos15: -0.01418, tractCos16: -0.05995, oralMucosa: 0.15336,
      teethNoiseScale: 0.49335, constrictionNoiseScale: 1.32142, fossaAsym: 1.04177, tracheaAreaScale: 0.66662,
      openSkew: 1.33152, voicePoleHz: 32.8675, phraseRough: 0.32556, articZeta: 1.31331, sibilantBandScale: 0.83043,
      articSpeed: 0.92498, overlap: 1.0573, velumCoart: 1.49566,
    },
  },
  {
    id: "fa",
    label: "FA · Bright Female ~188 Hz",
    body: "female",
    f0Hz: 175.7,
    accent: 0.3121,
    profile: {
      base: "female", name: "FA_Bright Crisp Female (~188 Hz)", f0Hz: 175.7, accent: 0.3121, pharynxScale: 0.99844,
      oralScale: 0.92615, tracheaScale: 1.04059, nasalScale: 1.08042, valleculaScale: 1.03174, nasalCoupling: 1.26855,
      pharynxWallR: 0.62478, oralWallR: 1.32578, wallMassScale: 1.38767, thermalLossScale: 1.50284, lipRadiation: 0.9137,
      tracheaRad: 0.15499, larynxOffset: -0.1716, epilarynx: 0.89635, rootOffset: -0.03804, tension: 0.68018,
      brightness: 0.36213, breathiness: 0.08972, oqDelta: -0.04326, chinkScale: 0.84653, zipperWedgeMs: 0.12891,
      returnFilletMs: 0.15692, skew2: 0.64501, sheenScale: 0.59274, tailCreak: 0.20653, mucosaR: 0.62655,
      mucosaHz: 559.34071, pharynxAreaScale: 0.84516, oralAreaScale: 1.0021, lipAreaScale: 1.01499, dpCouple: 0.68429,
      onsetCouple: 0.27401, f0PerCm: 0.16585, sphenoidScale: 0.73907, mucosalLag: -0.03286, oralAreaTaper: -0.14052,
      fossaScale: 0.86409, fossaAreaScale: 1.64747, jitterFloor: 0.00013, glottalNoiseScale: 1.09351,
      posteriorGap: 0.01195, sourceDrift: 0.02182, effortSharp: 0.36368, effortOq: -0.42933, openAspiration: 0.23853,
      sheenBandScale: 0.5652, f0TiltCouple: 0.58631, returnJitter: 0.02331, tractCos1: 0.20147, tractCos2: 0.20958,
      tractCos3: -0.1921, tractCos4: -0.06089, tractCos5: -0.08091, tractCos6: 0.04632, tractCos7: 0.1568,
      tractCos8: -0.17558, lipBaffle: 0.70352, thermalHz: 3154.22978, vowelTbXx: 1.165, vowelTbYy: 0.90484,
      vowelTbXy: 0.16006, vowelTbYx: -0.18983, vowelTbXShift: -0.19173, vowelTbYShift: 0.07738, vowelJawScale: 1.16624,
      vowelLipRound: 1.1559, rhoticCurl: 0.68909, f0Decl: 0.28294, vowelDurScale: 1.13327, endBreath: 1.02796,
      f0Gain: 1.32703, tractCos9: 0.01027, tractCos10: -0.15413, tractCos11: 0.20471, tractCos12: -0.22123,
      tractCos13: 0.08217, tractCos14: -0.01685, tractCos15: -0.07275, tractCos16: -0.1692, oralMucosa: 0.24802,
      teethNoiseScale: 0.68562, constrictionNoiseScale: 1.76271, fossaAsym: 0.82077, tracheaAreaScale: 0.67159,
      openSkew: 1.0783, voicePoleHz: 71.02064, phraseRough: 0.31225, articZeta: 0.99553, sibilantBandScale: 1.12121,
      articSpeed: 0.90127, overlap: 0.97809, velumCoart: 1.1409,
    },
  },
  {
    id: "fc",
    label: "FC · Soft Soprano ~234 Hz",
    body: "female",
    f0Hz: 240.12,
    accent: 0.2261,
    profile: {
      base: "female", name: "FC_Soft High Soprano (~234 Hz)", f0Hz: 240.12, accent: 0.2261, pharynxScale: 1.07485,
      oralScale: 1.06509, tracheaScale: 1.22789, nasalScale: 0.95954, valleculaScale: 1.08657, nasalCoupling: 1.16522,
      pharynxWallR: 0.56327, oralWallR: 0.74541, wallMassScale: 1.41278, thermalLossScale: 0.56802, lipRadiation: 1.46252,
      tracheaRad: 0.08662, larynxOffset: 0.04145, epilarynx: 0.85436, rootOffset: 0.14154, tension: 0.71511,
      brightness: 0.33227, breathiness: 0.09279, oqDelta: -0.01602, chinkScale: 0.28542, zipperWedgeMs: 0.32359,
      returnFilletMs: 0.10785, skew2: 0.8287, sheenScale: 0.62276, tailCreak: 0.35873, mucosaR: 1.24478,
      mucosaHz: 864.23794, pharynxAreaScale: 1.02848, oralAreaScale: 1.09982, lipAreaScale: 1.1161, dpCouple: 0.89456,
      onsetCouple: 0.72096, f0PerCm: 0.50796, sphenoidScale: 0.61081, mucosalLag: 0.01775, oralAreaTaper: 0.09645,
      fossaScale: 1.19431, fossaAreaScale: 0.67577, jitterFloor: 9e-05, shimmerFloor: 0.00973, glottalNoiseScale: 0.51898,
      posteriorGap: 0.03446, sourceDrift: 0.02224, effortSharp: 0.80551, effortOq: -0.28447, openAspiration: 0.3764,
      sheenBandScale: 1.09558, f0TiltCouple: 0.71674, returnJitter: 0.03961, tractCos1: -0.15452, tractCos2: -0.16175,
      tractCos3: -0.22587, tractCos4: -0.15985, tractCos5: -0.10954, tractCos6: 0.20919, tractCos7: 0.1224,
      tractCos8: 0.02513, lipBaffle: 0.86766, thermalHz: 1400.73389, openAspLow: 0.08826, vowelTbXx: 1.04264,
      vowelTbYy: 0.82786, vowelTbXy: -0.00099, vowelTbYx: -0.15839, vowelTbXShift: -0.09634, vowelTbYShift: -0.02216,
      vowelJawScale: 0.94135, vowelLipRound: 0.89167, rhoticCurl: 1.07439, f0Decl: 0.25335, vowelDurScale: 1.12856,
      endBreath: 0.8749, f0Gain: 1.21328, tractCos9: 0.10222, tractCos10: -0.18957, tractCos11: 0.18512,
      tractCos12: -0.14047, tractCos13: 0.06922, tractCos14: 0.07992, tractCos15: 0.08448, tractCos16: 0.13148,
      oralMucosa: 0.05041, teethNoiseScale: 0.50803, constrictionNoiseScale: 0.81405, fossaAsym: 1.05401,
      tracheaAreaScale: 1.0177, openSkew: 1.04389, voicePoleHz: 58.19718, phraseRough: 0.31412, articZeta: 1.1912,
      sibilantBandScale: 0.83662, articSpeed: 1.01409, overlap: 1.0006, velumCoart: 1.06931,
      phoneShift: { "a": { jaw: -0.0341, larynx: 0.1795, lipAp: 0.05, lipProt: -0.025, root: -0.0554, tbX: 0.0899, tbY: -0.1648 }, "e": { jaw: -0.0537, larynx: 0.152, lipAp: 0.0625, lipProt: -0.025, root: 0.0192, tbX: 0.0838, tbY: 0.0126 }, "i": { larynx: 0.0091, lipAp: 0.0079, lipProt: -0.0077, root: -0.0073, tbX: -0.0647, tbY: 0.1527 }, "l": { jaw: 0.0057, larynx: -0.0936, lipProt: 0.0175, root: 0.0247, tbX: -0.2218, tbY: -0.0564 }, "o": { jaw: -0.0194, larynx: 0.0278, lipAp: -0.0602, lipWidth: -0.0294, tbX: 0.1689, tbY: -0.2067 }, "u\u031f": { jaw: -0.0529, larynx: 0.0585, lipAp: -0.0234, lipProt: -0.0079, lipWidth: 0.0077, root: 0.0708, tbX: 0.1529 }, "w": { larynx: 0.0387, root: 0.0316, tbX: -0.0069, tbY: 0.0541 }, "\u00e6": { jaw: -0.0282, larynx: 0.0447, lipAp: 0.0269, lipProt: -0.0233, root: -0.0185, tbX: -0.31, tbY: -0.0654 }, "\u0250": { jaw: 0.0043, larynx: 0.1167, lipAp: -0.0307, root: 0.1206, tbX: 0.1701, tbY: 0.3584 }, "\u0251\u0318": { jaw: 0.0248, larynx: -0.0046, lipAp: -0.016, lipProt: 0.0367, root: -0.0155, tbY: -0.0609 }, "\u0254": { jaw: 0.01, lipAp: -0.1731, lipProt: 0.0208, lipWidth: -0.0734, root: 0.0222, tbY: -0.0312 }, "\u0259": { larynx: 0.1202, lipAp: -0.1085, lipProt: -0.0094, lipWidth: -0.0042, root: 0.0483, tbX: 0.2208, tbY: 0.027 }, "\u025b": { jaw: -0.0255, larynx: 0.0667, lipAp: 0.0565, lipProt: -0.025, root: -0.0433, tbX: 0.1155, tbY: -0.0391 }, "\u025d": { jaw: -0.01, larynx: -0.0986, lipAp: 0.0061, lipWidth: 0.004, root: -0.1477, tbX: -0.0761, tbY: 0.0311, ttCurl: 0.0126, ttX: -0.0625, ttY: 0.1183 }, "\u026a": { jaw: 0.019, larynx: -0.0466, lipAp: -0.0297, lipProt: 0.0316, root: 0.0209, tbX: 0.0872, tbY: 0.042 }, "\u026b": { larynx: 0.0098, root: -0.0189, tbX: -0.1859, tbY: -0.0181 }, "\u0279": { jaw: 0.0736, larynx: -0.082, lipProt: 0.1007, root: -0.155, tbX: -0.1988, tbY: 0.0473 }, "\u028a": { jaw: 0.0041, larynx: 0.0173, lipAp: -0.0073, lipWidth: -0.0057, root: 0.0057, tbX: -0.0175, tbY: -0.0067 }, "\u028c": { jaw: -0.0124, larynx: 0.0665, lipAp: -0.0393, lipProt: -0.0073, lipWidth: -0.0073, root: 0.0459, tbX: 0.0898, tbY: -0.0571 } },
    },
  },
];

export function voicePresetById(id: string): VoicePresetItem | undefined {
  return CLONED_VOICE_PRESETS.find((p) => p.id === id);
}
