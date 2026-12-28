/**
 * Local browser persistence (IndexedDB + in-memory cache) for cloned animal packs
 * (`CreatureClonePack`: individual body profile + editable CallKey timeline, zero raw audio).
 */

import type { CallKey, CreatureBodyProfile } from "../wasm/types.ts";
import type { CloneSpeciesId } from "./creatureCloneDsp.ts";

export interface CreatureCloneCall {
  id: string;
  name: string;
  pitchRef: number;
  duration: number;
  keys: CallKey[];
  /** Compact 96-bin visual silhouette for the timeline curve editor (no audio stored). */
  wavePeaks?: number[];
}

export interface CreatureClonePack {
  id: string;
  name: string;
  speciesId: CloneSpeciesId;
  createdAt: number;
  body: CreatureBodyProfile;
  call: CreatureCloneCall;
}

const DB_NAME = "chimera_creature_clone_v1";
const STORE_NAME = "packs";
const DB_VERSION = 1;

const memCache = new Map<string, CreatureClonePack>();
let dbPromise: Promise<IDBDatabase | null> | null = null;
let loadedAll = false;

function openDb(): Promise<IDBDatabase | null> {
  if (dbPromise) return dbPromise;
  if (typeof indexedDB === "undefined") {
    dbPromise = Promise.resolve(null);
    return dbPromise;
  }
  dbPromise = new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

function clonePackObj(p: CreatureClonePack): CreatureClonePack {
  return {
    id: p.id,
    name: p.name,
    speciesId: p.speciesId,
    createdAt: p.createdAt,
    body: {
      tractScale: p.body.tractScale,
      pitchScale: p.body.pitchScale,
      brightnessDb: p.body.brightnessDb,
      roughnessBias: p.body.roughnessBias,
      eqGainsDb: [...p.body.eqGainsDb] as [number, number, number, number, number, number],
    },
    call: {
      id: p.call.id,
      name: p.call.name,
      pitchRef: p.call.pitchRef,
      duration: p.call.duration,
      keys: p.call.keys.map((k) => ({ t: k.t, v: { ...k.v }, ...(k.curve ? { curve: k.curve } : {}) })),
      ...(p.call.wavePeaks ? { wavePeaks: p.call.wavePeaks.slice() } : {}),
    },
  };
}

export async function listCreatureClones(): Promise<CreatureClonePack[]> {
  if (!loadedAll) {
    const db = await openDb();
    if (db) {
      const rows = await new Promise<CreatureClonePack[]>((resolve) => {
        try {
          const tx = db.transaction(STORE_NAME, "readonly");
          const req = tx.objectStore(STORE_NAME).getAll();
          req.onsuccess = () => resolve((req.result as CreatureClonePack[]) ?? []);
          req.onerror = () => resolve([]);
        } catch {
          resolve([]);
        }
      });
      for (const r of rows) {
        if (r && r.id && r.speciesId && r.body && r.call) {
          memCache.set(r.id, clonePackObj(r));
        }
      }
    }
    loadedAll = true;
  }
  return Array.from(memCache.values()).sort((a, b) => b.createdAt - a.createdAt);
}

export async function saveCreatureClone(pack: CreatureClonePack): Promise<void> {
  const copy = clonePackObj(pack);
  memCache.set(copy.id, copy);
  const db = await openDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(copy);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function deleteCreatureClone(id: string): Promise<void> {
  memCache.delete(id);
  const db = await openDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}
