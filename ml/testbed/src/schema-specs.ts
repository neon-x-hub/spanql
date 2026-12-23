import type { SchemaConfigMap } from '@spanql/ql-lib';

export type BackingStoreKind = 'pool_db' | 'cache' | 'http_api';

export interface EntitySpec {
  name: string;
  store: BackingStoreKind;
  rows: number;
  categories: readonly string[];
  categoryWeights: readonly number[];
  scoreRange: [number, number];
  /** Probability that a hot-key lookup hits cache (for 'cache' stores) */
  baseCacheHitProb?: number;
}

export interface RelationSpec {
  parent: string;
  child: string;
  field: string; // field on parent
  backField: string; // field on child
  isList: boolean; // true -> HAS_MANY, false -> HAS_ONE
  avgFanout: number; // used when isList=true
  canPrune: boolean;
  bidirectional: boolean;
  /** Correlation factor between parent.cat==categories[0] and child.cat==categories[0] */
  correlationBias?: number;
}

export interface MultiStoreSchemaSpec {
  id: string;
  label: string;
  entities: EntitySpec[];
  relations: RelationSpec[];
  poolCap?: number;
  poolBaseMs?: number;
  poolContentionMs?: number;
  httpBaseMs?: number;
  httpWorkers?: number;
}

export function toSchemaConfigMap(spec: MultiStoreSchemaSpec): SchemaConfigMap {
  const map: Record<string, Record<string, any>> = {};
  for (const ent of spec.entities) {
    map[ent.name] = {
      id: 'ID',
      label: 'string',
      cat: 'string',
      score: 'number',
      flag: 'boolean',
    };
  }
  for (const rel of spec.relations) {
    map[rel.parent][rel.field] = rel.isList ? [rel.child] : rel.child;
    map[rel.child][rel.backField] = rel.parent;
  }
  return map;
}

export function buildCalibrationSpecs(): MultiStoreSchemaSpec[] {
  return [
    {
      id: 'cal_university',
      label: 'University (Calibration 1)',
      poolCap: 3,
      poolBaseMs: 4,
      poolContentionMs: 3.2,
      httpBaseMs: 26,
      httpWorkers: 2,
      entities: [
        { name: 'department', store: 'pool_db', rows: 40, categories: ['cs', 'bio', 'math', 'art'], categoryWeights: [0.4, 0.3, 0.2, 0.1], scoreRange: [1, 100] },
        { name: 'professor', store: 'pool_db', rows: 240, categories: ['tenured', 'assoc', 'asst', 'visiting'], categoryWeights: [0.45, 0.3, 0.2, 0.05], scoreRange: [1, 50] },
        { name: 'course', store: 'cache', rows: 720, categories: ['core', 'elective', 'seminar', 'lab'], categoryWeights: [0.5, 0.25, 0.15, 0.1], scoreRange: [10, 500], baseCacheHitProb: 0.78 },
        { name: 'enrollment', store: 'http_api', rows: 2800, categories: ['active', 'completed', 'audit', 'dropped'], categoryWeights: [0.5, 0.35, 0.1, 0.05], scoreRange: [0, 100] },
      ],
      relations: [
        { parent: 'department', child: 'professor', field: 'professors', backField: 'department', isList: true, avgFanout: 6, canPrune: true, bidirectional: true, correlationBias: 0.35 },
        { parent: 'professor', child: 'course', field: 'lead_course', backField: 'professor', isList: false, avgFanout: 1, canPrune: true, bidirectional: true, correlationBias: 0.55 },
        { parent: 'course', child: 'enrollment', field: 'enrollments', backField: 'course', isList: true, avgFanout: 4, canPrune: false, bidirectional: true, correlationBias: 0.2 },
      ],
    },
    {
      id: 'cal_logistics',
      label: 'Logistics (Calibration 2)',
      poolCap: 3,
      poolBaseMs: 5,
      poolContentionMs: 3.5,
      httpBaseMs: 28,
      httpWorkers: 2,
      entities: [
        { name: 'warehouse', store: 'pool_db', rows: 50, categories: ['west', 'east', 'eu', 'apac'], categoryWeights: [0.4, 0.3, 0.2, 0.1], scoreRange: [10, 1000] },
        { name: 'shipment', store: 'pool_db', rows: 450, categories: ['standard', 'express', 'freight', 'priority'], categoryWeights: [0.55, 0.25, 0.15, 0.05], scoreRange: [1, 500] },
        { name: 'carrier', store: 'cache', rows: 120, categories: ['air', 'ground', 'sea', 'rail'], categoryWeights: [0.3, 0.45, 0.15, 0.1], scoreRange: [1, 100], baseCacheHitProb: 0.82 },
        { name: 'event', store: 'http_api', rows: 2200, categories: ['scan', 'transit', 'customs', 'delayed'], categoryWeights: [0.5, 0.3, 0.12, 0.08], scoreRange: [0, 1000] },
      ],
      relations: [
        { parent: 'warehouse', child: 'shipment', field: 'shipments', backField: 'warehouse', isList: true, avgFanout: 9, canPrune: true, bidirectional: true, correlationBias: 0.4 },
        { parent: 'shipment', child: 'carrier', field: 'carrier', backField: 'lead_shipment', isList: false, avgFanout: 1, canPrune: true, bidirectional: true, correlationBias: 0.3 },
        { parent: 'carrier', child: 'event', field: 'events', backField: 'carrier', isList: true, avgFanout: 5, canPrune: false, bidirectional: true, correlationBias: 0.45 },
      ],
    },
  ];
}

export function buildHeldOutZeroShotSpecs(): MultiStoreSchemaSpec[] {
  return [
    {
      id: 'book_author',
      label: 'Book-Author-Review',
      poolCap: 3,
      poolBaseMs: 4,
      poolContentionMs: 3.0,
      httpBaseMs: 25,
      httpWorkers: 2,
      entities: [
        { name: 'publisher', store: 'pool_db', rows: 60, categories: ['us', 'uk', 'fr', 'jp'], categoryWeights: [0.5, 0.25, 0.15, 0.1], scoreRange: [1, 100] },
        { name: 'author', store: 'pool_db', rows: 360, categories: ['us', 'uk', 'fr', 'jp'], categoryWeights: [0.45, 0.25, 0.2, 0.1], scoreRange: [1, 50] },
        { name: 'book', store: 'cache', rows: 900, categories: ['fiction', 'mystery', 'scifi', 'rare'], categoryWeights: [0.45, 0.25, 0.22, 0.08], scoreRange: [100, 100000], baseCacheHitProb: 0.80 },
        { name: 'review', store: 'http_api', rows: 3600, categories: ['five', 'four', 'three', 'flagged'], categoryWeights: [0.4, 0.35, 0.2, 0.05], scoreRange: [1, 5] },
        { name: 'reader', store: 'cache', rows: 600, categories: ['free', 'plus', 'pro', 'vip'], categoryWeights: [0.6, 0.2, 0.15, 0.05], scoreRange: [1, 1000], baseCacheHitProb: 0.85 },
      ],
      relations: [
        { parent: 'publisher', child: 'author', field: 'authors', backField: 'publisher', isList: true, avgFanout: 6, canPrune: true, bidirectional: true, correlationBias: 0.45 },
        { parent: 'author', child: 'book', field: 'best_selling', backField: 'author', isList: false, avgFanout: 1, canPrune: true, bidirectional: true, correlationBias: 0.6 },
        { parent: 'book', child: 'review', field: 'reviews', backField: 'book', isList: true, avgFanout: 4, canPrune: false, bidirectional: true, correlationBias: 0.3 },
        { parent: 'review', child: 'reader', field: 'reader', backField: 'top_review', isList: false, avgFanout: 1, canPrune: false, bidirectional: true, correlationBias: 0.5 },
      ],
    },
    {
      id: 'ecommerce',
      label: 'E-Commerce Orders',
      poolCap: 3,
      poolBaseMs: 5,
      poolContentionMs: 3.4,
      httpBaseMs: 30,
      httpWorkers: 2,
      entities: [
        { name: 'customer', store: 'cache', rows: 300, categories: ['guest', 'member', 'gold', 'vip'], categoryWeights: [0.5, 0.3, 0.15, 0.05], scoreRange: [1, 1000], baseCacheHitProb: 0.75 },
        { name: 'orders', store: 'pool_db', rows: 1200, categories: ['delivered', 'shipped', 'pending', 'disputed'], categoryWeights: [0.55, 0.25, 0.15, 0.05], scoreRange: [10, 5000] },
        { name: 'line_item', store: 'pool_db', rows: 4200, categories: ['regular', 'promo', 'bundle', 'clearance'], categoryWeights: [0.5, 0.25, 0.18, 0.07], scoreRange: [1, 100] },
        { name: 'product', store: 'cache', rows: 500, categories: ['electronics', 'home', 'books', 'luxury'], categoryWeights: [0.35, 0.35, 0.22, 0.08], scoreRange: [5, 2000], baseCacheHitProb: 0.85 },
        { name: 'supplier', store: 'http_api', rows: 80, categories: ['domestic', 'eu', 'asia', 'custom'], categoryWeights: [0.45, 0.25, 0.2, 0.1], scoreRange: [1, 100] },
      ],
      relations: [
        { parent: 'customer', child: 'orders', field: 'orders', backField: 'customer', isList: true, avgFanout: 4, canPrune: true, bidirectional: true, correlationBias: 0.5 },
        { parent: 'orders', child: 'line_item', field: 'items', backField: 'order_ref', isList: true, avgFanout: 3.5, canPrune: true, bidirectional: true, correlationBias: 0.35 },
        { parent: 'line_item', child: 'product', field: 'product', backField: 'featured_item', isList: false, avgFanout: 1, canPrune: true, bidirectional: true, correlationBias: 0.5 },
        { parent: 'product', child: 'supplier', field: 'supplier', backField: 'flagship', isList: false, avgFanout: 1, canPrune: false, bidirectional: true, correlationBias: 0.4 },
      ],
    },
    {
      id: 'clinical',
      label: 'Clinical Biomedical',
      poolCap: 3,
      poolBaseMs: 4.5,
      poolContentionMs: 3.2,
      httpBaseMs: 34,
      httpWorkers: 2,
      entities: [
        { name: 'hospital', store: 'pool_db', rows: 35, categories: ['metro', 'regional', 'rural', 'research'], categoryWeights: [0.45, 0.3, 0.15, 0.1], scoreRange: [50, 1000] },
        { name: 'patient', store: 'pool_db', rows: 420, categories: ['outpatient', 'inpatient', 'er', 'icu'], categoryWeights: [0.55, 0.25, 0.14, 0.06], scoreRange: [1, 100] },
        { name: 'encounter', store: 'pool_db', rows: 1680, categories: ['routine', 'followup', 'acute', 'critical'], categoryWeights: [0.5, 0.3, 0.14, 0.06], scoreRange: [1, 48] },
        { name: 'lab_order', store: 'http_api', rows: 3360, categories: ['cbc', 'metabolic', 'imaging', 'genomic'], categoryWeights: [0.45, 0.3, 0.18, 0.07], scoreRange: [1, 500] },
        { name: 'assay', store: 'cache', rows: 140, categories: ['standard', 'rapid', 'panel', 'rare'], categoryWeights: [0.5, 0.25, 0.18, 0.07], scoreRange: [1, 100], baseCacheHitProb: 0.88 },
      ],
      relations: [
        { parent: 'hospital', child: 'patient', field: 'patients', backField: 'hospital', isList: true, avgFanout: 12, canPrune: true, bidirectional: true, correlationBias: 0.4 },
        { parent: 'patient', child: 'encounter', field: 'encounters', backField: 'patient', isList: true, avgFanout: 4, canPrune: true, bidirectional: true, correlationBias: 0.5 },
        { parent: 'encounter', child: 'lab_order', field: 'labs', backField: 'encounter', isList: true, avgFanout: 2, canPrune: false, bidirectional: true, correlationBias: 0.45 },
        { parent: 'lab_order', child: 'assay', field: 'assay', backField: 'sample_order', isList: false, avgFanout: 1, canPrune: false, bidirectional: true, correlationBias: 0.55 },
      ],
    },
    {
      id: 'social_telemetry',
      label: 'Social & Telemetry',
      poolCap: 3,
      poolBaseMs: 3.5,
      poolContentionMs: 3.8,
      httpBaseMs: 22,
      httpWorkers: 2,
      entities: [
        { name: 'org', store: 'cache', rows: 50, categories: ['community', 'startup', 'growth', 'enterprise'], categoryWeights: [0.5, 0.25, 0.17, 0.08], scoreRange: [1, 1000], baseCacheHitProb: 0.82 },
        { name: 'member', store: 'pool_db', rows: 350, categories: ['viewer', 'editor', 'mod', 'admin'], categoryWeights: [0.55, 0.25, 0.13, 0.07], scoreRange: [1, 500] },
        { name: 'post', store: 'pool_db', rows: 1750, categories: ['text', 'link', 'media', 'pinned'], categoryWeights: [0.5, 0.25, 0.18, 0.07], scoreRange: [0, 10000] },
        { name: 'comment', store: 'http_api', rows: 5250, categories: ['normal', 'liked', 'edited', 'flagged'], categoryWeights: [0.6, 0.25, 0.1, 0.05], scoreRange: [0, 500] },
        { name: 'badge', store: 'http_api', rows: 90, categories: ['bronze', 'silver', 'gold', 'verified'], categoryWeights: [0.45, 0.3, 0.18, 0.07], scoreRange: [1, 100] },
      ],
      relations: [
        { parent: 'org', child: 'member', field: 'members', backField: 'org', isList: true, avgFanout: 7, canPrune: true, bidirectional: true, correlationBias: 0.4 },
        { parent: 'member', child: 'post', field: 'posts', backField: 'author', isList: true, avgFanout: 5, canPrune: true, bidirectional: true, correlationBias: 0.45 },
        { parent: 'post', child: 'comment', field: 'comments', backField: 'post', isList: true, avgFanout: 3, canPrune: false, bidirectional: true, correlationBias: 0.3 },
        { parent: 'comment', child: 'badge', field: 'badge', backField: 'top_comment', isList: false, avgFanout: 1, canPrune: false, bidirectional: true, correlationBias: 0.5 },
      ],
    },
  ];
}
