import { DatabaseSync } from 'node:sqlite';
import type { SelectivityMap } from '../../packages/core/dist/src/index.js';

export type DatasetSize = 'small' | 'medium' | 'large';

export interface DatasetScaleConfig {
  publishers: number;
  authors: number;
  books: number;
  reviews: number;
  readers: number;
}

export const DATASET_SCALES: Record<DatasetSize, DatasetScaleConfig> = {
  small: {
    publishers: 40,
    authors: 200,
    books: 800,
    reviews: 2400,
    readers: 400,
  },
  medium: {
    publishers: 150,
    authors: 1000,
    books: 5000,
    reviews: 20000,
    readers: 2500,
  },
  large: {
    publishers: 400,
    authors: 3000,
    books: 15000,
    reviews: 60000,
    readers: 7500,
  },
};

export interface DbIoMetrics {
  sqlQueries: number;
  sqlBytesSent: number;
  dbBytesRead: number;
  rowsReturned: number;
  joinQueries: number;
}

function createPrng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pickWeighted<T>(rng: () => number, items: readonly [T, number][]): T {
  const r = rng();
  let acc = 0;
  for (const [val, weight] of items) {
    acc += weight;
    if (r <= acc) return val;
  }
  return items[items.length - 1][0];
}

export class TrackedDatabase {
  public readonly raw: DatabaseSync;
  private simulatedRttMs: number;
  private metrics: DbIoMetrics = {
    sqlQueries: 0,
    sqlBytesSent: 0,
    dbBytesRead: 0,
    rowsReturned: 0,
    joinQueries: 0,
  };

  constructor(raw: DatabaseSync, simulatedRttMs = 0) {
    this.raw = raw;
    this.simulatedRttMs = simulatedRttMs;
  }

  setSimulatedRttMs(ms: number): void {
    this.simulatedRttMs = ms;
  }

  resetMetrics(): void {
    this.metrics = {
      sqlQueries: 0,
      sqlBytesSent: 0,
      dbBytesRead: 0,
      rowsReturned: 0,
      joinQueries: 0,
    };
  }

  getMetrics(): DbIoMetrics {
    return { ...this.metrics };
  }

  async all<T = Record<string, any>>(
    sql: string,
    params: (string | number | null)[] = [],
    options: { isJoin?: boolean } = {}
  ): Promise<T[]> {
    if (this.simulatedRttMs > 0) {
      await new Promise((resolve) => setTimeout(resolve, this.simulatedRttMs));
    }

    const stmt = this.raw.prepare(sql);
    const rows = stmt.all(...params) as T[];

    this.metrics.sqlQueries += 1;
    if (options.isJoin || /\bJOIN\b/i.test(sql)) {
      this.metrics.joinQueries += 1;
    }
    this.metrics.sqlBytesSent += Buffer.byteLength(sql, 'utf8') + Buffer.byteLength(JSON.stringify(params), 'utf8');
    this.metrics.rowsReturned += rows.length;
    this.metrics.dbBytesRead += Buffer.byteLength(JSON.stringify(rows), 'utf8');

    return rows;
  }

  close(): void {
    this.raw.close();
  }
}

export function createSeededDatabase(size: DatasetSize, seed = 20261216): DatabaseSync {
  const scale = DATASET_SCALES[size];
  const rng = createPrng(seed);
  const db = new DatabaseSync(':memory:');

  db.exec(`
    PRAGMA journal_mode = OFF;
    PRAGMA synchronous = OFF;
    PRAGMA temp_store = MEMORY;

    CREATE TABLE publishers (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      country TEXT NOT NULL,
      tier TEXT NOT NULL
    );

    CREATE TABLE authors (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      country TEXT NOT NULL,
      rating REAL NOT NULL,
      publisher_id TEXT NOT NULL,
      best_selling_id TEXT
    );

    CREATE TABLE books (
      id TEXT PRIMARY KEY,
      title TEXT NOT NULL,
      genre TEXT NOT NULL,
      sales INTEGER NOT NULL,
      price REAL NOT NULL,
      author_id TEXT NOT NULL
    );

    CREATE TABLE readers (
      id TEXT PRIMARY KEY,
      username TEXT NOT NULL,
      tier TEXT NOT NULL,
      country TEXT NOT NULL
    );

    CREATE TABLE reviews (
      id TEXT PRIMARY KEY,
      rating INTEGER NOT NULL,
      verified INTEGER NOT NULL,
      book_id TEXT NOT NULL,
      reader_id TEXT NOT NULL
    );

    CREATE INDEX idx_pub_country ON publishers(country);
    CREATE INDEX idx_pub_tier ON publishers(tier);
    CREATE INDEX idx_author_pub ON authors(publisher_id);
    CREATE INDEX idx_author_best ON authors(best_selling_id);
    CREATE INDEX idx_author_country ON authors(country);
    CREATE INDEX idx_author_rating ON authors(rating);
    CREATE INDEX idx_book_author ON books(author_id);
    CREATE INDEX idx_book_genre ON books(genre);
    CREATE INDEX idx_book_sales ON books(sales);
    CREATE INDEX idx_book_price ON books(price);
    CREATE INDEX idx_review_book ON reviews(book_id);
    CREATE INDEX idx_review_reader ON reviews(reader_id);
    CREATE INDEX idx_review_rating ON reviews(rating);
    CREATE INDEX idx_reader_tier ON readers(tier);
    CREATE INDEX idx_reader_country ON readers(country);
  `);

  db.exec('BEGIN TRANSACTION;');

  const insertPub = db.prepare('INSERT INTO publishers (id, name, country, tier) VALUES (?, ?, ?, ?)');
  for (let i = 1; i <= scale.publishers; i++) {
    const country = pickWeighted(rng, [
      ['US', 0.50],
      ['UK', 0.25],
      ['FR', 0.15],
      ['JP', 0.10],
    ]);
    const tier = pickWeighted(rng, [
      ['indie', 0.70],
      ['mid', 0.25],
      ['major', 0.05],
    ]);
    insertPub.run(`p${i}`, `Publisher_${i}`, country, tier);
  }

  const insertAuthor = db.prepare(
    'INSERT INTO authors (id, name, country, rating, publisher_id, best_selling_id) VALUES (?, ?, ?, ?, ?, ?)'
  );
  const authorPubIds: string[] = [];
  for (let i = 1; i <= scale.authors; i++) {
    const country = pickWeighted(rng, [
      ['US', 0.45],
      ['UK', 0.25],
      ['FR', 0.15],
      ['DE', 0.10],
      ['JP', 0.05],
    ]);
    const rating = Math.round((1.5 + 3.5 * Math.pow(rng(), 0.7)) * 100) / 100;
    const pubIdx = 1 + Math.floor(rng() * scale.publishers);
    const pubId = `p${pubIdx}`;
    authorPubIds.push(pubId);
    insertAuthor.run(`a${i}`, `Author_${i}`, country, rating, pubId, null);
  }

  const insertBook = db.prepare(
    'INSERT INTO books (id, title, genre, sales, price, author_id) VALUES (?, ?, ?, ?, ?, ?)'
  );
  const authorBestMap = new Map<string, { bookId: string; sales: number }>();

  for (let i = 1; i <= scale.books; i++) {
    const genre = pickWeighted(rng, [
      ['fiction', 0.40],
      ['mystery', 0.25],
      ['sci-fi', 0.20],
      ['history', 0.10],
      ['rare', 0.05],
    ]);
    // Skewed sales: mostly 1k..200k, rare blockbusters up to 50M
    const sales = Math.floor(1000 * Math.pow(50000, Math.pow(rng(), 2.6)));
    const price = Math.round((5 + rng() * 75) * 100) / 100;
    // Ensure every author gets at least 1 book first, then distribute randomly
    const authorNum = i <= scale.authors ? i : 1 + Math.floor(rng() * scale.authors);
    const authorId = `a${authorNum}`;
    const bookId = `b${i}`;

    insertBook.run(bookId, `Book_Title_${i}`, genre, sales, price, authorId);

    const prevBest = authorBestMap.get(authorId);
    if (!prevBest || sales > prevBest.sales) {
      authorBestMap.set(authorId, { bookId, sales });
    }
  }

  const updateBestSelling = db.prepare('UPDATE authors SET best_selling_id = ? WHERE id = ?');
  for (const [authorId, best] of authorBestMap.entries()) {
    updateBestSelling.run(best.bookId, authorId);
  }

  const insertReader = db.prepare('INSERT INTO readers (id, username, tier, country) VALUES (?, ?, ?, ?)');
  for (let i = 1; i <= scale.readers; i++) {
    const tier = pickWeighted(rng, [
      ['free', 0.75],
      ['pro', 0.20],
      ['vip', 0.05],
    ]);
    const country = pickWeighted(rng, [
      ['US', 0.50],
      ['UK', 0.20],
      ['CA', 0.15],
      ['DE', 0.10],
      ['JP', 0.05],
    ]);
    insertReader.run(`u${i}`, `Reader_${i}`, tier, country);
  }

  const insertReview = db.prepare(
    'INSERT INTO reviews (id, rating, verified, book_id, reader_id) VALUES (?, ?, ?, ?, ?)'
  );
  for (let i = 1; i <= scale.reviews; i++) {
    const rating = pickWeighted(rng, [
      [1, 0.05],
      [2, 0.10],
      [3, 0.20],
      [4, 0.35],
      [5, 0.30],
    ]);
    const verified = rng() < 0.65 ? 1 : 0;
    const bookNum = 1 + Math.floor(rng() * scale.books);
    const readerNum = 1 + Math.floor(rng() * scale.readers);
    insertReview.run(`r${i}`, rating, verified, `b${bookNum}`, `u${readerNum}`);
  }

  db.exec('COMMIT;');
  return db;
}

function buildDiscreteMap(db: DatabaseSync, table: string, col: string, total: number): Record<string, number> {
  const rows = db.prepare(`SELECT ${col} as val, COUNT(*) as cnt FROM ${table} GROUP BY ${col}`).all() as Array<{
    val: string | number;
    cnt: number;
  }>;
  const out: Record<string, number> = {};
  for (const row of rows) {
    const key = col === 'verified' ? String(Boolean(row.val)) : String(row.val);
    out[key] = Number((row.cnt / Math.max(1, total)).toFixed(6));
  }
  return out;
}

function buildEquiDepthBins(
  db: DatabaseSync,
  table: string,
  col: string,
  binCount = 10
): Array<{ min: number; max: number; count: number }> {
  const rows = db.prepare(`SELECT ${col} as val FROM ${table} ORDER BY ${col} ASC`).all() as Array<{ val: number }>;
  if (rows.length === 0) return [];
  const step = Math.max(1, Math.ceil(rows.length / binCount));
  const bins: Array<{ min: number; max: number; count: number }> = [];
  for (let i = 0; i < rows.length; i += step) {
    const slice = rows.slice(i, i + step);
    bins.push({
      min: slice[0].val,
      max: slice[slice.length - 1].val,
      count: slice.length,
    });
  }
  return bins;
}

export function buildSelectivityMap(db: DatabaseSync): SelectivityMap {
  const count = (table: string) =>
    (db.prepare(`SELECT COUNT(*) as c FROM ${table}`).get() as { c: number }).c;

  const pubTotal = count('publishers');
  const authTotal = count('authors');
  const bookTotal = count('books');
  const revTotal = count('reviews');
  const readerTotal = count('readers');

  const avgAuthorsPerPub = Math.max(0.01, authTotal / Math.max(1, pubTotal));
  const avgReviewsPerBook = Math.max(0.01, revTotal / Math.max(1, bookTotal));
  const avgReviewsPerReader = Math.max(0.01, revTotal / Math.max(1, readerTotal));

  return {
    publisher: {
      total_rows: pubTotal,
      attributes: {
        id: { type: 'uniform', params: { sf: 1 / Math.max(1, pubTotal) } },
        name: { type: 'uniform', params: { sf: 1 / Math.max(1, pubTotal) } },
        country: { type: 'discrete', params: buildDiscreteMap(db, 'publishers', 'country', pubTotal) },
        tier: { type: 'discrete', params: buildDiscreteMap(db, 'publishers', 'tier', pubTotal) },
        authors: { type: 'uniform-branching-factor', params: { avg_list_size: avgAuthorsPerPub } },
      },
    },
    author: {
      total_rows: authTotal,
      attributes: {
        id: { type: 'uniform', params: { sf: 1 / Math.max(1, authTotal) } },
        name: { type: 'uniform', params: { sf: 1 / Math.max(1, authTotal) } },
        country: { type: 'discrete', params: buildDiscreteMap(db, 'authors', 'country', authTotal) },
        rating: { type: 'equi-depth-histogram', params: { bins: buildEquiDepthBins(db, 'authors', 'rating') } },
        publisher: { type: 'uniform-branching-factor', params: { avg_list_size: 1.0 } },
        best_selling: { type: 'uniform-branching-factor', params: { avg_list_size: 1.0 } },
      },
    },
    book: {
      total_rows: bookTotal,
      attributes: {
        id: { type: 'uniform', params: { sf: 1 / Math.max(1, bookTotal) } },
        title: { type: 'uniform', params: { sf: 1 / Math.max(1, bookTotal) } },
        genre: { type: 'discrete', params: buildDiscreteMap(db, 'books', 'genre', bookTotal) },
        sales: { type: 'equi-depth-histogram', params: { bins: buildEquiDepthBins(db, 'books', 'sales') } },
        price: { type: 'equi-depth-histogram', params: { bins: buildEquiDepthBins(db, 'books', 'price') } },
        author: { type: 'uniform-branching-factor', params: { avg_list_size: 1.0 } },
        reviews: { type: 'uniform-branching-factor', params: { avg_list_size: avgReviewsPerBook } },
      },
    },
    review: {
      total_rows: revTotal,
      attributes: {
        id: { type: 'uniform', params: { sf: 1 / Math.max(1, revTotal) } },
        rating: { type: 'discrete', params: buildDiscreteMap(db, 'reviews', 'rating', revTotal) },
        verified: { type: 'discrete', params: buildDiscreteMap(db, 'reviews', 'verified', revTotal) },
        book: { type: 'uniform-branching-factor', params: { avg_list_size: 1.0 } },
        reader: { type: 'uniform-branching-factor', params: { avg_list_size: 1.0 } },
      },
    },
    reader: {
      total_rows: readerTotal,
      attributes: {
        id: { type: 'uniform', params: { sf: 1 / Math.max(1, readerTotal) } },
        username: { type: 'uniform', params: { sf: 1 / Math.max(1, readerTotal) } },
        tier: { type: 'discrete', params: buildDiscreteMap(db, 'readers', 'tier', readerTotal) },
        country: { type: 'discrete', params: buildDiscreteMap(db, 'readers', 'country', readerTotal) },
        reviews: { type: 'uniform-branching-factor', params: { avg_list_size: avgReviewsPerReader } },
      },
    },
  };
}
