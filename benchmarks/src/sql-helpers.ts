import type { ASTValue } from '@spanql/ql-lib';
import type { TrackedDatabase } from './db.js';

export type EntityName = 'publisher' | 'author' | 'book' | 'review' | 'reader';

export interface TableMeta {
  table: string;
  alias: string;
  columns: readonly string[];
  booleanCols?: readonly string[];
}

export const ENTITY_TABLES: Record<EntityName, TableMeta> = {
  publisher: {
    table: 'publishers',
    alias: 'p',
    columns: ['id', 'name', 'country', 'tier'],
  },
  author: {
    table: 'authors',
    alias: 'a',
    columns: ['id', 'name', 'country', 'rating', 'publisher_id', 'best_selling_id'],
  },
  book: {
    table: 'books',
    alias: 'b',
    columns: ['id', 'title', 'genre', 'sales', 'price', 'author_id'],
  },
  review: {
    table: 'reviews',
    alias: 'r',
    columns: ['id', 'rating', 'verified', 'book_id', 'reader_id'],
    booleanCols: ['verified'],
  },
  reader: {
    table: 'readers',
    alias: 'u',
    columns: ['id', 'username', 'tier', 'country'],
  },
};

const IN_CHUNK_SIZE = 500;

export function chunkArray<T>(items: readonly T[], size = IN_CHUNK_SIZE): T[][] {
  if (items.length === 0) return [];
  const chunks: T[][] = [];
  for (let i = 0; i < items.length; i += size) {
    chunks.push(items.slice(i, i + size));
  }
  return chunks;
}

export function normalizeSqlValue(attr: string, val: any, booleanCols?: readonly string[]): string | number {
  if (booleanCols?.includes(attr) || typeof val === 'boolean') {
    return val === true || val === 'true' || val === 1 ? 1 : 0;
  }
  return val;
}

export function buildAstWhereClause(
  paramsMap: Record<string, ASTValue> | undefined,
  allowedAttrs: readonly string[],
  alias: string,
  booleanCols?: readonly string[]
): { clauses: string[]; values: (string | number)[] } {
  const clauses: string[] = [];
  const values: (string | number)[] = [];
  if (!paramsMap) return { clauses, values };

  for (const attr of allowedAttrs) {
    const astVal = paramsMap[attr];
    if (!astVal || !astVal.set) continue;

    const col = `${alias}.${attr}`;
    const { fn, params } = astVal.op;

    if (fn === 'set' && params.length >= 1) {
      clauses.push(`${col} = ?`);
      values.push(normalizeSqlValue(attr, params[0], booleanCols));
    } else if (fn === 'gt' && params.length >= 1) {
      clauses.push(`${col} > ?`);
      values.push(Number(params[0]));
    } else if (fn === 'gte' && params.length >= 1) {
      clauses.push(`${col} >= ?`);
      values.push(Number(params[0]));
    } else if (fn === 'lt' && params.length >= 1) {
      clauses.push(`${col} < ?`);
      values.push(Number(params[0]));
    } else if (fn === 'lte' && params.length >= 1) {
      clauses.push(`${col} <= ?`);
      values.push(Number(params[0]));
    } else if (fn === 'rng' && params.length >= 2) {
      clauses.push(`${col} >= ? AND ${col} <= ?`);
      values.push(Number(params[0]), Number(params[1]));
    }
  }

  return { clauses, values };
}

export function mapRawPublisher(row: Record<string, any>, authorIds: string[] = []): Record<string, any> {
  return {
    id: row.id,
    name: row.name,
    country: row.country,
    tier: row.tier,
    authors: authorIds,
  };
}

export function mapRawAuthor(row: Record<string, any>): Record<string, any> {
  return {
    id: row.id,
    name: row.name,
    country: row.country,
    rating: row.rating,
    publisher: row.publisher_id,
    best_selling: row.best_selling_id,
  };
}

export function mapRawBook(row: Record<string, any>, reviewIds: string[] = []): Record<string, any> {
  return {
    id: row.id,
    title: row.title,
    genre: row.genre,
    sales: row.sales,
    price: row.price,
    author: row.author_id,
    reviews: reviewIds,
  };
}

export function mapRawReview(row: Record<string, any>): Record<string, any> {
  return {
    id: row.id,
    rating: row.rating,
    verified: Boolean(row.verified),
    book: row.book_id,
    reader: row.reader_id,
  };
}

export function mapRawReader(row: Record<string, any>, reviewIds: string[] = []): Record<string, any> {
  return {
    id: row.id,
    username: row.username,
    tier: row.tier,
    country: row.country,
    reviews: reviewIds,
  };
}

export async function queryTableWithOptionalIds(
  db: TrackedDatabase,
  entity: EntityName,
  paramsMap: Record<string, ASTValue> | undefined,
  idFilter?: { column: string; ids: readonly string[] },
  childFkSpec?: { childTable: string; fkColumn: string }
): Promise<Record<string, any>[]> {
  const meta = ENTITY_TABLES[entity];
  const scalarAttrs = meta.columns.filter((c) => !c.endsWith('_id'));
  const { clauses, values } = buildAstWhereClause(paramsMap, scalarAttrs, meta.alias, meta.booleanCols);

  const selectCols = meta.columns.map((c) => `${meta.alias}.${c}`).join(', ');
  const fkSelect = childFkSpec ? `, GROUP_CONCAT(fk_c.id) as _child_fk_ids` : '';
  const fkJoin = childFkSpec
    ? ` LEFT JOIN ${childFkSpec.childTable} fk_c ON fk_c.${childFkSpec.fkColumn} = ${meta.alias}.id`
    : '';
  const groupBy = childFkSpec ? ` GROUP BY ${meta.alias}.id` : '';

  if (!idFilter) {
    const whereSql = clauses.length > 0 ? ` WHERE ${clauses.join(' AND ')}` : '';
    const sql = `SELECT ${selectCols}${fkSelect} FROM ${meta.table} ${meta.alias}${fkJoin}${whereSql}${groupBy}`;
    return db.all(sql, values, { isJoin: Boolean(childFkSpec) });
  }

  const uniqueIds = [...new Set(idFilter.ids.filter((id) => id !== null && id !== undefined))];
  if (uniqueIds.length === 0) {
    return [];
  }

  const results: Record<string, any>[] = [];
  for (const chunk of chunkArray(uniqueIds)) {
    const placeholders = chunk.map(() => '?').join(', ');
    const allClauses = [`${meta.alias}.${idFilter.column} IN (${placeholders})`, ...clauses];
    const sql = `SELECT ${selectCols}${fkSelect} FROM ${meta.table} ${meta.alias}${fkJoin} WHERE ${allClauses.join(' AND ')}${groupBy}`;
    const rows = await db.all(sql, [...chunk, ...values], { isJoin: Boolean(childFkSpec) });
    results.push(...rows);
  }
  return results;
}

export function parseChildFkIds(row: Record<string, any>): string[] {
  if (!row._child_fk_ids) return [];
  return String(row._child_fk_ids).split(',').filter(Boolean);
}

export async function fetchChildFkMap(
  db: TrackedDatabase,
  childTable: string,
  fkColumn: string,
  parentIds: readonly string[]
): Promise<Map<string, string[]>> {
  const map = new Map<string, string[]>();
  const uniqueIds = [...new Set(parentIds)];
  if (uniqueIds.length === 0) return map;

  for (const chunk of chunkArray(uniqueIds)) {
    const placeholders = chunk.map(() => '?').join(', ');
    const rows = await db.all<{ id: string; fk: string }>(
      `SELECT id, ${fkColumn} as fk FROM ${childTable} WHERE ${fkColumn} IN (${placeholders})`,
      chunk
    );
    for (const row of rows) {
      let arr = map.get(row.fk);
      if (!arr) {
        arr = [];
        map.set(row.fk, arr);
      }
      arr.push(row.id);
    }
  }
  return map;
}
