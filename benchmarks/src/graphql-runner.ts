import DataLoader from 'dataloader';
import { buildSchema, graphql, type GraphQLSchema } from 'graphql';
import type { TrackedDatabase } from './db.js';
import { GRAPHQL_SDL } from './schema.js';
import {
  chunkArray,
  ENTITY_TABLES,
  mapRawAuthor,
  mapRawBook,
  mapRawPublisher,
  mapRawReader,
  mapRawReview,
} from './sql-helpers.js';

export type GraphQLMode = 'graphql_vanilla' | 'graphql_dataloader';

interface GraphQLContext {
  loaders?: {
    publisherById: DataLoader<string, any>;
    authorsByPublisherId: DataLoader<string, any[]>;
    authorById: DataLoader<string, any>;
    bookById: DataLoader<string, any>;
    reviewsByBookId: DataLoader<string, any[]>;
    reviewsByReaderId: DataLoader<string, any[]>;
    readerById: DataLoader<string, any>;
  };
}

function buildSqlFilters(args: Record<string, any>, alias: string) {
  const clauses: string[] = [];
  const values: (string | number)[] = [];

  if (args.country !== undefined) {
    clauses.push(`${alias}.country = ?`);
    values.push(args.country);
  }
  if (args.tier !== undefined) {
    clauses.push(`${alias}.tier = ?`);
    values.push(args.tier);
  }
  if (args.ratingGte !== undefined) {
    clauses.push(`${alias}.rating >= ?`);
    values.push(Number(args.ratingGte));
  }
  if (args.genre !== undefined) {
    clauses.push(`${alias}.genre = ?`);
    values.push(args.genre);
  }
  if (args.salesGte !== undefined) {
    clauses.push(`${alias}.sales >= ?`);
    values.push(Number(args.salesGte));
  }
  if (args.priceLte !== undefined) {
    clauses.push(`${alias}.price <= ?`);
    values.push(Number(args.priceLte));
  }
  if (args.title !== undefined) {
    clauses.push(`${alias}.title = ?`);
    values.push(args.title);
  }
  if (args.verified !== undefined) {
    clauses.push(`${alias}.verified = ?`);
    values.push(args.verified ? 1 : 0);
  }

  return { clauses, values };
}

function applyPagination<T>(rows: T[], args: { offset?: number; limit?: number }): T[] {
  let out = rows;
  if (args.offset !== undefined && args.offset > 0) {
    out = out.slice(args.offset);
  }
  if (args.limit !== undefined && args.limit >= 0) {
    out = out.slice(0, args.limit);
  }
  return out;
}

function filterAuthorsInMemory(rows: any[], args: any): any[] {
  let out = rows;
  if (args.country !== undefined) out = out.filter((a) => a.country === args.country);
  if (args.ratingGte !== undefined) out = out.filter((a) => a.rating >= args.ratingGte);
  return applyPagination(out, args);
}

function filterReviewsInMemory(rows: any[], args: any): any[] {
  let out = rows;
  if (args.ratingGte !== undefined) out = out.filter((r) => r.rating >= args.ratingGte);
  if (args.verified !== undefined) out = out.filter((r) => r.verified === args.verified);
  return applyPagination(out, args);
}

function filterBookInMemory(book: any | null, args: any): any | null {
  if (!book) return null;
  if (args.title !== undefined && book.title !== args.title) return null;
  if (args.genre !== undefined && book.genre !== args.genre) return null;
  if (args.salesGte !== undefined && book.sales < args.salesGte) return null;
  if (args.priceLte !== undefined && book.price > args.priceLte) return null;
  return book;
}

function filterReaderInMemory(reader: any | null, args: any): any | null {
  if (!reader) return null;
  if (args.country !== undefined && reader.country !== args.country) return null;
  if (args.tier !== undefined && reader.tier !== args.tier) return null;
  return reader;
}

export class GraphQLBenchmarkRunner {
  private readonly schema: GraphQLSchema;
  private readonly db: TrackedDatabase;

  constructor(db: TrackedDatabase) {
    this.db = db;
    this.schema = buildSchema(GRAPHQL_SDL);
  }

  private createLoaders(): NonNullable<GraphQLContext['loaders']> {
    const db = this.db;

    const batchById = async (
      keys: readonly string[],
      table: string,
      cols: readonly string[],
      mapper: (row: any) => any
    ) => {
      const unique = [...new Set(keys)];
      const byId = new Map<string, any>();
      for (const chunk of chunkArray(unique)) {
        const ph = chunk.map(() => '?').join(', ');
        const rows = await db.all(`SELECT ${cols.join(', ')} FROM ${table} WHERE id IN (${ph})`, chunk);
        for (const r of rows) {
          byId.set(r.id, mapper(r));
        }
      }
      return keys.map((k) => byId.get(k) ?? null);
    };

    const batchByFk = async (
      keys: readonly string[],
      table: string,
      fkCol: string,
      cols: readonly string[],
      mapper: (row: any) => any
    ) => {
      const unique = [...new Set(keys)];
      const byFk = new Map<string, any[]>();
      for (const chunk of chunkArray(unique)) {
        const ph = chunk.map(() => '?').join(', ');
        const rows = await db.all(`SELECT ${cols.join(', ')} FROM ${table} WHERE ${fkCol} IN (${ph})`, chunk);
        for (const r of rows) {
          const mapped = mapper(r);
          const fkVal = r[fkCol];
          let arr = byFk.get(fkVal);
          if (!arr) {
            arr = [];
            byFk.set(fkVal, arr);
          }
          arr.push(mapped);
        }
      }
      return keys.map((k) => byFk.get(k) ?? []);
    };

    return {
      publisherById: new DataLoader((keys) =>
        batchById(keys, 'publishers', ENTITY_TABLES.publisher.columns, (r) => mapRawPublisher(r))
      ),
      authorsByPublisherId: new DataLoader((keys) =>
        batchByFk(keys, 'authors', 'publisher_id', ENTITY_TABLES.author.columns, mapRawAuthor)
      ),
      authorById: new DataLoader((keys) =>
        batchById(keys, 'authors', ENTITY_TABLES.author.columns, mapRawAuthor)
      ),
      bookById: new DataLoader((keys) =>
        batchById(keys, 'books', ENTITY_TABLES.book.columns, (r) => mapRawBook(r))
      ),
      reviewsByBookId: new DataLoader((keys) =>
        batchByFk(keys, 'reviews', 'book_id', ENTITY_TABLES.review.columns, mapRawReview)
      ),
      reviewsByReaderId: new DataLoader((keys) =>
        batchByFk(keys, 'reviews', 'reader_id', ENTITY_TABLES.review.columns, mapRawReview)
      ),
      readerById: new DataLoader((keys) =>
        batchById(keys, 'readers', ENTITY_TABLES.reader.columns, (r) => mapRawReader(r))
      ),
    };
  }

  private wrapPublisher(raw: any, context: GraphQLContext) {
    return {
      id: raw.id,
      name: raw.name,
      country: raw.country,
      tier: raw.tier,
      authors: async (args: any) => {
        if (context.loaders) {
          const list = await context.loaders.authorsByPublisherId.load(raw.id);
          return filterAuthorsInMemory(list, args).map((a) => this.wrapAuthor(a, context));
        }
        const { clauses, values } = buildSqlFilters(args, 'a');
        const allClauses = ['a.publisher_id = ?', ...clauses];
        const cols = ENTITY_TABLES.author.columns.map((c) => `a.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM authors a WHERE ${allClauses.join(' AND ')}`, [
          raw.id,
          ...values,
        ]);
        return applyPagination(rows.map(mapRawAuthor), args).map((a) => this.wrapAuthor(a, context));
      },
    };
  }

  private wrapAuthor(raw: any, context: GraphQLContext) {
    return {
      id: raw.id,
      name: raw.name,
      country: raw.country,
      rating: raw.rating,
      publisher: async () => {
        if (!raw.publisher) return null;
        if (context.loaders) {
          const pub = await context.loaders.publisherById.load(raw.publisher);
          return pub ? this.wrapPublisher(pub, context) : null;
        }
        const cols = ENTITY_TABLES.publisher.columns.join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM publishers WHERE id = ?`, [raw.publisher]);
        return rows[0] ? this.wrapPublisher(mapRawPublisher(rows[0]), context) : null;
      },
      best_selling: async (args: any) => {
        if (!raw.best_selling) return null;
        if (context.loaders) {
          const book = await context.loaders.bookById.load(raw.best_selling);
          const filtered = filterBookInMemory(book, args);
          return filtered ? this.wrapBook(filtered, context) : null;
        }
        const { clauses, values } = buildSqlFilters(args, 'b');
        const allClauses = ['b.id = ?', ...clauses];
        const cols = ENTITY_TABLES.book.columns.map((c) => `b.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM books b WHERE ${allClauses.join(' AND ')}`, [
          raw.best_selling,
          ...values,
        ]);
        return rows[0] ? this.wrapBook(mapRawBook(rows[0]), context) : null;
      },
    };
  }

  private wrapBook(raw: any, context: GraphQLContext) {
    return {
      id: raw.id,
      title: raw.title,
      genre: raw.genre,
      sales: raw.sales,
      price: raw.price,
      author: async () => {
        if (!raw.author) return null;
        if (context.loaders) {
          const a = await context.loaders.authorById.load(raw.author);
          return a ? this.wrapAuthor(a, context) : null;
        }
        const cols = ENTITY_TABLES.author.columns.join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM authors WHERE id = ?`, [raw.author]);
        return rows[0] ? this.wrapAuthor(mapRawAuthor(rows[0]), context) : null;
      },
      reviews: async (args: any) => {
        if (context.loaders) {
          const list = await context.loaders.reviewsByBookId.load(raw.id);
          return filterReviewsInMemory(list, args).map((r) => this.wrapReview(r, context));
        }
        const { clauses, values } = buildSqlFilters(args, 'r');
        const allClauses = ['r.book_id = ?', ...clauses];
        const cols = ENTITY_TABLES.review.columns.map((c) => `r.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM reviews r WHERE ${allClauses.join(' AND ')}`, [
          raw.id,
          ...values,
        ]);
        return applyPagination(rows.map(mapRawReview), args).map((r) => this.wrapReview(r, context));
      },
    };
  }

  private wrapReview(raw: any, context: GraphQLContext) {
    return {
      id: raw.id,
      rating: raw.rating,
      verified: raw.verified,
      book: async () => {
        if (!raw.book) return null;
        if (context.loaders) {
          const b = await context.loaders.bookById.load(raw.book);
          return b ? this.wrapBook(b, context) : null;
        }
        const cols = ENTITY_TABLES.book.columns.join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM books WHERE id = ?`, [raw.book]);
        return rows[0] ? this.wrapBook(mapRawBook(rows[0]), context) : null;
      },
      reader: async (args: any) => {
        if (!raw.reader) return null;
        if (context.loaders) {
          const u = await context.loaders.readerById.load(raw.reader);
          const filtered = filterReaderInMemory(u, args);
          return filtered ? this.wrapReader(filtered, context) : null;
        }
        const { clauses, values } = buildSqlFilters(args, 'u');
        const allClauses = ['u.id = ?', ...clauses];
        const cols = ENTITY_TABLES.reader.columns.map((c) => `u.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM readers u WHERE ${allClauses.join(' AND ')}`, [
          raw.reader,
          ...values,
        ]);
        return rows[0] ? this.wrapReader(mapRawReader(rows[0]), context) : null;
      },
    };
  }

  private wrapReader(raw: any, context: GraphQLContext) {
    return {
      id: raw.id,
      username: raw.username,
      tier: raw.tier,
      country: raw.country,
      reviews: async (args: any) => {
        if (context.loaders) {
          const list = await context.loaders.reviewsByReaderId.load(raw.id);
          return filterReviewsInMemory(list, args).map((r) => this.wrapReview(r, context));
        }
        const { clauses, values } = buildSqlFilters(args, 'r');
        const allClauses = ['r.reader_id = ?', ...clauses];
        const cols = ENTITY_TABLES.review.columns.map((c) => `r.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM reviews r WHERE ${allClauses.join(' AND ')}`, [
          raw.id,
          ...values,
        ]);
        return applyPagination(rows.map(mapRawReview), args).map((r) => this.wrapReview(r, context));
      },
    };
  }

  private createRootValue(context: GraphQLContext) {
    return {
      publisher: async (args: any) => {
        const { clauses, values } = buildSqlFilters(args, 'p');
        const whereSql = clauses.length > 0 ? ` WHERE ${clauses.join(' AND ')}` : '';
        const cols = ENTITY_TABLES.publisher.columns.map((c) => `p.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM publishers p${whereSql}`, values);
        return applyPagination(rows.map((r) => mapRawPublisher(r)), args).map((p) =>
          this.wrapPublisher(p, context)
        );
      },
      author: async (args: any) => {
        const { clauses, values } = buildSqlFilters(args, 'a');
        const whereSql = clauses.length > 0 ? ` WHERE ${clauses.join(' AND ')}` : '';
        const cols = ENTITY_TABLES.author.columns.map((c) => `a.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM authors a${whereSql}`, values);
        return applyPagination(rows.map(mapRawAuthor), args).map((a) => this.wrapAuthor(a, context));
      },
      book: async (args: any) => {
        const { clauses, values } = buildSqlFilters(args, 'b');
        const whereSql = clauses.length > 0 ? ` WHERE ${clauses.join(' AND ')}` : '';
        const cols = ENTITY_TABLES.book.columns.map((c) => `b.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM books b${whereSql}`, values);
        return applyPagination(rows.map((r) => mapRawBook(r)), args).map((b) => this.wrapBook(b, context));
      },
      review: async (args: any) => {
        const { clauses, values } = buildSqlFilters(args, 'r');
        const whereSql = clauses.length > 0 ? ` WHERE ${clauses.join(' AND ')}` : '';
        const cols = ENTITY_TABLES.review.columns.map((c) => `r.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM reviews r${whereSql}`, values);
        return applyPagination(rows.map(mapRawReview), args).map((r) => this.wrapReview(r, context));
      },
      reader: async (args: any) => {
        const { clauses, values } = buildSqlFilters(args, 'u');
        const whereSql = clauses.length > 0 ? ` WHERE ${clauses.join(' AND ')}` : '';
        const cols = ENTITY_TABLES.reader.columns.map((c) => `u.${c}`).join(', ');
        const rows = await this.db.all(`SELECT ${cols} FROM readers u${whereSql}`, values);
        return applyPagination(rows.map((r) => mapRawReader(r)), args).map((u) => this.wrapReader(u, context));
      },
    };
  }

  async execute(source: string, mode: GraphQLMode): Promise<{ data: any; errors?: any[] }> {
    const context: GraphQLContext = mode === 'graphql_dataloader' ? { loaders: this.createLoaders() } : {};
    const rootValue = this.createRootValue(context);
    const res = await graphql({
      schema: this.schema,
      source,
      rootValue,
      contextValue: context,
    });
    return {
      data: res.data,
      errors: res.errors as any[] | undefined,
    };
  }
}
