import type { ASTValue, QueryNode } from '@spanql/ql-lib';
import type { ResolverContext } from '../../packages/core/dist/src/index.js';
import type { TrackedDatabase } from './db.js';
import {
  buildAstWhereClause,
  chunkArray,
  fetchChildFkMap,
  mapRawAuthor,
  mapRawBook,
  mapRawPublisher,
  mapRawReader,
  mapRawReview,
  parseChildFkIds,
  queryTableWithOptionalIds,
} from './sql-helpers.js';

export function unwrapId(val: any): string | null {
  if (val === null || val === undefined) return null;
  if (typeof val === 'object') return val.id ? String(val.id) : null;
  return String(val);
}

export function isContextSettled(ctx: ResolverContext | null): boolean {
  if (!ctx) return false;
  if (ctx.status === 'SETTLED') return true;
  if (ctx.status === 'PRUNED') {
    let pruner = ctx.pruned_by;
    while (pruner && pruner.status === 'PRUNED') {
      pruner = pruner.pruned_by;
    }
    return pruner?.status === 'SETTLED';
  }
  return false;
}

export function getSettledRecords(ctx: ResolverContext | null): any[] | null {
  if (!isContextSettled(ctx)) return null;
  return extractContextRecords(ctx);
}

/**
 * Extracts resolved records for a parent/child ResolverContext, including when
 * that context was itself PRUNED and nested inside an ancestor's results.
 */
export function extractContextRecords(ctx: ResolverContext | null): any[] {
  if (!ctx) return [];
  if (ctx.status !== 'PRUNED') {
    return ctx.results() ?? [];
  }

  // Walk up pruning chain using QueryNode.pruned_by
  const chain: string[] = [];
  let currentPath = ctx.activePath;
  let pruner: QueryNode | null = ctx.pruned_by;
  if (!pruner) return [];

  const fieldName = currentPath.split('.').pop() ?? '';
  chain.unshift(fieldName);

  while (pruner.status === 'PRUNED' && pruner.pruned_by) {
    const pField = (pruner.activePath ?? '').split('.').pop() ?? '';
    chain.unshift(pField);
    pruner = pruner.pruned_by;
  }

  let records: any[] = pruner.results ?? [];
  for (const key of chain) {
    const next: any[] = [];
    for (const rec of records) {
      const val = rec?.[key];
      if (Array.isArray(val)) next.push(...val);
      else if (val && typeof val === 'object') next.push(val);
    }
    records = next;
  }
  return records;
}

export interface PublisherExecOpts {
  db: TrackedDatabase;
  ctx: ResolverContext;
  settledAuthors: any[] | null;
  pruneAuthors: boolean;
  authorFilterParams?: Record<string, ASTValue>;
}

export async function execPublisherResolver(opts: PublisherExecOpts): Promise<any[]> {
  const { db, ctx, settledAuthors, pruneAuthors, authorFilterParams } = opts;

  if (pruneAuthors) {
    const pubWhere = buildAstWhereClause(ctx.params(), ['id', 'name', 'country', 'tier'], 'p');
    const authWhere = buildAstWhereClause(authorFilterParams, ['id', 'name', 'country', 'rating'], 'a');
    const hasChildFilter = authWhere.clauses.length > 0;
    const joinType = hasChildFilter ? 'INNER JOIN' : 'LEFT JOIN';
    const allClauses = [...pubWhere.clauses, ...authWhere.clauses];
    const whereSql = allClauses.length > 0 ? ` WHERE ${allClauses.join(' AND ')}` : '';

    const rows = await db.all(
      `SELECT p.id as p_id, p.name as p_name, p.country as p_country, p.tier as p_tier,
              a.id as a_id, a.name as a_name, a.country as a_country, a.rating as a_rating,
              a.publisher_id as a_publisher_id, a.best_selling_id as a_best_selling_id
       FROM publishers p
       ${joinType} authors a ON a.publisher_id = p.id${whereSql}`,
      [...pubWhere.values, ...authWhere.values],
      { isJoin: true }
    );

    const pubMap = new Map<string, any>();
    for (const r of rows) {
      let pub = pubMap.get(r.p_id);
      if (!pub) {
        pub = {
          id: r.p_id,
          name: r.p_name,
          country: r.p_country,
          tier: r.p_tier,
          authors: [],
        };
        pubMap.set(r.p_id, pub);
      }
      if (r.a_id) {
        pub.authors.push({
          id: r.a_id,
          name: r.a_name,
          country: r.a_country,
          rating: r.a_rating,
          publisher: r.a_publisher_id,
          best_selling: r.a_best_selling_id,
        });
      }
    }

    const publishers = [...pubMap.values()];

    // Handle 2-level nested prune: publisher -> authors(pruned) -> best_selling(pruned)
    const authorsCtx = ctx.childOrNull('authors');
    const bestCtx = authorsCtx?.childOrNull('best_selling');
    if (bestCtx && bestCtx.status === 'PRUNED') {
      const bookIds = new Set<string>();
      for (const pub of publishers) {
        for (const a of pub.authors) {
          if (a.best_selling) bookIds.add(a.best_selling);
        }
      }
      const bookRows = await queryTableWithOptionalIds(db, 'book', bestCtx.params(), {
        column: 'id',
        ids: [...bookIds],
      });
      const bookMap = new Map(bookRows.map((b) => [b.id, mapRawBook(b)]));
      for (const pub of publishers) {
        for (const a of pub.authors) {
          a.best_selling = a.best_selling ? (bookMap.get(a.best_selling) ?? null) : null;
        }
      }

      const reviewsCtx = bestCtx.childOrNull('reviews');
      if (reviewsCtx) {
        const activeBookIds = [...bookMap.keys()];
        if (reviewsCtx.status === 'PRUNED') {
          const revRows = await queryTableWithOptionalIds(db, 'review', reviewsCtx.params(), {
            column: 'book_id',
            ids: activeBookIds,
          });
          const revByBook = new Map<string, any[]>();
          for (const rev of revRows) {
            let list = revByBook.get(rev.book_id);
            if (!list) {
              list = [];
              revByBook.set(rev.book_id, list);
            }
            list.push(mapRawReview(rev));
          }
          for (const bookObj of bookMap.values()) {
            bookObj.reviews = revByBook.get(bookObj.id) ?? [];
          }
        } else {
          const fkMap = await fetchChildFkMap(db, 'reviews', 'book_id', activeBookIds);
          for (const bookObj of bookMap.values()) {
            bookObj.reviews = fkMap.get(bookObj.id) ?? [];
          }
        }
      }
    }

    return publishers;
  }

  let rawPubs: Record<string, any>[];
  if (settledAuthors !== null) {
    const pubIds = settledAuthors.map((a) => unwrapId(a.publisher)).filter((x): x is string => Boolean(x));
    rawPubs = await queryTableWithOptionalIds(db, 'publisher', ctx.params(), {
      column: 'id',
      ids: pubIds,
    });
    const authorsByPub = new Map<string, string[]>();
    for (const a of settledAuthors) {
      const pid = unwrapId(a.publisher);
      if (!pid) continue;
      let list = authorsByPub.get(pid);
      if (!list) {
        list = [];
        authorsByPub.set(pid, list);
      }
      list.push(a.id);
    }
    return rawPubs.map((p) => mapRawPublisher(p, authorsByPub.get(p.id) ?? []));
  }

  const hasAuthorsChild = ctx.hasChild('authors');
  rawPubs = await queryTableWithOptionalIds(
    db,
    'publisher',
    ctx.params(),
    undefined,
    hasAuthorsChild ? { childTable: 'authors', fkColumn: 'publisher_id' } : undefined
  );
  return rawPubs.map((p) => mapRawPublisher(p, hasAuthorsChild ? parseChildFkIds(p) : []));
}

export interface AuthorExecOpts {
  db: TrackedDatabase;
  ctx: ResolverContext;
  settledPublishersParent: any[] | null;
  settledPublishersChild: any[] | null;
  settledBestSelling: any[] | null;
  pruneBestSelling: boolean;
  bestSellingFilterParams?: Record<string, ASTValue>;
}

export async function execAuthorResolver(opts: AuthorExecOpts): Promise<any[]> {
  const {
    db,
    ctx,
    settledPublishersParent,
    settledPublishersChild,
    settledBestSelling,
    pruneBestSelling,
    bestSellingFilterParams,
  } = opts;

  // Determine optional ID constraints from any already-settled neighbor
  let idFilter: { column: string; ids: string[] } | undefined;
  if (settledBestSelling !== null) {
    idFilter = {
      column: 'best_selling_id',
      ids: settledBestSelling.map((b) => unwrapId(b.id)).filter((x): x is string => Boolean(x)),
    };
  } else if (settledPublishersParent !== null) {
    idFilter = {
      column: 'publisher_id',
      ids: settledPublishersParent.map((p) => unwrapId(p.id)).filter((x): x is string => Boolean(x)),
    };
  } else if (settledPublishersChild !== null) {
    idFilter = {
      column: 'publisher_id',
      ids: settledPublishersChild.map((p) => unwrapId(p.id)).filter((x): x is string => Boolean(x)),
    };
  }

  if (pruneBestSelling) {
    const authWhere = buildAstWhereClause(ctx.params(), ['id', 'name', 'country', 'rating'], 'a');
    const bookWhere = buildAstWhereClause(bestSellingFilterParams, ['id', 'title', 'genre', 'sales', 'price'], 'b');
    const hasChildFilter = bookWhere.clauses.length > 0;
    const joinType = hasChildFilter ? 'INNER JOIN' : 'LEFT JOIN';

    const baseClauses = [...authWhere.clauses, ...bookWhere.clauses];
    const baseValues = [...authWhere.values, ...bookWhere.values];

    const selectSql = `SELECT a.id as a_id, a.name as a_name, a.country as a_country, a.rating as a_rating,
              a.publisher_id as a_publisher_id, a.best_selling_id as a_best_selling_id,
              b.id as b_id, b.title as b_title, b.genre as b_genre, b.sales as b_sales,
              b.price as b_price, b.author_id as b_author_id
       FROM authors a
       ${joinType} books b ON a.best_selling_id = b.id`;

    let rows: Record<string, any>[] = [];
    if (idFilter) {
      const uniqueIds = [...new Set(idFilter.ids.filter(Boolean))];
      for (const chunk of chunkArray(uniqueIds)) {
        const placeholders = chunk.map(() => '?').join(', ');
        const allClauses = [`a.${idFilter.column} IN (${placeholders})`, ...baseClauses];
        const part = await db.all(`${selectSql} WHERE ${allClauses.join(' AND ')}`, [...chunk, ...baseValues], {
          isJoin: true,
        });
        rows.push(...part);
      }
    } else {
      const whereSql = baseClauses.length > 0 ? ` WHERE ${baseClauses.join(' AND ')}` : '';
      rows = await db.all(`${selectSql}${whereSql}`, baseValues, { isJoin: true });
    }

    const authors = rows.map((r) => ({
      id: r.a_id,
      name: r.a_name,
      country: r.a_country,
      rating: r.a_rating,
      publisher: r.a_publisher_id,
      best_selling: r.b_id
        ? {
            id: r.b_id,
            title: r.b_title,
            genre: r.b_genre,
            sales: r.b_sales,
            price: r.b_price,
            author: r.b_author_id,
            reviews: [] as string[],
          }
        : null,
    }));

    const bestCtx = ctx.childOrNull('best_selling');
    const reviewsCtx = bestCtx?.childOrNull('reviews');
    if (reviewsCtx) {
      const bookIds = authors.map((a) => a.best_selling?.id).filter(Boolean) as string[];
      if (reviewsCtx.status === 'PRUNED') {
        const revRows = await queryTableWithOptionalIds(db, 'review', reviewsCtx.params(), {
          column: 'book_id',
          ids: bookIds,
        });
        const revByBook = new Map<string, any[]>();
        for (const rev of revRows) {
          let list = revByBook.get(rev.book_id);
          if (!list) {
            list = [];
            revByBook.set(rev.book_id, list);
          }
          list.push(mapRawReview(rev));
        }
        for (const a of authors) {
          if (a.best_selling) {
            a.best_selling.reviews = revByBook.get(a.best_selling.id) ?? [];
          }
        }
      } else {
        const fkMap = await fetchChildFkMap(db, 'reviews', 'book_id', bookIds);
        for (const a of authors) {
          if (a.best_selling) {
            a.best_selling.reviews = fkMap.get(a.best_selling.id) ?? [];
          }
        }
      }
    }

    return authors;
  }

  const rawAuthors = await queryTableWithOptionalIds(db, 'author', ctx.params(), idFilter);
  return rawAuthors.map(mapRawAuthor);
}

export interface BookExecOpts {
  db: TrackedDatabase;
  ctx: ResolverContext;
  settledAuthorParent: any[] | null;
  settledAuthorChild: any[] | null;
  settledReviews: any[] | null;
  pruneReviews: boolean;
  reviewFilterParams?: Record<string, ASTValue>;
}

export async function execBookResolver(opts: BookExecOpts): Promise<any[]> {
  const { db, ctx, settledAuthorParent, settledAuthorChild, settledReviews, pruneReviews, reviewFilterParams } = opts;

  let idFilter: { column: string; ids: string[] } | undefined;
  if (settledAuthorParent !== null) {
    idFilter = {
      column: 'id',
      ids: settledAuthorParent.map((a) => unwrapId(a.best_selling)).filter((x): x is string => Boolean(x)),
    };
  } else if (settledAuthorChild !== null) {
    idFilter = {
      column: 'author_id',
      ids: settledAuthorChild.map((a) => unwrapId(a.id)).filter((x): x is string => Boolean(x)),
    };
  } else if (settledReviews !== null) {
    idFilter = {
      column: 'id',
      ids: settledReviews.map((r) => unwrapId(r.book)).filter((x): x is string => Boolean(x)),
    };
  }

  if (pruneReviews) {
    const bookWhere = buildAstWhereClause(ctx.params(), ['id', 'title', 'genre', 'sales', 'price'], 'b');
    const revWhere = buildAstWhereClause(reviewFilterParams, ['id', 'rating', 'verified'], 'r', ['verified']);
    const hasChildFilter = revWhere.clauses.length > 0;
    const joinType = hasChildFilter ? 'INNER JOIN' : 'LEFT JOIN';

    const baseClauses = [...bookWhere.clauses, ...revWhere.clauses];
    const baseValues = [...bookWhere.values, ...revWhere.values];

    const selectSql = `SELECT b.id as b_id, b.title as b_title, b.genre as b_genre, b.sales as b_sales,
              b.price as b_price, b.author_id as b_author_id,
              r.id as r_id, r.rating as r_rating, r.verified as r_verified,
              r.book_id as r_book_id, r.reader_id as r_reader_id
       FROM books b
       ${joinType} reviews r ON r.book_id = b.id`;

    let rows: Record<string, any>[] = [];
    if (idFilter) {
      const uniqueIds = [...new Set(idFilter.ids.filter(Boolean))];
      for (const chunk of chunkArray(uniqueIds)) {
        const placeholders = chunk.map(() => '?').join(', ');
        const allClauses = [`b.${idFilter.column} IN (${placeholders})`, ...baseClauses];
        const part = await db.all(`${selectSql} WHERE ${allClauses.join(' AND ')}`, [...chunk, ...baseValues], {
          isJoin: true,
        });
        rows.push(...part);
      }
    } else {
      const whereSql = baseClauses.length > 0 ? ` WHERE ${baseClauses.join(' AND ')}` : '';
      rows = await db.all(`${selectSql}${whereSql}`, baseValues, { isJoin: true });
    }

    const bookMap = new Map<string, any>();
    for (const row of rows) {
      let book = bookMap.get(row.b_id);
      if (!book) {
        book = {
          id: row.b_id,
          title: row.b_title,
          genre: row.b_genre,
          sales: row.b_sales,
          price: row.b_price,
          author: row.b_author_id,
          reviews: [],
        };
        bookMap.set(row.b_id, book);
      }
      if (row.r_id) {
        book.reviews.push({
          id: row.r_id,
          rating: row.r_rating,
          verified: Boolean(row.r_verified),
          book: row.r_book_id,
          reader: row.r_reader_id,
        });
      }
    }

    const books = [...bookMap.values()];

    // Handle 2-level nested prune: book -> reviews(pruned) -> reader(pruned)
    const reviewsCtx = ctx.childOrNull('reviews');
    const readerCtx = reviewsCtx?.childOrNull('reader');
    if (readerCtx && readerCtx.status === 'PRUNED') {
      const readerIds = new Set<string>();
      for (const book of books) {
        for (const rev of book.reviews) {
          if (rev.reader) readerIds.add(rev.reader);
        }
      }
      const readerRows = await queryTableWithOptionalIds(db, 'reader', readerCtx.params(), {
        column: 'id',
        ids: [...readerIds],
      });
      const readerMap = new Map(readerRows.map((u) => [u.id, mapRawReader(u)]));
      for (const book of books) {
        for (const rev of book.reviews) {
          rev.reader = rev.reader ? (readerMap.get(rev.reader) ?? null) : null;
        }
      }
    }

    return books;
  }

  const needReviewsFk = ctx.hasChild('reviews') && settledReviews === null;
  const rawBooks = await queryTableWithOptionalIds(
    db,
    'book',
    ctx.params(),
    idFilter,
    needReviewsFk ? { childTable: 'reviews', fkColumn: 'book_id' } : undefined
  );

  if (settledReviews !== null) {
    const revByBook = new Map<string, string[]>();
    for (const r of settledReviews) {
      const bid = unwrapId(r.book);
      if (!bid) continue;
      let list = revByBook.get(bid);
      if (!list) {
        list = [];
        revByBook.set(bid, list);
      }
      list.push(r.id);
    }
    return rawBooks.map((b) => mapRawBook(b, revByBook.get(b.id) ?? []));
  }

  return rawBooks.map((b) => mapRawBook(b, needReviewsFk ? parseChildFkIds(b) : []));
}

export interface ReviewExecOpts {
  db: TrackedDatabase;
  ctx: ResolverContext;
  settledBookParent: any[] | null;
  settledReaderParent: any[] | null;
  settledBookChild: any[] | null;
  settledReaderChild: any[] | null;
  pruneReader: boolean;
  readerFilterParams?: Record<string, ASTValue>;
}

export async function execReviewResolver(opts: ReviewExecOpts): Promise<any[]> {
  const {
    db,
    ctx,
    settledBookParent,
    settledReaderParent,
    settledBookChild,
    settledReaderChild,
    pruneReader,
    readerFilterParams,
  } = opts;

  let idFilter: { column: string; ids: string[] } | undefined;
  if (settledBookParent !== null) {
    idFilter = { column: 'book_id', ids: settledBookParent.map((b) => b.id) };
  } else if (settledReaderParent !== null) {
    idFilter = { column: 'reader_id', ids: settledReaderParent.map((u) => u.id) };
  } else if (settledReaderChild !== null) {
    idFilter = { column: 'reader_id', ids: settledReaderChild.map((u) => u.id) };
  } else if (settledBookChild !== null) {
    idFilter = { column: 'book_id', ids: settledBookChild.map((b) => b.id) };
  }

  if (pruneReader) {
    const revWhere = buildAstWhereClause(ctx.params(), ['id', 'rating', 'verified'], 'r', ['verified']);
    const readerWhere = buildAstWhereClause(readerFilterParams, ['id', 'username', 'tier', 'country'], 'u');
    const hasChildFilter = readerWhere.clauses.length > 0;
    const joinType = hasChildFilter ? 'INNER JOIN' : 'LEFT JOIN';

    const baseClauses = [...revWhere.clauses, ...readerWhere.clauses];
    const baseValues = [...revWhere.values, ...readerWhere.values];

    const selectSql = `SELECT r.id as r_id, r.rating as r_rating, r.verified as r_verified,
              r.book_id as r_book_id, r.reader_id as r_reader_id,
              u.id as u_id, u.username as u_username, u.tier as u_tier, u.country as u_country
       FROM reviews r
       ${joinType} readers u ON r.reader_id = u.id`;

    let rows: Record<string, any>[] = [];
    if (idFilter) {
      const uniqueIds = [...new Set(idFilter.ids.filter(Boolean))];
      for (const chunk of chunkArray(uniqueIds)) {
        const placeholders = chunk.map(() => '?').join(', ');
        const allClauses = [`r.${idFilter.column} IN (${placeholders})`, ...baseClauses];
        const part = await db.all(`${selectSql} WHERE ${allClauses.join(' AND ')}`, [...chunk, ...baseValues], {
          isJoin: true,
        });
        rows.push(...part);
      }
    } else {
      const whereSql = baseClauses.length > 0 ? ` WHERE ${baseClauses.join(' AND ')}` : '';
      rows = await db.all(`${selectSql}${whereSql}`, baseValues, { isJoin: true });
    }

    return rows.map((row) => ({
      id: row.r_id,
      rating: row.r_rating,
      verified: Boolean(row.r_verified),
      book: row.r_book_id,
      reader: row.u_id
        ? {
            id: row.u_id,
            username: row.u_username,
            tier: row.u_tier,
            country: row.u_country,
          }
        : null,
    }));
  }

  const rawReviews = await queryTableWithOptionalIds(db, 'review', ctx.params(), idFilter);
  return rawReviews.map(mapRawReview);
}

export interface ReaderExecOpts {
  db: TrackedDatabase;
  ctx: ResolverContext;
  settledReviewParent: any[] | null;
  settledReviewsChild: any[] | null;
  pruneReviews: boolean;
  reviewFilterParams?: Record<string, ASTValue>;
}

export async function execReaderResolver(opts: ReaderExecOpts): Promise<any[]> {
  const { db, ctx, settledReviewParent, settledReviewsChild, pruneReviews, reviewFilterParams } = opts;

  let idFilter: { column: string; ids: string[] } | undefined;
  if (settledReviewParent !== null) {
    idFilter = {
      column: 'id',
      ids: settledReviewParent.map((r) => unwrapId(r.reader)).filter((x): x is string => Boolean(x)),
    };
  } else if (settledReviewsChild !== null) {
    idFilter = {
      column: 'id',
      ids: settledReviewsChild.map((r) => unwrapId(r.reader)).filter((x): x is string => Boolean(x)),
    };
  }

  if (pruneReviews) {
    const readerWhere = buildAstWhereClause(ctx.params(), ['id', 'username', 'tier', 'country'], 'u');
    const revWhere = buildAstWhereClause(reviewFilterParams, ['id', 'rating', 'verified'], 'r', ['verified']);
    const hasChildFilter = revWhere.clauses.length > 0;
    const joinType = hasChildFilter ? 'INNER JOIN' : 'LEFT JOIN';

    const baseClauses = [...readerWhere.clauses, ...revWhere.clauses];
    const baseValues = [...readerWhere.values, ...revWhere.values];

    const selectSql = `SELECT u.id as u_id, u.username as u_username, u.tier as u_tier, u.country as u_country,
              r.id as r_id, r.rating as r_rating, r.verified as r_verified,
              r.book_id as r_book_id, r.reader_id as r_reader_id
       FROM readers u
       ${joinType} reviews r ON r.reader_id = u.id`;

    let rows: Record<string, any>[] = [];
    if (idFilter) {
      const uniqueIds = [...new Set(idFilter.ids.filter(Boolean))];
      for (const chunk of chunkArray(uniqueIds)) {
        const placeholders = chunk.map(() => '?').join(', ');
        const allClauses = [`u.${idFilter.column} IN (${placeholders})`, ...baseClauses];
        const part = await db.all(`${selectSql} WHERE ${allClauses.join(' AND ')}`, [...chunk, ...baseValues], {
          isJoin: true,
        });
        rows.push(...part);
      }
    } else {
      const whereSql = baseClauses.length > 0 ? ` WHERE ${baseClauses.join(' AND ')}` : '';
      rows = await db.all(`${selectSql}${whereSql}`, baseValues, { isJoin: true });
    }

    const readerMap = new Map<string, any>();
    for (const row of rows) {
      let reader = readerMap.get(row.u_id);
      if (!reader) {
        reader = {
          id: row.u_id,
          username: row.u_username,
          tier: row.u_tier,
          country: row.u_country,
          reviews: [],
        };
        readerMap.set(row.u_id, reader);
      }
      if (row.r_id) {
        reader.reviews.push({
          id: row.r_id,
          rating: row.r_rating,
          verified: Boolean(row.r_verified),
          book: row.r_book_id,
          reader: row.r_reader_id,
        });
      }
    }
    return [...readerMap.values()];
  }

  const needReviewsFk = ctx.hasChild('reviews') && settledReviewsChild === null;
  const rawReaders = await queryTableWithOptionalIds(
    db,
    'reader',
    ctx.params(),
    idFilter,
    needReviewsFk ? { childTable: 'reviews', fkColumn: 'reader_id' } : undefined
  );
  if (settledReviewsChild !== null) {
    const revByReader = new Map<string, string[]>();
    for (const r of settledReviewsChild) {
      const rid = unwrapId(r.reader);
      if (!rid) continue;
      let list = revByReader.get(rid);
      if (!list) {
        list = [];
        revByReader.set(rid, list);
      }
      list.push(r.id);
    }
    return rawReaders.map((u) => mapRawReader(u, revByReader.get(u.id) ?? []));
  }

  return rawReaders.map((u) => mapRawReader(u, needReviewsFk ? parseChildFkIds(u) : []));
}
