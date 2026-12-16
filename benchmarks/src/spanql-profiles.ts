import type { ResolverContext } from '../../packages/core/dist/src/index.js';
import type { TrackedDatabase } from './db.js';
import {
  execAuthorResolver,
  execBookResolver,
  execPublisherResolver,
  execReaderResolver,
  execReviewResolver,
  getSettledRecords,
} from './resolver-impl.js';

export type SpanQLProfileName =
  | 'heavy_res_heavy_prune'
  | 'heavy_res_light_prune'
  | 'light_res_heavy_prune'
  | 'light_res_light_prune';

export const SPANQL_PROFILES: readonly SpanQLProfileName[] = [
  'heavy_res_heavy_prune',
  'heavy_res_light_prune',
  'light_res_heavy_prune',
  'light_res_light_prune',
];

export type ResolverMap = Record<string, (ctx: ResolverContext) => Promise<any[]>>;

/**
 * Creates a SpanQL resolver map for a given linking/pruning profile.
 *
 * IMPORTANT: Each resolver function explicitly keeps literal calls of the form
 * `ctx.child('...').results()`, `ctx.parent('...').results()`, and
 * `const { ... } = ctx.child('...').params()` directly in the function body so
 * SpanQL's RegexAnalysisStrategy hydrates the exact ResultEdges and PruneEdges
 * intended for each profile.
 */
export function createSpanQLResolvers(db: TrackedDatabase, profile: SpanQLProfileName): ResolverMap {
  if (profile === 'heavy_res_heavy_prune') {
    return {
      publisher: async (ctx: ResolverContext) => {
        let settledAuthors: any[] | null = null;
        let pruneAuthors = false;
        let authorFilterParams: any;

        if (ctx.hasChild('authors')) {
          const { country, rating } = ctx.child('authors').params();
          authorFilterParams = { country, rating };
          if (ctx.child('authors').status === 'PRUNED') {
            pruneAuthors = true;
          } else if (ctx.child('authors').status === 'SETTLED') {
            settledAuthors = ctx.child('authors').results();
          }
        }
        return execPublisherResolver({ db, ctx, settledAuthors, pruneAuthors, authorFilterParams });
      },

      author: async (ctx: ResolverContext) => {
        let settledPublishersParent: any[] | null = null;
        let settledPublishersChild: any[] | null = null;
        let settledBestSelling: any[] | null = null;
        let pruneBestSelling = false;
        let bestSellingFilterParams: any;

        if (ctx.activePath === 'publisher.authors') {
          settledPublishersParent =
            ctx.parent('publisher.authors').status === 'SETTLED'
              ? ctx.parent('publisher.authors').results()
              : getSettledRecords(ctx.parent('publisher.authors'));
        }
        if (ctx.hasChild('publisher') && ctx.child('publisher').status === 'SETTLED') {
          settledPublishersChild = ctx.child('publisher').results();
        }
        if (ctx.hasChild('best_selling')) {
          const { genre, sales, price } = ctx.child('best_selling').params();
          bestSellingFilterParams = { genre, sales, price };
          if (ctx.child('best_selling').status === 'PRUNED') {
            pruneBestSelling = true;
          } else if (ctx.child('best_selling').status === 'SETTLED') {
            settledBestSelling = ctx.child('best_selling').results();
          }
        }
        return execAuthorResolver({
          db,
          ctx,
          settledPublishersParent,
          settledPublishersChild,
          settledBestSelling,
          pruneBestSelling,
          bestSellingFilterParams,
        });
      },

      book: async (ctx: ResolverContext) => {
        let settledAuthorParent: any[] | null = null;
        let settledAuthorChild: any[] | null = null;
        let settledReviews: any[] | null = null;
        let pruneReviews = false;
        let reviewFilterParams: any;

        if (ctx.activePath === 'author.best_selling') {
          settledAuthorParent =
            ctx.parent('author.best_selling').status === 'SETTLED'
              ? ctx.parent('author.best_selling').results()
              : getSettledRecords(ctx.parent('author.best_selling'));
        }
        if (ctx.hasChild('author') && ctx.child('author').status === 'SETTLED') {
          settledAuthorChild = ctx.child('author').results();
        }
        if (ctx.hasChild('reviews')) {
          const { rating, verified } = ctx.child('reviews').params();
          reviewFilterParams = { rating, verified };
          if (ctx.child('reviews').status === 'PRUNED') {
            pruneReviews = true;
          } else if (ctx.child('reviews').status === 'SETTLED') {
            settledReviews = ctx.child('reviews').results();
          }
        }
        return execBookResolver({
          db,
          ctx,
          settledAuthorParent,
          settledAuthorChild,
          settledReviews,
          pruneReviews,
          reviewFilterParams,
        });
      },

      review: async (ctx: ResolverContext) => {
        let settledBookParent: any[] | null = null;
        let settledReaderParent: any[] | null = null;
        let settledBookChild: any[] | null = null;
        let settledReaderChild: any[] | null = null;
        let pruneReader = false;
        let readerFilterParams: any;

        if (ctx.activePath === 'book.reviews') {
          settledBookParent =
            ctx.parent('book.reviews').status === 'SETTLED'
              ? ctx.parent('book.reviews').results()
              : getSettledRecords(ctx.parent('book.reviews'));
        }
        if (ctx.activePath === 'reader.reviews') {
          settledReaderParent =
            ctx.parent('reader.reviews').status === 'SETTLED'
              ? ctx.parent('reader.reviews').results()
              : getSettledRecords(ctx.parent('reader.reviews'));
        }
        if (ctx.hasChild('book') && ctx.child('book').status === 'SETTLED') {
          settledBookChild = ctx.child('book').results();
        }
        if (ctx.hasChild('reader')) {
          const { tier, country } = ctx.child('reader').params();
          readerFilterParams = { tier, country };
          if (ctx.child('reader').status === 'PRUNED') {
            pruneReader = true;
          } else if (ctx.child('reader').status === 'SETTLED') {
            settledReaderChild = ctx.child('reader').results();
          }
        }
        return execReviewResolver({
          db,
          ctx,
          settledBookParent,
          settledReaderParent,
          settledBookChild,
          settledReaderChild,
          pruneReader,
          readerFilterParams,
        });
      },

      reader: async (ctx: ResolverContext) => {
        let settledReviewParent: any[] | null = null;
        let settledReviewsChild: any[] | null = null;
        let pruneReviews = false;
        let reviewFilterParams: any;

        if (ctx.activePath === 'review.reader') {
          settledReviewParent =
            ctx.parent('review.reader').status === 'SETTLED'
              ? ctx.parent('review.reader').results()
              : getSettledRecords(ctx.parent('review.reader'));
        }
        if (ctx.hasChild('reviews')) {
          const { rating, verified } = ctx.child('reviews').params();
          reviewFilterParams = { rating, verified };
          if (ctx.child('reviews').status === 'PRUNED') {
            pruneReviews = true;
          } else if (ctx.child('reviews').status === 'SETTLED') {
            settledReviewsChild = ctx.child('reviews').results();
          }
        }
        return execReaderResolver({
          db,
          ctx,
          settledReviewParent,
          settledReviewsChild,
          pruneReviews,
          reviewFilterParams,
        });
      },
    };
  }

  if (profile === 'heavy_res_light_prune') {
    return {
      publisher: async (ctx: ResolverContext) => {
        let settledAuthors: any[] | null = null;
        if (ctx.hasChild('authors') && ctx.child('authors').status === 'SETTLED') {
          settledAuthors = ctx.child('authors').results();
        }
        return execPublisherResolver({ db, ctx, settledAuthors, pruneAuthors: false });
      },

      author: async (ctx: ResolverContext) => {
        let settledPublishersParent: any[] | null = null;
        let settledPublishersChild: any[] | null = null;
        let settledBestSelling: any[] | null = null;
        let pruneBestSelling = false;
        let bestSellingFilterParams: any;

        if (ctx.activePath === 'publisher.authors') {
          settledPublishersParent =
            ctx.parent('publisher.authors').status === 'SETTLED'
              ? ctx.parent('publisher.authors').results()
              : getSettledRecords(ctx.parent('publisher.authors'));
        }
        if (ctx.hasChild('publisher') && ctx.child('publisher').status === 'SETTLED') {
          settledPublishersChild = ctx.child('publisher').results();
        }
        if (ctx.hasChild('best_selling')) {
          const { genre, sales, price } = ctx.child('best_selling').params();
          bestSellingFilterParams = { genre, sales, price };
          if (ctx.child('best_selling').status === 'PRUNED') {
            pruneBestSelling = true;
          } else if (ctx.child('best_selling').status === 'SETTLED') {
            settledBestSelling = ctx.child('best_selling').results();
          }
        }
        return execAuthorResolver({
          db,
          ctx,
          settledPublishersParent,
          settledPublishersChild,
          settledBestSelling,
          pruneBestSelling,
          bestSellingFilterParams,
        });
      },

      book: async (ctx: ResolverContext) => {
        let settledAuthorParent: any[] | null = null;
        let settledAuthorChild: any[] | null = null;
        let settledReviews: any[] | null = null;

        if (ctx.activePath === 'author.best_selling') {
          settledAuthorParent =
            ctx.parent('author.best_selling').status === 'SETTLED'
              ? ctx.parent('author.best_selling').results()
              : getSettledRecords(ctx.parent('author.best_selling'));
        }
        if (ctx.hasChild('author') && ctx.child('author').status === 'SETTLED') {
          settledAuthorChild = ctx.child('author').results();
        }
        if (ctx.hasChild('reviews') && ctx.child('reviews').status === 'SETTLED') {
          settledReviews = ctx.child('reviews').results();
        }
        return execBookResolver({
          db,
          ctx,
          settledAuthorParent,
          settledAuthorChild,
          settledReviews,
          pruneReviews: false,
        });
      },

      review: async (ctx: ResolverContext) => {
        let settledBookParent: any[] | null = null;
        let settledReaderParent: any[] | null = null;
        let settledBookChild: any[] | null = null;
        let settledReaderChild: any[] | null = null;

        if (ctx.activePath === 'book.reviews') {
          settledBookParent =
            ctx.parent('book.reviews').status === 'SETTLED'
              ? ctx.parent('book.reviews').results()
              : getSettledRecords(ctx.parent('book.reviews'));
        }
        if (ctx.activePath === 'reader.reviews') {
          settledReaderParent =
            ctx.parent('reader.reviews').status === 'SETTLED'
              ? ctx.parent('reader.reviews').results()
              : getSettledRecords(ctx.parent('reader.reviews'));
        }
        if (ctx.hasChild('book') && ctx.child('book').status === 'SETTLED') {
          settledBookChild = ctx.child('book').results();
        }
        if (ctx.hasChild('reader') && ctx.child('reader').status === 'SETTLED') {
          settledReaderChild = ctx.child('reader').results();
        }
        return execReviewResolver({
          db,
          ctx,
          settledBookParent,
          settledReaderParent,
          settledBookChild,
          settledReaderChild,
          pruneReader: false,
        });
      },

      reader: async (ctx: ResolverContext) => {
        let settledReviewParent: any[] | null = null;
        let settledReviewsChild: any[] | null = null;

        if (ctx.activePath === 'review.reader') {
          settledReviewParent =
            ctx.parent('review.reader').status === 'SETTLED'
              ? ctx.parent('review.reader').results()
              : getSettledRecords(ctx.parent('review.reader'));
        }
        if (ctx.hasChild('reviews') && ctx.child('reviews').status === 'SETTLED') {
          settledReviewsChild = ctx.child('reviews').results();
        }
        return execReaderResolver({
          db,
          ctx,
          settledReviewParent,
          settledReviewsChild,
          pruneReviews: false,
        });
      },
    };
  }

  if (profile === 'light_res_heavy_prune') {
    return {
      publisher: async (ctx: ResolverContext) => {
        let pruneAuthors = false;
        let authorFilterParams: any;
        if (ctx.hasChild('authors')) {
          const { country, rating } = ctx.child('authors').params();
          authorFilterParams = { country, rating };
          if (ctx.child('authors').status === 'PRUNED') {
            pruneAuthors = true;
          }
        }
        return execPublisherResolver({ db, ctx, settledAuthors: null, pruneAuthors, authorFilterParams });
      },

      author: async (ctx: ResolverContext) => {
        let settledPublishersParent: any[] | null = null;
        let pruneBestSelling = false;
        let bestSellingFilterParams: any;

        if (ctx.activePath === 'publisher.authors') {
          settledPublishersParent =
            ctx.parent('publisher.authors').status === 'SETTLED'
              ? ctx.parent('publisher.authors').results()
              : getSettledRecords(ctx.parent('publisher.authors'));
        }
        if (ctx.hasChild('best_selling')) {
          const { genre, sales, price } = ctx.child('best_selling').params();
          bestSellingFilterParams = { genre, sales, price };
          if (ctx.child('best_selling').status === 'PRUNED') {
            pruneBestSelling = true;
          }
        }
        return execAuthorResolver({
          db,
          ctx,
          settledPublishersParent,
          settledPublishersChild: null,
          settledBestSelling: null,
          pruneBestSelling,
          bestSellingFilterParams,
        });
      },

      book: async (ctx: ResolverContext) => {
        let pruneReviews = false;
        let reviewFilterParams: any;
        if (ctx.hasChild('reviews')) {
          const { rating, verified } = ctx.child('reviews').params();
          reviewFilterParams = { rating, verified };
          if (ctx.child('reviews').status === 'PRUNED') {
            pruneReviews = true;
          }
        }
        return execBookResolver({
          db,
          ctx,
          settledAuthorParent: null,
          settledAuthorChild: null,
          settledReviews: null,
          pruneReviews,
          reviewFilterParams,
        });
      },

      review: async (ctx: ResolverContext) => {
        let settledBookParent: any[] | null = null;
        let pruneReader = false;
        let readerFilterParams: any;

        if (ctx.activePath === 'book.reviews') {
          settledBookParent =
            ctx.parent('book.reviews').status === 'SETTLED'
              ? ctx.parent('book.reviews').results()
              : getSettledRecords(ctx.parent('book.reviews'));
        }
        if (ctx.hasChild('reader')) {
          const { tier, country } = ctx.child('reader').params();
          readerFilterParams = { tier, country };
          if (ctx.child('reader').status === 'PRUNED') {
            pruneReader = true;
          }
        }
        return execReviewResolver({
          db,
          ctx,
          settledBookParent,
          settledReaderParent: null,
          settledBookChild: null,
          settledReaderChild: null,
          pruneReader,
          readerFilterParams,
        });
      },

      reader: async (ctx: ResolverContext) => {
        let pruneReviews = false;
        let reviewFilterParams: any;
        if (ctx.hasChild('reviews')) {
          const { rating, verified } = ctx.child('reviews').params();
          reviewFilterParams = { rating, verified };
          if (ctx.child('reviews').status === 'PRUNED') {
            pruneReviews = true;
          }
        }
        return execReaderResolver({
          db,
          ctx,
          settledReviewParent: null,
          settledReviewsChild: null,
          pruneReviews,
          reviewFilterParams,
        });
      },
    };
  }

  // light_res_light_prune: minimal unidirectional result edge + single prune edge
  return {
    publisher: async (ctx: ResolverContext) => {
      return execPublisherResolver({ db, ctx, settledAuthors: null, pruneAuthors: false });
    },

    author: async (ctx: ResolverContext) => {
      let pruneBestSelling = false;
      let bestSellingFilterParams: any;
      if (ctx.hasChild('best_selling')) {
        const { genre, sales, price } = ctx.child('best_selling').params();
        bestSellingFilterParams = { genre, sales, price };
        if (ctx.child('best_selling').status === 'PRUNED') {
          pruneBestSelling = true;
        }
      }
      return execAuthorResolver({
        db,
        ctx,
        settledPublishersParent: null,
        settledPublishersChild: null,
        settledBestSelling: null,
        pruneBestSelling,
        bestSellingFilterParams,
      });
    },

    book: async (ctx: ResolverContext) => {
      let settledAuthorParent: any[] | null = null;
      if (ctx.activePath === 'author.best_selling') {
        settledAuthorParent =
          ctx.parent('author.best_selling').status === 'SETTLED'
            ? ctx.parent('author.best_selling').results()
            : getSettledRecords(ctx.parent('author.best_selling'));
      }
      return execBookResolver({
        db,
        ctx,
        settledAuthorParent,
        settledAuthorChild: null,
        settledReviews: null,
        pruneReviews: false,
      });
    },

    review: async (ctx: ResolverContext) => {
      return execReviewResolver({
        db,
        ctx,
        settledBookParent: null,
        settledReaderParent: null,
        settledBookChild: null,
        settledReaderChild: null,
        pruneReader: false,
      });
    },

    reader: async (ctx: ResolverContext) => {
      return execReaderResolver({
        db,
        ctx,
        settledReviewParent: null,
        settledReviewsChild: null,
        pruneReviews: false,
      });
    },
  };
}
