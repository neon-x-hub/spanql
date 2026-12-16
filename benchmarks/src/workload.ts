import type { DatabaseSync } from 'node:sqlite';

export interface BenchmarkQuery {
  id: string;
  category: string;
  depth: number;
  rootEntity: 'publisher' | 'author' | 'book' | 'review' | 'reader';
  exactParityExpected: boolean;
  spanql: string;
  graphql: string;
}

export function createWorkload(db: DatabaseSync): BenchmarkQuery[] {
  // Look up an actual best-selling book owned by an author so Q7 always hits real data
  const sampleBook = db
    .prepare(
      `SELECT b.title as title
       FROM authors a
       JOIN books b ON a.best_selling_id = b.id
       WHERE a.country = 'FR'
       LIMIT 1`
    )
    .get() as { title: string } | undefined;

  const targetTitle = sampleBook?.title ?? 'Book_Title_1';

  return [
    {
      id: 'Q1_pub_deep_4',
      category: 'deep_root_selective',
      depth: 4,
      rootEntity: 'publisher',
      exactParityExpected: true,
      spanql: `
publisher:
  id
  name
  tier: "mid"
  authors:
    id
    name
    best_selling:
      id
      title
      sales
      reviews:
        id
        rating
        verified
`.trim(),
      graphql: `{
  publisher(tier: "mid") {
    id
    name
    tier
    authors {
      id
      name
      best_selling {
        id
        title
        sales
        reviews {
          id
          rating
          verified
        }
      }
    }
  }
}`,
    },

    {
      id: 'Q2_author_branch_3',
      category: 'branching_root_selective',
      depth: 3,
      rootEntity: 'author',
      exactParityExpected: true,
      spanql: `
author:
  id
  name
  country: "JP"
  publisher:
    id
    name
    country
  best_selling:
    id
    title
    genre
    reviews:
      id
      rating
      verified
`.trim(),
      graphql: `{
  author(country: "JP") {
    id
    name
    country
    publisher {
      id
      name
      country
    }
    best_selling {
      id
      title
      genre
      reviews {
        id
        rating
        verified
      }
    }
  }
}`,
    },

    {
      id: 'Q3_author_rare_book',
      category: 'child_selective_cbo_flip',
      depth: 2,
      rootEntity: 'author',
      exactParityExpected: false,
      spanql: `
author:
  id
  name
  country
  best_selling:
    id
    title
    genre: "rare"
    sales: gt(1000000)
`.trim(),
      graphql: `{
  author {
    id
    name
    country
    best_selling(genre: "rare", salesGte: 1000001) {
      id
      title
      genre
      sales
    }
  }
}`,
    },

    {
      id: 'Q4_pub_selective_author',
      category: 'child_selective_3hop',
      depth: 3,
      rootEntity: 'publisher',
      exactParityExpected: false,
      spanql: `
publisher:
  id
  name
  authors:
    id
    name
    country: "JP"
    rating: gte(4.2)
    best_selling:
      id
      title
      sales
`.trim(),
      graphql: `{
  publisher {
    id
    name
    authors(country: "JP", ratingGte: 4.2) {
      id
      name
      country
      rating
      best_selling {
        id
        title
        sales
      }
    }
  }
}`,
    },

    {
      id: 'Q5_book_rare_fanout',
      category: 'multi_branch_fanout',
      depth: 3,
      rootEntity: 'book',
      exactParityExpected: true,
      spanql: `
book:
  id
  title
  genre: "rare"
  sales
  author:
    id
    name
    country
  reviews:
    id
    rating
    reader:
      id
      username
      tier
`.trim(),
      graphql: `{
  book(genre: "rare") {
    id
    title
    genre
    sales
    author {
      id
      name
      country
    }
    reviews {
      id
      rating
      reader {
        id
        username
        tier
      }
    }
  }
}`,
    },

    {
      id: 'Q6_reader_vip_deep_4',
      category: 'reverse_root_4hop',
      depth: 4,
      rootEntity: 'reader',
      exactParityExpected: true,
      spanql: `
reader:
  id
  username
  tier: "vip"
  reviews:
    id
    rating
    book:
      id
      title
      genre
      author:
        id
        name
`.trim(),
      graphql: `{
  reader(tier: "vip") {
    id
    username
    tier
    reviews {
      id
      rating
      book {
        id
        title
        genre
        author {
          id
          name
        }
      }
    }
  }
}`,
    },

    {
      id: 'Q7_author_unprunable_title',
      category: 'unprunable_cbo_inversion',
      depth: 2,
      rootEntity: 'author',
      exactParityExpected: false,
      spanql: `
author:
  id
  name
  country: "FR"
  best_selling:
    id
    title: "${targetTitle}"
    sales
`.trim(),
      graphql: `{
  author(country: "FR") {
    id
    name
    country
    best_selling(title: "${targetTitle}") {
      id
      title
      sales
    }
  }
}`,
    },

    {
      id: 'Q8_book_sales_mod_reviews',
      category: 'histogram_and_modifier',
      depth: 3,
      rootEntity: 'book',
      exactParityExpected: false,
      spanql: `
book:
  id
  title
  sales: gt(10000000)
  reviews:
    id
    rating: 5
    _limit: 5
    reader:
      id
      username
`.trim(),
      graphql: `{
  book(salesGte: 10000001) {
    id
    title
    sales
    reviews(ratingGte: 5, limit: 5) {
      id
      rating
      reader {
        id
        username
      }
    }
  }
}`,
    },

    {
      id: 'Q9_pub_wide_projection',
      category: 'wide_projection_wire',
      depth: 3,
      rootEntity: 'publisher',
      exactParityExpected: true,
      spanql: `
publisher:
  id
  name
  country: "JP"
  tier
  authors:
    id
    name
    country
    rating
    best_selling:
      id
      title
      genre
      sales
      price
`.trim(),
      graphql: `{
  publisher(country: "JP") {
    id
    name
    country
    tier
    authors {
      id
      name
      country
      rating
      best_selling {
        id
        title
        genre
        sales
        price
      }
    }
  }
}`,
    },

    {
      id: 'Q10_book_mixed_branches',
      category: 'multi_predicate_diamond',
      depth: 3,
      rootEntity: 'book',
      exactParityExpected: false,
      spanql: `
book:
  id
  title
  genre: "sci-fi"
  price: lte(15)
  author:
    id
    name
    publisher:
      id
      name
      tier
  reviews:
    id
    rating
    verified: true
    reader:
      id
      tier: "vip"
      country
`.trim(),
      graphql: `{
  book(genre: "sci-fi", priceLte: 15) {
    id
    title
    genre
    price
    author {
      id
      name
      publisher {
        id
        name
        tier
      }
    }
    reviews(verified: true) {
      id
      rating
      verified
      reader(tier: "vip") {
        id
        tier
        country
      }
    }
  }
}`,
    },
  ];
}
