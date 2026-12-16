import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { SchemaConfigMap } from '@spanql/ql-lib';

const __dirname = dirname(fileURLToPath(import.meta.url));
export const SCHEMA_YAML_PATH = join(__dirname, '..', 'schema.spql.yml');

export const SCHEMA_CONFIG: SchemaConfigMap = {
  publisher: {
    id: 'ID',
    name: 'string',
    country: 'string',
    tier: 'string',
    authors: ['author'],
  },
  author: {
    id: 'ID',
    name: 'string',
    country: 'string',
    rating: 'number',
    publisher: 'publisher',
    best_selling: 'book',
  },
  book: {
    id: 'ID',
    title: 'string',
    genre: 'string',
    sales: 'number',
    price: 'number',
    author: 'author',
    reviews: ['review'],
  },
  review: {
    id: 'ID',
    rating: 'number',
    verified: 'boolean',
    book: 'book',
    reader: 'reader',
  },
  reader: {
    id: 'ID',
    username: 'string',
    tier: 'string',
    country: 'string',
    reviews: ['review'],
  },
};

export const GRAPHQL_SDL = /* GraphQL */ `
  type Publisher {
    id: ID!
    name: String!
    country: String!
    tier: String!
    authors(country: String, ratingGte: Float, limit: Int, offset: Int): [Author!]!
  }

  type Author {
    id: ID!
    name: String!
    country: String!
    rating: Float!
    publisher: Publisher
    best_selling(title: String, genre: String, salesGte: Int, priceLte: Float): Book
  }

  type Book {
    id: ID!
    title: String!
    genre: String!
    sales: Int!
    price: Float!
    author: Author
    reviews(ratingGte: Int, verified: Boolean, limit: Int, offset: Int): [Review!]!
  }

  type Review {
    id: ID!
    rating: Int!
    verified: Boolean!
    book: Book
    reader(country: String, tier: String): Reader
  }

  type Reader {
    id: ID!
    username: String!
    tier: String!
    country: String!
    reviews(ratingGte: Int, verified: Boolean, limit: Int, offset: Int): [Review!]!
  }

  type Query {
    publisher(country: String, tier: String, limit: Int, offset: Int): [Publisher!]!
    author(country: String, ratingGte: Float, limit: Int, offset: Int): [Author!]!
    book(genre: String, salesGte: Int, priceLte: Float, title: String, limit: Int, offset: Int): [Book!]!
    review(ratingGte: Int, verified: Boolean, limit: Int, offset: Int): [Review!]!
    reader(country: String, tier: String, limit: Int, offset: Int): [Reader!]!
  }
`;
