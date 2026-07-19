import type { SchemaConfigMap } from '../src/types/index.js';

export const schema: SchemaConfigMap = {
  author: {
    author_id: 'ID',
    name: 'string',
    age: 'number',
    best_selling: 'book',
  },
  book: {
    book_id: 'ID',
    name: 'string',
    sales: 'number',
    pub_date: 'string',
    metrics: {
      pages: 'number?',
      print_run: 'number',
    },
    author: 'author',
    co_authors: ['author'],
    genre: 'string',
  },
};
