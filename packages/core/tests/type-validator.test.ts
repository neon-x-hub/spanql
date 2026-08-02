import type { SchemaGraph, SchemaNode } from '@spanql/ql-lib';
import { TypeValidator } from '../src/index.js';

describe('TypeValidator Pipeline', () => {
  let mockSchemaGraph: SchemaGraph;

  beforeEach(() => {
    const authorNode: SchemaNode = {
      name: 'author',
      attributes: [
        { attr_name: 'name', type: 'string' },
        { attr_name: 'age', type: 'number?' },
        { attr_name: 'custom_score', type: 'int_lg_25' },
        { attr_name: 'best_selling', type: 'book' },
        { attr_name: 'co_authors', type: '[author]' },
      ],
      private_key: 'id',
      edges: { data: [], result: [], prune: [] },
    };

    const bookNode: SchemaNode = {
      name: 'book',
      attributes: [
        { attr_name: 'title', type: 'string' },
        { attr_name: 'rating', type: 'number' },
      ],
      private_key: 'id',
      edges: { data: [], result: [], prune: [] },
    };

    mockSchemaGraph = new Map([
      ['author', authorNode],
      ['book', bookNode],
    ]);
  });

  describe('Registry Initialization Verification', () => {
    it('throws an error during constructor if custom schema type is missing from registry', () => {
      expect(() => new TypeValidator(mockSchemaGraph)).toThrow(
        /Unknown type "int_lg_25" for attribute "author.custom_score" not found in validator registry/
      );
    });

    it('succeeds initialization if missing custom type is provided in registry override', () => {
      const customValidators = {
        int_lg_25: (val: any) => typeof val === 'number' && val >= 25,
      };

      expect(() => new TypeValidator(mockSchemaGraph, customValidators)).not.toThrow();
    });
  });

  describe('Validation Engine Rules', () => {
    let validator: TypeValidator;

    beforeEach(() => {
      const customValidators = {
        int_lg_25: (val: any) => typeof val === 'number' && val >= 25,
      };
      validator = new TypeValidator(mockSchemaGraph, customValidators);
    });

    it('successfully validates valid primitive types', () => {
      const record = {
        name: 'John Doe',
        age: 30,
        custom_score: 50,
        best_selling: 'book-123',
        co_authors: ['author-2', 'author-3'],
      };

      expect(() => validator.validate('author', [record])).not.toThrow();
    });

    it('throws error when primitive type validation fails', () => {
      const record = {
        name: 'John Doe',
        age: 30,
        custom_score: 10, // Invalid: custom_score must be >= 25
        best_selling: 'book-123',
        co_authors: [],
      };

      expect(() => validator.validate('author', [record])).toThrow(
        /Type validation failed on "author.custom_score": Expected type "int_lg_25"/
      );
    });

    it('handles nullable optional type suffix properly', () => {
      // age is 'number?' (nullable) -> undefined/null should pass.
      // name is 'string' (non-nullable) -> null should fail.
      const recordValid = {
        name: 'John',
        age: null,
        custom_score: 30,
        best_selling: 'b-1',
        co_authors: [],
      };
      expect(() => validator.validate('author', [recordValid])).not.toThrow();

      const recordInvalid = {
        name: null,
        age: 20,
        custom_score: 30,
        best_selling: 'b-1',
        co_authors: [],
      };
      expect(() => validator.validate('author', [recordInvalid])).toThrow(
        /Type validation failed on "author.name": Expected non-nullable "string"/
      );
    });

    it('performs selective validation targeting specific attributes', () => {
      const record = {
        name: 123, // Invalid type (should be string)
        age: 30,
        custom_score: 40,
        best_selling: 'b-1',
        co_authors: [],
      };

      // If we only validate 'age' and 'custom_score', the invalid 'name' field is skipped!
      expect(() =>
        validator.validate('author', [record], ['age', 'custom_score'])
      ).not.toThrow();

      // If we validate 'name', it throws.
      expect(() =>
        validator.validate('author', [record], ['name'])
      ).toThrow(/Expected type "string"/);
    });

    it('validates relationship fields as IDs/arrays of IDs by default', () => {
      const recordWithBadFK = {
        name: 'John',
        age: 30,
        custom_score: 40,
        best_selling: { id: 'book-1' }, // Invalid: expected primitive ID string/number
        co_authors: [],
      };

      expect(() => validator.validate('author', [recordWithBadFK])).toThrow(
        /Expected ID, but got "object"/
      );

      const recordWithBadArrayFK = {
        name: 'John',
        age: 30,
        custom_score: 40,
        best_selling: 'b-1',
        co_authors: 'author-2', // Invalid: expected array
      };

      expect(() => validator.validate('author', [recordWithBadArrayFK])).toThrow(
        /Expected array of IDs/
      );
    });

    it('performs recursive validation when relationship field contains pruned nested payloads', () => {
      const recordWithNested = {
        name: 'John',
        age: 30,
        custom_score: 40,
        best_selling: {
          title: 'Dune',
          rating: 4.8,
        },
        co_authors: [],
      };

      // When we declare 'best_selling' relation maps to 'book' nested validation:
      expect(() =>
        validator.validate('author', [recordWithNested], undefined, {
          best_selling: 'book',
        })
      ).not.toThrow();

      // Invalid nested structure (rating is string instead of number)
      const recordWithBadNested = {
        name: 'John',
        age: 30,
        custom_score: 40,
        best_selling: {
          title: 'Dune',
          rating: 'awesome', // Invalid
        },
        co_authors: [],
      };

      expect(() =>
        validator.validate('author', [recordWithBadNested], undefined, {
          best_selling: 'book',
        })
      ).toThrow(/Type validation failed on "book.rating": Expected type "number"/);
    });
  });
});
