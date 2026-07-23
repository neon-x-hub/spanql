import { GNSRegistry, SchemaGraph, SchemaNode } from '@spanql/ql-lib';
import { encodeParameterMap, encodeTopology } from '@spanql/ql-lib';
import { GatewayQueryDecoder } from '../src/index.js';

const SCHEMA_CONFIG = {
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
    author: 'author',
    genre: 'string',
  },
};

describe('GatewayQueryDecoder', () => {
  let gns: GNSRegistry;
  let mockSchemaGraph: SchemaGraph;
  let decoder: GatewayQueryDecoder;

  beforeAll(() => {
    gns = new GNSRegistry(SCHEMA_CONFIG, {
      rootContextIds: { author: 1, book: 2 },
    });

    const authorNode: SchemaNode = {
      name: 'author',
      attributes: [
        { attr_name: 'author_id', type: 'ID' },
        { attr_name: 'name', type: 'string' },
        { attr_name: 'age', type: 'number' },
        { attr_name: 'best_selling', type: 'book' },
      ],
      private_key: 'author_id',
      edges: {
        data: [
          {
            to: 'book',
            bound: [{ attr: 'best_selling', type: 'HAS_ONE' }],
          },
        ],
        result: [],
        prune: [],
      },
    };

    const bookNode: SchemaNode = {
      name: 'book',
      attributes: [
        { attr_name: 'book_id', type: 'ID' },
        { attr_name: 'name', type: 'string' },
        { attr_name: 'sales', type: 'number' },
        { attr_name: 'pub_date', type: 'string' },
        { attr_name: 'author', type: 'author' },
        { attr_name: 'genre', type: 'string' },
      ],
      private_key: 'book_id',
      edges: {
        data: [
          {
            to: 'author',
            bound: [{ attr: 'author', type: 'HAS_ONE' }],
          },
        ],
        result: [],
        prune: [],
      },
    };

    mockSchemaGraph = new Map([
      ['author', authorNode],
      ['book', bookNode],
    ]);

    decoder = new GatewayQueryDecoder({
      gns,
      schemaGraph: mockSchemaGraph,
    });
  });

  describe('decodeToTree (URL Parameter Decoding)', () => {
    it('successfully decodes valid query parameters into a QueryTree', () => {
      const nameIndex = gns.lookup('author.name', 'author') as number;
      const q = encodeTopology([nameIndex]);
      const p = encodeParameterMap([[nameIndex, 'John']]);

      const tree = decoder.decodeToTree({ r: '1', q, p });

      expect(tree.root).toBe('author');
      expect(tree.selections).toHaveLength(1);
      expect(tree.selections[0].attr).toBe('name');
      expect(tree.selections[0].predicateValue).toBe('John');
    });

    it('throws error when r or q is missing', () => {
      expect(() => decoder.decodeToTree({ q: 'abc' })).toThrow(/Missing required query parameters/);
      expect(() => decoder.decodeToTree({ r: '1' })).toThrow(/Missing required query parameters/);
    });

    it('throws error when r is not a valid integer', () => {
      expect(() => decoder.decodeToTree({ r: 'abc', q: 'xyz' })).toThrow(
        /Query parameter "r" must be a valid integer/
      );
    });
  });

  describe('translateToNodes (Tree to Node Conversion)', () => {
    it('translates a flat QueryTree to a root QueryNode', () => {
      const nameIndex = gns.lookup('author.name', 'author') as number;
      const ageIndex = gns.lookup('author.age', 'author') as number;
      const q = encodeTopology([nameIndex, ageIndex]);
      const p = encodeParameterMap([
        [nameIndex, 'John'],
        [ageIndex, 30],
      ]);

      const tree = decoder.decodeToTree({ r: '1', q, p });
      const rootNode = decoder.translateToNodes(tree);

      expect(rootNode.type).toBe('author');
      expect(rootNode.params).toHaveLength(2);

      const nameParam = rootNode.params.find((p) => p.attr === 'name');
      const ageParam = rootNode.params.find((p) => p.attr === 'age');

      expect(nameParam).toBeDefined();
      expect(nameParam?.value).toEqual({
        set: true,
        value: 'John',
        op: { fn: 'set', params: ['John'] },
      });

      expect(ageParam).toBeDefined();
      expect(ageParam?.value).toEqual({
        set: true,
        value: 30,
        op: { fn: 'set', params: [30] },
      });
    });

    it('resolves nested children entity types using parent data edges', () => {
      // Setup a topology that traverses author -> best_selling (which is a book)
      const nameIndex = gns.lookup('author.name', 'author') as number;
      const bestSellingIndex = gns.lookup('author.best_selling', 'author') as number;
      const bookNameIndex = gns.lookup('author.best_selling.name', 'author') as number;

      const q = encodeTopology([nameIndex, bestSellingIndex, bookNameIndex]);
      const p = encodeParameterMap([
        [nameIndex, 'John'],
        [bookNameIndex, 'Sci-Fi Book'],
      ]);

      const tree = decoder.decodeToTree({ r: '1', q, p });
      const rootNode = decoder.translateToNodes(tree);

      expect(rootNode.type).toBe('author');
      expect(rootNode.parent).toBeNull();
      expect(rootNode.activePath).toBe('author');
      expect(rootNode.children).toHaveLength(1);

      const childNode = rootNode.children![0];
      expect(childNode.type).toBe('book'); // Correctly mapped from 'best_selling' relation targeting 'book'
      expect(childNode.parent).toBe(rootNode);
      expect(childNode.activePath).toBe('author.best_selling');
      expect(childNode.params).toHaveLength(1);
      expect(childNode.params[0].attr).toBe('name');
      expect(childNode.params[0].value.value).toBe('Sci-Fi Book');
    });

    it('parses operator strings into ASTValue operators', () => {
      const salesIndex = gns.lookup('book.sales', 'book') as number;
      const q = encodeTopology([salesIndex]);

      // 1. Test gt operator
      const p1 = encodeParameterMap([[salesIndex, 'gt(50)']]);
      const tree1 = decoder.decodeToTree({ r: '2', q, p: p1 });
      const node1 = decoder.translateToNodes(tree1);
      expect(node1.params[0].value).toEqual({
        set: true,
        value: 50,
        op: { fn: 'gt', params: [50] },
      });

      // 2. Test rng operator
      const p2 = encodeParameterMap([[salesIndex, 'rng(10, 20)']]);
      const tree2 = decoder.decodeToTree({ r: '2', q, p: p2 });
      const node2 = decoder.translateToNodes(tree2);
      expect(node2.params[0].value).toEqual({
        set: true,
        value: [10, 20],
        op: { fn: 'rng', params: [10, 20] },
      });

      // 3. Test string parameters in operator
      const genreIndex = gns.lookup('book.genre', 'book') as number;
      const qGenre = encodeTopology([genreIndex]);
      const p3 = encodeParameterMap([[genreIndex, 'set("Sci-Fi")']]);
      const tree3 = decoder.decodeToTree({ r: '2', q: qGenre, p: p3 });
      const node3 = decoder.translateToNodes(tree3);
      expect(node3.params[0].value).toEqual({
        set: true,
        value: 'Sci-Fi',
        op: { fn: 'set', params: ['Sci-Fi'] },
      });
    });
  });

  describe('decodeRequest (Full Flow)', () => {
    it('performs decoding and translation in a single call', () => {
      const nameIndex = gns.lookup('author.name', 'author') as number;
      const q = encodeTopology([nameIndex]);
      const p = encodeParameterMap([[nameIndex, 'John']]);

      const rootNode = decoder.decodeRequest({ r: '1', q, p });

      expect(rootNode.type).toBe('author');
      expect(rootNode.params[0].attr).toBe('name');
      expect(rootNode.params[0].value.value).toBe('John');
    });
  });
});
