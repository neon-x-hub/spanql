import { GNSRegistry } from '../src/gns/index.js';
import { decodeQuery } from '../src/decoder/index.js';
import { encodeQuery, encodeTopology, indicesToBitmask } from '../src/encoder/index.js';
import { base64ToBigInt } from '../src/utils/base64.js';
import { schema } from './fixtures.js';

describe('encoder', () => {
  it('uses BigInt topology accumulation for high indexes', () => {
    const mask = indicesToBitmask([0, 65, 130]);

    expect(mask & (1n << 130n)).not.toBe(0n);
    expect(base64ToBigInt(encodeTopology([0, 65, 130]))).toBe(mask);
  });

  it('serializes query topology and parameter bindings symmetrically', () => {
    const gns = new GNSRegistry(schema, { rootContextIds: { book: 2, author: 1 } });
    const encoded = encodeQuery(
      {
        root: 'book',
        nodes: [
          { path: 'book.name', value: 'Dune' },
          { path: 'book.pub_date' },
          { path: 'book._limit', value: 20 },
          { path: 'book.author' },
          { path: 'book.author.name', value: 'Frank Herbert' },
        ],
      },
      gns,
    );

    expect(encoded.r).toBe(2);
    expect(encoded.p).toContain(`${gns.lookup('book.name', 'book')}:"Dune"`);

    const decoded = decodeQuery(encoded, gns);
    expect(decoded.modifiers._limit).toBe(20);
    expect(decoded.selections).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ attr: 'name', predicateValue: 'Dune', isSelectionOnly: false }),
        expect.objectContaining({ attr: 'pub_date', predicateValue: null, isSelectionOnly: true }),
      ]),
    );
    expect(decoded.children[0]?.root).toBe('author');
    expect(decoded.children[0]?.selections[0]).toEqual(
      expect.objectContaining({ attr: 'name', predicateValue: 'Frank Herbert' }),
    );
  });
});
