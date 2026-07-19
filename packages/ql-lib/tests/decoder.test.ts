import { decodeQuery, inflateTopology } from '../src/decoder/index.js';
import { GNSRegistry } from '../src/gns/index.js';
import { encodeParameterMap, encodeTopology } from '../src/encoder/index.js';
import { schema } from './fixtures.js';

describe('decoder', () => {
  it('inflates active topology nodes and hydrates pure selections without params', () => {
    const gns = new GNSRegistry(schema, { rootContextIds: { book: 2, author: 1 } });
    const pubDate = gns.lookup('book.pub_date', 'book') as number;
    const filter = gns.lookup('book._filter', 'book') as number;
    const q = encodeTopology([pubDate, filter]);
    const p = encodeParameterMap([[filter, "sales > 10000 && genre in ('fantasy', 'drama')"]]);

    const active = inflateTopology(q, gns, 'book');
    const decoded = decodeQuery({ r: 2, q, p }, gns);

    expect(active.map((node) => node.path)).toEqual(['book.pub_date', 'book._filter']);
    expect(decoded.selections[0]).toEqual(
      expect.objectContaining({ attr: 'pub_date', isSelectionOnly: true, predicateValue: null }),
    );
    expect(decoded.modifiers._filter).toBe("sales > 10000 && genre in ('fantasy', 'drama')");
  });
});
