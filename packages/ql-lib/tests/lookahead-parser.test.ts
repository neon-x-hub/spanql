import { deconstructIndexedWireMap } from '../src/decoder/index.js';
import { encodeParameterMap } from '../src/encoder/index.js';

describe('lookahead parser', () => {
    it('parses bracket maps in linear lookahead style while ignoring delimiters inside strings', () => {
        const raw = '[1:"J.K. Rowling: Author, Writer",3:20,4:100,7:"quote \\"inside\\" text"]';
        const parsed = deconstructIndexedWireMap(raw);

        expect(parsed.get(1)).toBe('J.K. Rowling: Author, Writer');
        expect(parsed.get(3)).toBe(20);
        expect(parsed.get(4)).toBe(100);
        expect(parsed.get(7)).toBe('quote "inside" text');
    });

    it('round-trips escaped string values', () => {
        const encoded = encodeParameterMap([
            [1, 'a:b,c'],
            [2, 'C:\\tmp\\"file"'],
            [3, true],
            [4, null],
            [5, 'quote "inside" text'],
            [6, 25],
        ]);

        expect(deconstructIndexedWireMap(encoded)).toEqual(
            new Map<number, any>([
                [1, 'a:b,c'],
                [2, 'C:\\tmp\\"file"'],
                [3, true],
                [4, null],
                [5, 'quote "inside" text'],
                [6, 25],
            ]),
        );
    });
});
