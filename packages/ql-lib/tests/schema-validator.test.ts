import { SchemaValidationError, parseSchemaConfig, validateSchemaConfig } from '../src/schema/index.js';
import type { SchemaConfigMap } from '../src/types/index.js';
import { schema } from './fixtures.js';

describe('schema validator', () => {
    it('accepts valid schemas and builds schema graph attributes and data edges', () => {
        expect(() => validateSchemaConfig(schema)).not.toThrow();

        const graph = parseSchemaConfig(schema);
        const book = graph.get('book');

        expect(book?.private_key).toBe('book_id');
        expect(book?.attributes.map((attr) => attr.attr_name)).toEqual(
            expect.arrayContaining(['name', 'metrics.pages', 'metrics.print_run']),
        );
        expect(book?.edges.data).toEqual(
            expect.arrayContaining([
                { to: 'author', bound: [{ attr: 'author', type: 'HAS_ONE' }] },
                { to: 'author', bound: [{ attr: 'co_authors', type: 'HAS_MANY' }] },
            ]),
        );
    });

    it('rejects reserved modifier names and dot notation', () => {
        const invalid: SchemaConfigMap = {
            book: {
                'bad.name': 'string',
                _limit: 'number',
            },
        };

        expect(() => validateSchemaConfig(invalid)).toThrow(SchemaValidationError);
    });
});
