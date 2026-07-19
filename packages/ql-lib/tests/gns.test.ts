import { GNSRegistry } from '../src/gns/index.js';
import { schema } from './fixtures.js';

describe('GNSRegistry (Hybrid: Static Prebuilt + Pure Dynamic Fallback)', () => {
    // ------------------------------------------------------------------
    // 1. Static pre‑building
    // ------------------------------------------------------------------
    describe('static pre‑building', () => {
        it('should pre‑populate paths up to a given maxInitialDepth', () => {
            const gns = new GNSRegistry(schema, { maxInitialDepth: 4 });
            const matrix = gns.getMatrix('book');

            // Depth 0 & 1 are pre‑built
            expect(matrix.pathToIndex.has('book.name')).toBe(true);
            expect(matrix.pathToIndex.has('book.author')).toBe(true);

            // Depth 2 & 3 are pre‑built (since 3 <= 4)
            expect(matrix.pathToIndex.has('book.author.best_selling')).toBe(true);
            expect(matrix.pathToIndex.has('book.author.best_selling.name')).toBe(true);

            // 🔬 UPDATED TEST: This path has 5 segments, but only 3 relationship hops:
            // book -> author (1) -> best_selling (2) -> author (3) .name
            // Since 3 <= 4 hops, it SHOULD be pre-built under the hop semantic.
            expect(matrix.pathToIndex.has('book.author.best_selling.author.name')).toBe(true);

            // 🛑 NEW BOUNDARY CHECK: Let's test a path that actually exceeds 4 relationship hops
            // book -> author (1) -> best_selling (2) -> author (3) -> best_selling (4) -> author (5) .name
            const tooDeepPath = 'book.author.best_selling.author.best_selling.author.name';
            expect(matrix.pathToIndex.has(tooDeepPath)).toBe(false);
        });

        it('should respect a custom maxInitialDepth (e.g., 2)', () => {
            const gns = new GNSRegistry(schema, { maxInitialDepth: 2 });
            const matrix = gns.getMatrix('book');

            // Depth 0 & 1 are pre‑built
            expect(matrix.pathToIndex.has('book.name')).toBe(true);
            expect(matrix.pathToIndex.has('book.author.name')).toBe(true);

            // Depth 2 (relationship slot) is pre‑built
            expect(matrix.pathToIndex.has('book.author.best_selling')).toBe(true);

            // Depth 3 is NOT pre‑built in the frozen matrix map
            expect(matrix.pathToIndex.has('book.author.best_selling.name')).toBe(false);
        });
    });

    // ------------------------------------------------------------------
    // 2. Dynamic pure resolution (Zero-Mutation Engine)
    // ------------------------------------------------------------------
    describe('dynamic pure resolution', () => {
        it('should resolve a deep path not pre‑built without mutating the underlying matrix storage', () => {
            const gns = new GNSRegistry(schema, { maxInitialDepth: 2 });
            const matrix = gns.getMatrix('book');
            const initialLength = matrix.slots.length;
            const deepPath = 'book.author.best_selling.name';

            // Before lookup, the path is confirmed missing from prebuilt allocations
            expect(matrix.pathToIndex.has(deepPath)).toBe(false);

            // Perform lookup – triggers pure dynamic determination
            const index = gns.lookup(deepPath, 'book');
            expect(index).not.toBeNull();

            // CRITICAL VERIFICATION FOR THE NEW ENGINE:
            // The storage array length must remain perfectly unchanged (Immutable / DoS Protection)
            expect(matrix.slots.length).toBe(initialLength);
            expect(matrix.pathToIndex.has(deepPath)).toBe(false);
        });

        it('should yield the exact same deterministic index on subsequent dynamic calls', () => {
            const gns = new GNSRegistry(schema, { maxInitialDepth: 2 });
            const deepPath = 'book.author.best_selling.name';

            const idx1 = gns.lookup(deepPath, 'book');
            const idx2 = gns.lookup(deepPath, 'book');

            expect(idx1).not.toBeNull();
            expect(idx1).toBe(idx2); // Pure function consistency
        });

        it('should resolve paths that go through deep structural cycles seamlessly', () => {
            const gns = new GNSRegistry(schema, { maxInitialDepth: 2 });
            const deepPath = 'book.author.best_selling.author.name';
            const matrix = gns.getMatrix('book');

            expect(matrix.pathToIndex.has(deepPath)).toBe(false);

            const index = gns.lookup(deepPath, 'book');
            expect(index).not.toBeNull();
        });
    });

    // ------------------------------------------------------------------
    // 3. Reverse lookup (revLookup)
    // ------------------------------------------------------------------
    describe('reverse lookup', () => {
        it('should work for pre‑built slots', () => {
            const gns = new GNSRegistry(schema);
            const index = gns.lookup('book.name', 'book');
            expect(index).not.toBeNull();
            expect(gns.revLookup(index!, 'book')).toBe('book.name');
        });

        it('should return null for unmatched dynamic hashes or out-of-bounds metrics', () => {
            const gns = new GNSRegistry(schema);
            expect(gns.revLookup(999999, 'book')).toBeNull();
        });
    });

    // ------------------------------------------------------------------
    // 4. Cycle handling
    // ------------------------------------------------------------------
    describe('cycle handling', () => {
        it('static pre‑build should not infinite‑loop on cycles', () => {
            expect(() => new GNSRegistry(schema)).not.toThrow();
        });

        it('dynamic calculation loops should resolve infinite cycles without stack overflows', () => {
            const gns = new GNSRegistry(schema, { maxInitialDepth: 1 });
            const deepCycle = 'book.author.best_selling.author.best_selling.name';

            expect(() => gns.lookup(deepCycle, 'book')).not.toThrow();
            expect(gns.lookup(deepCycle, 'book')).not.toBeNull();
        });
    });

    // ------------------------------------------------------------------
    // 5. Constructor and configuration
    // ------------------------------------------------------------------
    describe('constructor & configuration', () => {
        it('should throw on duplicate root context IDs', () => {
            const invalidOptions = {
                rootContextIds: {
                    author: 42,
                    book: 42,
                },
            };
            expect(() => new GNSRegistry(schema, invalidOptions)).toThrow(
                /Duplicate root context id "42" for root "book"/
            );
        });

        it('should throw when accessing an unknown root', () => {
            const gns = new GNSRegistry(schema);
            expect(() => gns.getMatrix('magazine')).toThrow(/Unknown GNS root "magazine"/);
            expect(() => gns.getRootContextId('magazine')).toThrow(/Unknown GNS root "magazine"/);
        });
    });

    // ------------------------------------------------------------------
    // 6. Edge cases & bad input
    // ------------------------------------------------------------------
    describe('edge cases & bad input', () => {
        it('should return null for non‑existent fields', () => {
            const gns = new GNSRegistry(schema);
            expect(gns.lookup('book.non_existent', 'book')).toBeNull();
            expect(gns.lookup('book.author.ghost', 'book')).toBeNull();
        });

        it('should return null for paths that step past scalar leaf items', () => {
            const gns = new GNSRegistry(schema);
            expect(gns.lookup('book.name.something', 'book')).toBeNull();
        });

        it('should reconstruct functional transient objects on getSlot for prebuilt indices', () => {
            const gns = new GNSRegistry(schema);
            const idx = gns.lookup('book.name', 'book');
            expect(idx).not.toBeNull();

            const slot = gns.getSlot(idx!, 'book');
            expect(slot).not.toBeNull();
            expect(slot?.name).toBe('name');
        });

        it('should gracefully return transient details for deep paths without storing them', () => {
            const gns = new GNSRegistry(schema, { maxInitialDepth: 1 });
            const deepPath = 'book.author.best_selling.name';

            const slot = gns.getSlot(deepPath, 'book');
            expect(slot).not.toBeNull();
            expect(slot?.name).toBe('name');
            expect(slot?.kind).toBe('field');

            // Re-verify that internal state structure sizes are unaffected
            expect(gns.getMatrix('book').slots.length).toBe(gns.getMaxIndexForRoot('book'));
        });

        it('should correctly prioritize and execute batch queries for both structures', () => {
            const gnsLazy = new GNSRegistry(schema, { maxInitialDepth: 2 });
            const paths = [
                'book.name',                       // shallow – pre‑built
                'book.non_existent',               // invalid
                'book.author.best_selling.name',   // deep – evaluated purely on-demand
            ];
            const results = gnsLazy.batchLookup(paths, 'book');
            expect(results).toHaveLength(3);
            expect(results[0]).not.toBeNull();
            expect(results[1]).toBeNull();
            expect(results[2]).not.toBeNull();
        });
    });

    // ------------------------------------------------------------------
    // 7. Snapshot
    // ------------------------------------------------------------------
    describe('snapshot', () => {
        it('should produce an uncompromised structural snapshot matching the initial limits', () => {
            const gns = new GNSRegistry(schema, { maxInitialDepth: 2 });
            const deepPath = 'book.author.best_selling.name';
            gns.lookup(deepPath, 'book');

            const snapshot = gns.snapshot();
            expect(snapshot.roots.length).toBeGreaterThanOrEqual(1);

            const bookMatrix = snapshot.roots.find((m) => m.root === 'book');
            expect(bookMatrix).toBeDefined();
            // Verify snapshot isolates itself to stable, baseline configurations exclusively
            expect(bookMatrix!.pathToIndex.has(deepPath)).toBe(false);
        });
    });
});
