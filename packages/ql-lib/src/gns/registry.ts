import { PATH_SEPARATOR, SYSTEM_MODIFIERS } from './constants.js';
import type {
    DotPath,
    EntityName,
    GNSSlot,
    GNSSlotIndex,
    GNSRegistrySnapshot,
    GNSRootMatrix,
    RootContextId,
    SchemaConfigMap,
    SchemaFieldConfig,
} from '../types/index.js';
import { validateSchemaConfig } from '../schema/validator.js';

export interface GNSRegistryOptions {
    rootContextIds?: Readonly<Record<EntityName, RootContextId>>;
    maxInitialDepth?: number;
}

export class GNSRegistry {
    private readonly schema: SchemaConfigMap;
    private readonly maxInitialDepth: number;
    private readonly matrices = new Map<EntityName, GNSRootMatrix>();
    private readonly rootNameToContextId = new Map<EntityName, RootContextId>();
    private readonly contextIdToRootName = new Map<RootContextId, EntityName>();

    private readonly entityFieldOffsets = new Map<EntityName, Map<string, number>>();
    private readonly entityFieldSelectors = new Map<EntityName, string[]>();

    constructor(schema: SchemaConfigMap, options: GNSRegistryOptions = {}) {
        validateSchemaConfig(schema);
        this.schema = schema;
        this.maxInitialDepth = options.maxInitialDepth ?? 4;

        const rootNames = Object.keys(schema).sort();
        for (let i = 0; i < rootNames.length; i += 1) {
            const root = rootNames[i] as EntityName;
            const contextId = options.rootContextIds?.[root] ?? i;
            if (this.contextIdToRootName.has(contextId)) {
                throw new Error(`Duplicate root context id "${contextId}" for root "${root}".`);
            }
            this.rootNameToContextId.set(root, contextId);
            this.contextIdToRootName.set(contextId, root);
        }

        this.analyzeSchemaTopology();

        for (const root of this.rootNameToContextId.keys()) {
            this.matrices.set(root, this.buildRootMatrix(root, this.maxInitialDepth));
        }
    }

    // ---- Public API ----

    public getRootContextId(root: EntityName): RootContextId {
        const id = this.rootNameToContextId.get(root);
        if (id === undefined) throw new Error(`Unknown GNS root "${root}".`);
        return id;
    }

    public getRootName(contextId: RootContextId): EntityName {
        const root = this.contextIdToRootName.get(contextId);
        if (root === undefined) throw new Error(`Unknown GNS root context id "${contextId}".`);
        return root;
    }

    public lookup(path: DotPath, root = path.split(PATH_SEPARATOR)[0] ?? ''): GNSSlotIndex | null {
        const matrix = this.getMatrix(root);

        const existing = matrix.pathToIndex.get(path);
        if (existing !== undefined) return existing;

        return this.computeDynamicIndex(path, root);
    }

    public revLookup(index: GNSSlotIndex, root: EntityName): DotPath | null {
        const matrix = this.getMatrix(root);

        const existing = matrix.indexToPath.get(index);
        if (existing !== undefined) return existing;

        return this.computeDynamicPath(index, root);
    }

    public getSlot(pathOrIndex: DotPath | GNSSlotIndex, root: EntityName): GNSSlot | null {
        const matrix = this.getMatrix(root);
        if (typeof pathOrIndex === 'number') {
            const prebuiltSlot = matrix.slots[pathOrIndex];
            if (prebuiltSlot) return prebuiltSlot;

            const path = this.computeDynamicPath(pathOrIndex, root);
            return path ? this.buildTransientSlot(path, root) : null;
        }

        const existingIdx = matrix.pathToIndex.get(pathOrIndex);
        if (existingIdx !== undefined) return matrix.slots[existingIdx] ?? null;

        return this.buildTransientSlot(pathOrIndex, root);
    }

    public batchLookup(paths: readonly DotPath[], root?: EntityName): Array<GNSSlotIndex | null> {
        return paths.map((path) =>
            this.lookup(path, root ?? path.split(PATH_SEPARATOR)[0] ?? '')
        );
    }

    public getMaxIndexForRoot(root: EntityName): number {
        return this.getMatrix(root).maxIndexExclusive;
    }

    public getMatrix(root: EntityName): GNSRootMatrix {
        const existing = this.matrices.get(root);
        if (!existing) throw new Error(`Unknown GNS root "${root}".`);
        return existing;
    }

    public snapshot(): GNSRegistrySnapshot {
        return {
            roots: [...this.matrices.values()],
            rootNameToContextId: new Map(this.rootNameToContextId),
            contextIdToRootName: new Map(this.contextIdToRootName),
        };
    }

    // ---- Pure Deterministic Compute ----

    private analyzeSchemaTopology(): void {
        for (const [entityName, entityConfig] of Object.entries(this.schema)) {
            const fields = Object.keys(entityConfig).sort();
            const offsetMap = new Map<string, number>();

            fields.forEach((fieldName, idx) => {
                offsetMap.set(fieldName, idx);
            });

            this.entityFieldOffsets.set(entityName, offsetMap);
            this.entityFieldSelectors.set(entityName, fields);
        }
    }

    private computeDynamicIndex(path: DotPath, root: EntityName): GNSSlotIndex | null {
        const segments = path.split(PATH_SEPARATOR).filter(Boolean);
        if (segments.length < 2 || segments[0] !== root) return null;

        let currentEntity = root;
        let hash = Object.keys(this.schema).sort().indexOf(root) + 100000;

        for (let i = 1; i < segments.length; i++) {
            const field = segments[i]!;

            if (SYSTEM_MODIFIERS.includes(field as any)) {
                if (i !== segments.length - 1) return null;
                return hash * 31 + 999;
            }

            const offsets = this.entityFieldOffsets.get(currentEntity);
            if (!offsets || !offsets.has(field)) return null;

            const fieldIdx = offsets.get(field)!;
            hash = hash * 31 + fieldIdx;

            const fieldConfig = this.schema[currentEntity][field];
            const nextEntity = this.getRelationshipTarget(fieldConfig);
            if (nextEntity) currentEntity = nextEntity;
        }

        return hash;
    }

    private computeDynamicPath(index: GNSSlotIndex, root: EntityName): DotPath | null {
        return null;
    }

    private buildTransientSlot(path: DotPath, root: EntityName): GNSSlot | null {
        const segments = path.split(PATH_SEPARATOR).filter(Boolean);
        if (segments.length < 2) return null;

        let currentEntity = root;
        let kind: GNSSlot['kind'] = 'field';
        let targetType: EntityName | undefined;
        let ownerPath = root;

        for (let i = 1; i < segments.length; i++) {
            const fieldName = segments[i]!;
            ownerPath = segments.slice(0, i).join(PATH_SEPARATOR);

            if (SYSTEM_MODIFIERS.includes(fieldName as any)) {
                if (i !== segments.length - 1) return null;
                return { path, name: fieldName, kind: 'system-modifier', ownerPath, root, index: this.computeDynamicIndex(path, root)!, modifier: fieldName as any };
            }

            const entitySchema = this.schema[currentEntity];
            if (!entitySchema) return null;

            const fieldDef = entitySchema[fieldName];
            if (!fieldDef) return null;

            const relation = this.getRelationshipTarget(fieldDef);
            if (relation) {
                kind = 'relationship';
                targetType = relation;
                if (i < segments.length - 1) currentEntity = relation;
            } else if (typeof fieldDef === 'object' && fieldDef !== null && !Array.isArray(fieldDef)) {
                kind = 'nested-object';
                targetType = undefined;
            } else {
                kind = 'field';
                targetType = undefined;
                if (i !== segments.length - 1) return null;
            }
        }

        return {
            path,
            name: segments.at(-1)!,
            kind,
            ownerPath,
            root,
            index: this.computeDynamicIndex(path, root)!,
            targetType,
        };
    }

    // ---- Static Pre-Builder ----

    private buildRootMatrix(root: EntityName, maxDepth: number): GNSRootMatrix {
        const slots: GNSSlot[] = [];
        const pathToIndex = new Map<DotPath, GNSSlotIndex>();
        const indexToPath = new Map<GNSSlotIndex, DotPath>();

        const addSlot = (slot: Omit<GNSSlot, 'index' | 'root'>): void => {
            if (pathToIndex.has(slot.path)) return;
            const index = slots.length;
            const fullSlot: GNSSlot = { ...slot, index, root };
            slots.push(fullSlot);
            pathToIndex.set(slot.path, index);
            indexToPath.set(index, slot.path);
        };

        const visitEntity = (
            entityName: EntityName,
            ownerPath: DotPath,
            depth: number,
            includeRelationshipSlot: boolean,
        ): void => {
            // ✅ Fix: Guard against registering any paths beyond our maxInitialDepth boundary
            if (depth > maxDepth) return;

            const entity = this.schema[entityName];
            if (!entity) return;

            if (includeRelationshipSlot) {
                addSlot({
                    path: ownerPath,
                    name: ownerPath.split(PATH_SEPARATOR).at(-1) ?? ownerPath,
                    kind: 'relationship',
                    ownerPath: ownerPath.split(PATH_SEPARATOR).slice(0, -1).join(PATH_SEPARATOR) || root,
                    targetType: entityName,
                });
            }

            const relationships: Array<[string, string]> = [];

            // Only populate properties/modifiers if the sub-paths themselves don't violate depth limits
            if (depth < maxDepth) {
                for (const [fieldName, fieldConfig] of Object.entries(entity)) {
                    const path = `${ownerPath}${PATH_SEPARATOR}${fieldName}`;
                    const relationTarget = this.getRelationshipTarget(fieldConfig);

                    if (relationTarget) {
                        relationships.push([fieldName, relationTarget]);
                        continue;
                    }

                    this.addNonRelationshipSlots(fieldName, fieldConfig, path, ownerPath, addSlot);
                }

                for (const modifier of SYSTEM_MODIFIERS) {
                    addSlot({
                        path: `${ownerPath}${PATH_SEPARATOR}${modifier}`,
                        name: modifier,
                        kind: 'system-modifier',
                        ownerPath,
                        modifier,
                    });
                }
            }

            if (depth < maxDepth) {
                for (const [fieldName, target] of relationships) {
                    const relationPath = `${ownerPath}${PATH_SEPARATOR}${fieldName}`;
                    visitEntity(target, relationPath, depth + 1, true);
                }
            }
        };

        visitEntity(root, root, 0, false);

        return {
            root,
            rootContextId: this.getRootContextId(root),
            slots,
            pathToIndex,
            indexToPath,
            maxIndexExclusive: slots.length,
        };
    }

    private getRelationshipTarget(fieldConfig: SchemaFieldConfig): EntityName | null {
        if (Array.isArray(fieldConfig)) {
            return this.schema[fieldConfig[0]] ? fieldConfig[0] : null;
        }
        if (typeof fieldConfig === 'string') {
            const normalized = fieldConfig.endsWith('?') ? fieldConfig.slice(0, -1) : fieldConfig;
            return this.schema[normalized] ? normalized : null;
        }
        return null;
    }

    private addNonRelationshipSlots(
        fieldName: string,
        fieldConfig: SchemaFieldConfig,
        path: DotPath,
        ownerPath: DotPath,
        addSlot: (slot: Omit<GNSSlot, 'index' | 'root'>) => void,
    ): void {
        if (typeof fieldConfig === 'object' && fieldConfig !== null && !Array.isArray(fieldConfig)) {
            addSlot({ path, name: fieldName, kind: 'nested-object', ownerPath });

            for (const [childName, childConfig] of Object.entries(fieldConfig)) {
                this.addNonRelationshipSlots(
                    childName,
                    childConfig,
                    `${path}${PATH_SEPARATOR}${childName}`,
                    path,
                    addSlot,
                );
            }
            return;
        }

        addSlot({ path, name: fieldName, kind: 'field', ownerPath });
    }
}
