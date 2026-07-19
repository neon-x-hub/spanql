import type {
  DataEdge,
  SchemaConfigMap,
  SchemaFieldConfig,
  SchemaGraph,
  SchemaNode,
} from '../types/index.js';
import { validateSchemaConfig } from './validator.js';

const BUILTIN_SCALARS = new Set(['ID', 'string', 'number', 'boolean', 'unknown']);

export function parseSchemaConfig(schema: SchemaConfigMap): SchemaGraph {
  validateSchemaConfig(schema);

  const graph: SchemaGraph = new Map();

  for (const [entityName, entityConfig] of Object.entries(schema)) {
    const attributes: SchemaNode['attributes'] = [];
    const dataEdges: DataEdge[] = [];
    let privateKey = '';

    collectEntity(entityName, entityConfig, schema, '', attributes, dataEdges, (attr) => {
      privateKey = attr;
    });

    graph.set(entityName, {
      name: entityName,
      attributes,
      private_key: privateKey,
      edges: {
        data: dataEdges,
        result: [],
        prune: [],
      },
    });
  }

  return graph;
}

function collectEntity(
  entityName: string,
  entityConfig: Readonly<Record<string, SchemaFieldConfig>>,
  schema: SchemaConfigMap,
  prefix: string,
  attributes: SchemaNode['attributes'],
  dataEdges: DataEdge[],
  setPrivateKey: (attr: string) => void,
): void {
  for (const [fieldName, fieldConfig] of Object.entries(entityConfig)) {
    const attrName = prefix ? `${prefix}.${fieldName}` : fieldName;

    if (typeof fieldConfig === 'string') {
      const normalized = fieldConfig.endsWith('?') ? fieldConfig.slice(0, -1) : fieldConfig;
      if (normalized === 'ID') {
        setPrivateKey(attrName);
      }

      if (schema[normalized] && !BUILTIN_SCALARS.has(normalized)) {
        dataEdges.push({
          to: normalized,
          bound: [{ attr: attrName, type: 'HAS_ONE' }],
        });
      } else {
        attributes.push({ attr_name: attrName, type: fieldConfig });
      }
      continue;
    }

    if (Array.isArray(fieldConfig)) {
      const target = fieldConfig[0];
      dataEdges.push({
        to: target,
        bound: [{ attr: attrName, type: 'HAS_MANY' }],
      });
      continue;
    }

    collectEntity(entityName, fieldConfig as Readonly<Record<string, SchemaFieldConfig>>, schema, attrName, attributes, dataEdges, setPrivateKey);
  }

  void entityName;
}

