import type { SchemaConfigMap, SchemaFieldConfig } from '../types/index.js';
import { isReservedSchemaName } from './rules/reserved-words.js';
import { hasPathSeparator, isValidSchemaName } from './rules/character-guard.js';

export interface SchemaValidationIssue {
  path: string;
  message: string;
}

export class SchemaValidationError extends Error {
  readonly issues: readonly SchemaValidationIssue[];

  constructor(issues: readonly SchemaValidationIssue[]) {
    super(issues.map((issue) => `${issue.path}: ${issue.message}`).join('; '));
    this.name = 'SchemaValidationError';
    this.issues = issues;
  }
}

export function validateSchemaConfig(schema: SchemaConfigMap): void {
  const issues: SchemaValidationIssue[] = [];

  for (const [entityName, entityConfig] of Object.entries(schema)) {
    validateName(entityName, entityName, issues, true);
    for (const [fieldName, fieldConfig] of Object.entries(entityConfig)) {
      validateField(fieldName, fieldConfig, `${entityName}.${fieldName}`, issues);
    }
  }

  if (issues.length > 0) {
    throw new SchemaValidationError(issues);
  }
}

function validateField(
  name: string,
  config: SchemaFieldConfig,
  path: string,
  issues: SchemaValidationIssue[],
): void {
  validateName(name, path, issues, false);

  if (typeof config === 'object' && config !== null && !Array.isArray(config)) {
    for (const [childName, childConfig] of Object.entries(config)) {
      validateField(childName, childConfig, `${path}.${childName}`, issues);
    }
  }
}

function validateName(
  name: string,
  path: string,
  issues: SchemaValidationIssue[],
  allowEntityReserved: boolean,
): void {
  if (hasPathSeparator(name)) {
    issues.push({ path, message: 'Schema names cannot contain dot notation.' });
  }

  if (!isValidSchemaName(name)) {
    issues.push({ path, message: 'Schema names must be identifier-like ASCII tokens.' });
  }

  if (!allowEntityReserved && isReservedSchemaName(name)) {
    issues.push({ path, message: 'Schema names cannot use reserved system modifiers.' });
  }
}
