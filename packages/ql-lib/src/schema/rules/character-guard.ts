export const NAME_PATTERN = /^[A-Za-z_][A-Za-z0-9_]*$/;

export function hasPathSeparator(name: string): boolean {
  return name.includes('.');
}

export function isValidSchemaName(name: string): boolean {
  return NAME_PATTERN.test(name) && !hasPathSeparator(name);
}
