import { evaluate } from 'cel-js';
import type { QueryNode } from '@spanql/ql-lib';

/**
 * Applies query modifiers (_filter, _offset, _limit) to a list of records.
 *
 * @param node - The QueryNode containing the modifiers.
 * @param records - The array of records to filter/paginate.
 * @returns The filtered/paginated array.
 */
export function applyModifiers(node: QueryNode, records: any[]): any[] {
  if (!records || records.length === 0) return records;
  if (!node.modifiers) return records;

  let result = [...records];
  const { _filter, _offset, _limit } = node.modifiers;

  // 1. CEL Filtering
  if (_filter) {
    result = result.filter((rec) => {
      try {
        // Evaluate the CEL expression using record properties as variables
        return !!evaluate(_filter, rec);
      } catch (err) {
        console.warn(`[spanql] Warning: CEL filter evaluation failed for expression "${_filter}":`, err);
        return false;
      }
    });
  }

  // 2. Pagination Offset
  if (_offset !== undefined && _offset !== null) {
    const offsetNum = Number(_offset);
    if (!isNaN(offsetNum) && offsetNum > 0) {
      result = result.slice(offsetNum);
    }
  }

  // 3. Pagination Limit
  if (_limit !== undefined && _limit !== null) {
    const limitNum = Number(_limit);
    if (!isNaN(limitNum) && limitNum >= 0) {
      result = result.slice(0, limitNum);
    }
  }

  return result;
}
