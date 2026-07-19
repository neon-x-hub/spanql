import { bigIntToBase64 } from '../utils/base64.js';

export function indicesToBitmask(indices: readonly number[]): bigint {
  let bitmask = 0n;

  for (const index of indices) {
    if (!Number.isInteger(index) || index < 0) {
      throw new RangeError(`Invalid topology index "${index}".`);
    }
    bitmask |= 1n << BigInt(index);
  }

  return bitmask;
}

export function encodeTopology(indices: readonly number[]): string {
  return bigIntToBase64(indicesToBitmask(indices));
}
