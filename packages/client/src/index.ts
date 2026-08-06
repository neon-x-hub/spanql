import { GNSRegistry, parseSpanQL, encodeQuery } from '@spanql/ql-lib';
import type { SchemaConfigMap } from '@spanql/ql-lib';

/**
 * Configuration options for the SpanQLBrowserClient.
 */
export interface SpanQLBrowserClientOptions {
  /** The target URL endpoint of the SpanQL gateway server. */
  endpoint: string;
  /** The raw schema config mapping for GNS registry compilation. */
  schema: SchemaConfigMap;
  /** Optional custom GNS root context IDs mapping. */
  rootContextIds?: Record<string, number>;
  /** Optional custom fetch implementation (defaults to global fetch). */
  fetch?: typeof fetch;
}

/**
 * SpanQLBrowserClient.
 * Browser/client-side querying client designed to parse, encode, and transmit SpanQL queries to a gateway.
 */
export class SpanQLBrowserClient {
  private endpoint: string;
  private gns: GNSRegistry;
  private fetchImpl: typeof fetch;

  /**
   * Instantiates the SpanQLBrowserClient.
   *
   * @param options - Mapped options for endpoints, schemas, context IDs, and fetch injection.
   */
  constructor(options: SpanQLBrowserClientOptions) {
    this.endpoint = options.endpoint;
    this.fetchImpl = options.fetch ?? globalThis.fetch;

    const rootContextIds: Record<string, number> = options.rootContextIds ?? {};
    if (!options.rootContextIds) {
      const sortedEntityNames = Object.keys(options.schema).sort();
      for (let i = 0; i < sortedEntityNames.length; i++) {
        rootContextIds[sortedEntityNames[i]] = i + 1;
      }
    }
    this.gns = new GNSRegistry(options.schema, { rootContextIds });
  }

  /**
   * Translates a textual SpanQL query string into GNS query parameters.
   *
   * @param queryStr - The textual SpanQL query string.
   * @returns Mapped search parameters { r, q, p } ready for request dispatch.
   */
  encodeQueryParams(queryStr: string): { r: string; q: string; p: string } {
    const dslDoc = parseSpanQL(queryStr);

    const nodes: any[] = [];
    const flatten = (node: any) => {
      if (
        node.kind === 'branch' ||
        node.kind === 'selection' ||
        node.kind === 'predicate' ||
        node.kind === 'modifier'
      ) {
        const item: any = { path: node.path };
        if (node.value !== null && node.value !== undefined) {
          item.value = node.value;
        }
        nodes.push(item);
      }
      if (node.children) {
        for (const child of node.children) {
          flatten(child);
        }
      }
    };
    for (const entry of dslDoc.entries) {
      flatten(entry);
    }

    const queryInput = {
      root: dslDoc.root,
      nodes,
    };

    const encoded = encodeQuery(queryInput, this.gns);
    return {
      r: String(encoded.r),
      q: encoded.q,
      p: encoded.p,
    };
  }

  /**
   * Constructs the complete URL targeting the configured endpoint with query string params.
   *
   * @param queryStr - The textual SpanQL query string.
   * @returns Mapped absolute URL string.
   */
  buildQueryUrl(queryStr: string): string {
    const params = this.encodeQueryParams(queryStr);
    const url = new URL(this.endpoint);
    url.searchParams.set('r', params.r);
    url.searchParams.set('q', params.q);
    url.searchParams.set('p', params.p);
    return url.toString();
  }

  /**
   * Performs an asynchronous HTTP request against the gateway endpoint.
   *
   * @param queryStr - The textual SpanQL query string.
   * @returns Mapped JSON response.
   */
  async query(queryStr: string): Promise<any> {
    const url = this.buildQueryUrl(queryStr);
    const response = await this.fetchImpl(url, {
      method: 'GET',
      headers: {
        'Accept': 'application/json',
      },
    });

    if (!response.ok) {
      throw new Error(
        `SpanQL query failed: Gateway returned status ${response.status} (${response.statusText})`
      );
    }

    return await response.json();
  }
}
