export type SelectivityModelType = 'regular' | 'histogram' | 'parametric-normal';

export interface RegularSelectivityParams {
  distinct_values: number;
  sf_fallback: number;
}

export interface HistogramBin {
  min: number;
  max: number;
  count: number;
}

export interface HistogramSelectivityParams {
  bins: HistogramBin[];
}

export interface ParametricNormalSelectivityParams {
  mean: number;
  variance: number;
}

export interface AttributeSelectivityConfig {
  type: SelectivityModelType | string;
  params: any;
}

export interface EntitySelectivityConfig {
  total_rows: number;
  attributes: Record<string, AttributeSelectivityConfig>;
}

export type SelectivityMap = Record<string, EntitySelectivityConfig>;
