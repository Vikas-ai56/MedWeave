/**
 * MedWeavePathCNN-v1 with GroupNorm (split_learning/path_cnn.py, coordinator/engine/turn.py MODEL_CONFIG).
 * Parameter counts follow from 3x3 convolutions with bias and GroupNorm affine parameters; they add up to the
 * Backbone's 92,736 recorded in PROGRESS T5.4 and the dashboard's research record (Head 960, Tail 1,161).
 */
export type Part = "head" | "backbone" | "tail";

export interface Layer {
  key: string;
  part: Part;
  name: string;
  op: string;
  /** Output shape for one image: channels, height, width (a vector is [n, 1, 1]). */
  out: [number, number, number];
  params: number;
}

export const INPUT: Layer = { key: "input", part: "head", name: "Tissue image", op: "28×28 RGB, uint8", out: [3, 28, 28], params: 0 };

export const LAYERS: readonly Layer[] = [
  { key: "s1", part: "head", name: "Stage 1", op: "Conv 3→32 · GroupNorm · ReLU · MaxPool", out: [32, 14, 14], params: 960 },
  { key: "s2", part: "backbone", name: "Stage 2", op: "Conv 32→64 · GroupNorm · ReLU · MaxPool", out: [64, 7, 7], params: 18_624 },
  { key: "s3", part: "backbone", name: "Stage 3", op: "Conv 64→128 · GroupNorm · ReLU", out: [128, 7, 7], params: 74_112 },
  { key: "pool", part: "tail", name: "Pool", op: "AdaptiveAvgPool(1) · Flatten · Dropout 0.2", out: [128, 1, 1], params: 0 },
  { key: "fc", part: "tail", name: "Classifier", op: "Linear 128→9", out: [9, 1, 1], params: 1_161 },
];

export const PART_PARAMS: Record<Part, number> = { head: 960, backbone: 92_736, tail: 1_161 };

export const PART_INFO: Record<Part, { title: string; where: string; shared: boolean; text: string }> = {
  head: { title: "Head", where: "runs at the hospital that owns the images", shared: false, text: "Turns the image into 32 feature maps. Its weights never leave the hospital." },
  backbone: { title: "Backbone", where: "runs at the assigned provider hospital", shared: true, text: "The shared middle of the model. Every hospital helps train it; versions are published in etcd." },
  tail: { title: "Tail", where: "runs back at the owning hospital", shared: false, text: "Turns features into nine class scores and compares them with the local label." },
};

/** Bytes per image at the training cut: float32 [32,14,14]. Equal to the inference cut float32 [64,7,7]. */
export const CUT_BYTES_PER_IMAGE = 32 * 14 * 14 * 4;
export const IMAGE_BYTES = 28 * 28 * 3;
export const TRAINING_BATCH = 64;
