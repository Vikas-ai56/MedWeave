/** PathMNIST label order (institution_data/pathmnist.py CLASS_NAMES). */
export const CLASS_NAMES = [
  "adipose",
  "background",
  "debris",
  "lymphocytes",
  "mucus",
  "smooth muscle",
  "normal colon mucosa",
  "cancer-associated stroma",
  "colorectal adenocarcinoma epithelium",
] as const;

export interface Sample {
  index: number;
  label: number;
  name: string;
  file: string;
}
