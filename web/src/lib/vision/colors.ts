// Distinct colour per class index: a 20-colour qualitative palette (cycled for
// the 80 COCO classes), so neighbouring classes never get look-alike hues.
const PALETTE: [number, number, number][] = [
  [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
  [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
  [0, 128, 128], [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0],
  [170, 255, 195], [128, 128, 0], [255, 215, 180], [0, 0, 128], [255, 255, 255],
];

export function classRgb(index: number): [number, number, number] {
  return PALETTE[index % PALETTE.length];
}

export function classColor(index: number, alpha = 1): string {
  const [r, g, b] = classRgb(index);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
