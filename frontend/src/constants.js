/**
 * Frontend option lists and display labels shared by the demo UI.
 */

/** Available base model options. */
export const baseModels = [
  { value: 'sam2_tiny', label: 'SAM2.1-Tiny' },
  { value: 'sam2_small', label: 'SAM2.1-Small' },
  { value: 'sam2_base', label: 'SAM2.1-Base' },
  { value: 'sam2_large', label: 'SAM2.1-Large' },
  { value: 'sam2_large_rcms', label: 'SAM2.1-Large + RCMS' },
  { value: 'sam3', label: 'SAM3' },
]

/** Available memory optimization schemes. */
export const schemes = [
  { value: 'base', label: 'Baseline' },
  { value: 'appearance', label: 'Lite' },
  { value: 'coverage', label: 'Coverage' },
  { value: 'coverage_emp', label: 'Coverage + EMP' },
  { value: 'hybrid_emp', label: 'Full' },
]

/** Supported first-frame prompt modes. */
export const promptModes = [
  { value: 'point', label: '点' },
  { value: 'box', label: '框' },
  { value: 'mask', label: '分割掩码' },
  { value: 'text', label: '自然语言' },
]

/** Preview palette used for colorizing mask labels. */
export const maskPalette = [
  [77, 208, 225],
  [255, 92, 122],
  [124, 255, 155],
  [255, 183, 77],
  [198, 120, 221],
  [97, 175, 239],
]

/** Display text for each session phase. */
export const phaseLabels = {
  empty: '等待视频',
  preparing: '准备中',
  ready: '等待开始',
  warming: '预热 / 首帧分割',
  editing: '编辑首帧掩码',
  running: '推理中',
  done: '已完成',
  error: '错误',
}

/** Default transport and export settings. */
export const defaultSettings = { fps: 6, resolution: 480, lead: 3 }
