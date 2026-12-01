export type { Detector, Span } from "./base.ts";
export {
  DEFAULT_BASE_URL,
  DEFAULT_MODEL as REMOTE_DEFAULT_MODEL,
  RemoteDetector,
} from "./remote.ts";
export type { RemoteDetectorOptions } from "./remote.ts";
export { LocalDetector } from "./local.ts";
export type { LocalDetectorOptions, LocalDetectorLoadEvent } from "./local.ts";
export { CompositeDetector, CustomPattern } from "./composite.ts";
export type { CompositeDetectorOptions, CustomPatternOptions } from "./composite.ts";
export { CalibratedDetector } from "./calibrated.ts";
export type { CalibratedDetectorOptions } from "./calibrated.ts";

import type { Detector } from "./base.ts";
import { CalibratedDetector } from "./calibrated.ts";
import { CompositeDetector } from "./composite.ts";
import { RemoteDetector } from "./remote.ts";

/** Pick a reasonable default: the composite detector (checksum regex
 *  front-end) over a remote model when `GHEIM_API_KEY` is set in env, else
 *  over the calibrated local model. Before 0.1.12 a key gave a bare
 *  `RemoteDetector`, without the checksum-validated identifiers and name
 *  propagation (gheim-server runs the model only).
 *
 *  The calibrated model alone (`oBias=0.5`) is Pareto-clean on
 *  gheim-ch-560m: +0.27pp test char-F1 with no probe cost (91.5% perfect at
 *  both 0.0 and 0.5). See eval/calibration_sweep.json. The composite adds
 *  what a token classifier cannot verify: checksummed IBAN / AHV / VAT /
 *  card numbers, phone numbers, and repeated occurrences of a name it found
 *  once. Use `new CalibratedDetector()` for the model alone. */
export function defaultDetector(): Detector {
  const hasKey =
    typeof process !== "undefined" && Boolean(process.env?.GHEIM_API_KEY);
  return new CompositeDetector({
    model: hasKey ? new RemoteDetector() : new CalibratedDetector(),
  });
}
