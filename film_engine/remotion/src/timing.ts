export type TimingToken = {
  word: string;
  key: string;
  start_sec: number;
  end_sec: number;
  start_frame: number;
  end_frame: number;
  localStart: number;
  localEnd: number;
};

export type SubtitleCue = {
  id: string;
  cueId: string;
  startFrame: number;
  endFrame: number;
  text: string;
  tokens: readonly {
    word: string;
    key: string;
    start_sec: number;
    end_sec: number;
    start_frame: number;
    end_frame: number;
  }[];
};

export type TimelineLike = {
  events: Record<string, {sceneId: string; local: number; word_frame?: number}>;
  motion: Record<string, readonly (readonly number[])[]>;
  voice: Record<string, {tokens: readonly TimingToken[]}>;
  subtitles: readonly SubtitleCue[];
};

export type NarrationLike = {
  fps: number;
  total_frames: number;
  scenes: readonly {id: string; start_frame: number; duration_frames: number}[];
};

export const createTiming = <T extends TimelineLike, N extends NarrationLike>({
  narration,
  timeline,
  baseFps,
  rise,
  fall,
}: {
  narration: N;
  timeline: T;
  baseFps: number;
  rise: (f: number, start: number, dur?: number, easing?: (t: number) => number) => number;
  fall: (f: number, start: number, dur?: number, easing?: (t: number) => number) => number;
}) => {
  type EventId = keyof T['events'] & string;
  type SceneId = keyof T['motion'] & string;

  /** Local ticks on the narration clock. Never index a cue by spelling alone. */
  const beat = (id: EventId): number => timeline.events[id].local;
  const seconds = (n: number): number => n * baseFps;
  const duration = (scene: SceneId): number =>
    narration.scenes.find((take) => take.id === scene)!.duration_frames;

  /** Match the Hermite sampler in render_spec.motion_time for projected labels. */
  const takeFrame = (scene: SceneId, frame: number): number => {
    const knots = timeline.motion[scene];
    if (!knots || !knots.length || frame <= knots[0][0]) return frame;
    const right = knots.findIndex(([x]) => x >= frame);
    if (right < 0) {
      const [output, source] = knots[knots.length - 1];
      return frame + (source - output);
    }
    const [a, y, da] = knots[right - 1];
    const [b, z, db] = knots[right];
    const u = (frame - a) / (b - a), v = 1 - u;
    return v * v * (1 + 2 * u) * y + u * u * (1 + 2 * v) * z + (b - a) * u * v * (v * da - u * db);
  };

  /** Cubic easing with zero velocity at both ends of a text transition. */
  const smooth = (t: number) => {
    const v = Math.max(0, Math.min(1, t));
    return v * v * (3 - 2 * v);
  };

  /** First light lands on the selected tick, including a one-tick editorial lead. */
  const reveal = (f: number, at: number, span = 0.24) =>
    f < at ? 0 : rise(f + 1, at, seconds(span), smooth);

  const visible = (f: number, start: number, end: number, ramp = 0.24) =>
    reveal(f, start, ramp) * fall(f, end - seconds(ramp), seconds(ramp), smooth);

  return {beat, seconds, duration, takeFrame, smooth, reveal, visible};
};
