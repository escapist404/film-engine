import {useCurrentFrame, useVideoConfig} from 'remotion';

export const createClock = (baseFps: number) => {
  // Keep authored timing and spring constants on the narration clock.
  const useRate = () => useVideoConfig().fps / baseFps;
  const useTick = () => useCurrentFrame() / useRate();

  // Adjacent sequences share the same rounded absolute cut. Handles are
  // separate tracks and use their own rounded duration on the output grid.
  const sceneSpan = (start: number, frames: number, rate: number) =>
    Math.round((start + frames) * rate) - Math.round(start * rate);

  return {useRate, useTick, sceneSpan};
};

export type FilmClock = ReturnType<typeof createClock>;
