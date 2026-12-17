import React from 'react';
import {
  AbsoluteFill,
  Audio,
  CalculateMetadataFunction,
  Composition,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
} from 'remotion';
import type {FilmClock} from './clock';
import type {PipelineConfig, PipelineScene, RenderProps, ResolvedRenderContext} from './renderContext';
import type {NarrationLike, SubtitleCue, TimelineLike} from './timing';

export const createFilmRoot = ({
  pipeline,
  script,
  timeline,
  components,
  renderContext,
  clock,
  overlays,
  theme,
}: {
  pipeline: PipelineConfig;
  script: NarrationLike;
  timeline: TimelineLike;
  components: Record<string, React.FC>;
  renderContext: {
    PIPELINE_SCENES: readonly PipelineScene[];
    RenderContext: React.Context<ResolvedRenderContext>;
    defaultPlateDir: string;
  };
  clock: FilmClock;
  overlays: {
    FontGate: React.FC<{children: React.ReactNode}>;
    SimpleSubtitleBar: React.FC<{cues?: readonly SubtitleCue[]}>;
    CaptionTrace: React.FC;
  };
  theme: {
    FPS: number;
    W: number;
    H: number;
    COLORS: {void: string};
    clamp: {extrapolateLeft: 'clamp'; extrapolateRight: 'clamp'};
    easeInOut: (t: number) => number;
  };
}) => {
  const {PIPELINE_SCENES, RenderContext, defaultPlateDir} = renderContext;
  const {sceneSpan, useRate} = clock;
  const {FontGate, SimpleSubtitleBar, CaptionTrace} = overlays;
  const {FPS, W, H, COLORS, clamp, easeInOut} = theme;

  const DEFAULT_OVERLAP = pipeline.transitions.default_overlap_frames;
  const TITLES = new Set(pipeline.subtitles.title_cue_ids);
  const publicPrefix = `${pipeline.paths.public_dir.replace(/\/+$/, '')}/`;
  const AUDIO_SRC = pipeline.paths.audio_mix.startsWith(publicPrefix)
    ? pipeline.paths.audio_mix.slice(publicPrefix.length)
    : pipeline.paths.audio_mix;

  const SCENES = script.scenes.map(({id, start_frame, duration_frames}, idx) => {
    const C = components[id];
    const meta = PIPELINE_SCENES[idx];
    if (!C || !meta || meta.id !== id) {
      throw new Error(`Scene mismatch for ${id} at index ${idx}`);
    }
    const last = script.scenes.length - 1;
    const enterOverlap = meta.enter_overlap ?? (idx > 0 ? DEFAULT_OVERLAP : 0);
    const exitOverlap = meta.exit_overlap ?? (idx < last ? DEFAULT_OVERLAP : 0);
    return {id, C, start: start_frame, dur: duration_frames, enterOverlap, exitOverlap};
  });

  const CrossDissolveSlot: React.FC<{
    overlap: number;
    children: React.ReactNode;
  }> = ({overlap, children}) => {
    const f = useCurrentFrame();
    const inEnter = overlap > 0 && f < overlap;
    const opacity = inEnter
      ? interpolate(f, [0, overlap], [0, 1], {...clamp, easing: easeInOut})
      : 1;

    return (
      <AbsoluteFill
        style={{
          zIndex: inEnter ? 2 : 1,
          opacity,
          overflow: 'hidden',
        }}
      >
        {children}
      </AbsoluteFill>
    );
  };

  const VISIBLE_SUBTITLES = timeline.subtitles.filter((c) => !TITLES.has(c.cueId));

  const FilmComposition: React.FC<RenderProps> = ({
    plateMode = 'mp4',
    plateDir = defaultPlateDir,
    traceCaptions = false,
  }) => {
    const rate = useRate();
    return (
      <RenderContext.Provider value={{plateMode, plateDir}}>
        <FontGate>
          <AbsoluteFill style={{backgroundColor: COLORS.void}}>
            <Audio src={staticFile(AUDIO_SRC)} />
            {SCENES.map(({id, C, start, dur, enterOverlap, exitOverlap}) => (
              <Sequence
                key={id}
                from={Math.round(start * rate)}
                durationInFrames={sceneSpan(start, dur, rate) + Math.round(exitOverlap * rate)}
                style={{pointerEvents: 'none'}}
              >
                <CrossDissolveSlot
                  overlap={Math.round(Math.min(enterOverlap, pipeline.transitions.dissolve_seconds * FPS) * rate)}
                >
                  <C />
                </CrossDissolveSlot>
              </Sequence>
            ))}
            <AbsoluteFill style={{zIndex: 50, pointerEvents: 'none'}}>
              <SimpleSubtitleBar cues={VISIBLE_SUBTITLES} />
            </AbsoluteFill>
            {traceCaptions && <CaptionTrace />}
          </AbsoluteFill>
        </FontGate>
      </RenderContext.Provider>
    );
  };

  const calculateMetadata: CalculateMetadataFunction<RenderProps> = ({props}) => {
    const fps = props.fps ?? FPS;
    const rate = fps / FPS;
    return {
      fps,
      durationInFrames: Math.round(script.total_frames * rate),
      width: W,
      height: H,
    };
  };

  const RemotionRoot: React.FC = () => (
    <Composition
      id={pipeline.project.composition}
      component={FilmComposition}
      durationInFrames={script.total_frames}
      fps={FPS}
      width={W}
      height={H}
      defaultProps={{fps: FPS, plateMode: 'mp4', plateDir: defaultPlateDir}}
      calculateMetadata={calculateMetadata}
    />
  );

  return {FilmComposition, calculateMetadata, RemotionRoot};
};
