import React, {useEffect, useLayoutEffect, useRef, useState} from 'react';
import {
  AbsoluteFill,
  Freeze,
  Img,
  OffthreadVideo,
  cancelRender,
  continueRender,
  delayRender,
  staticFile,
  useCurrentFrame,
} from 'remotion';
import type {FilmClock} from './clock';
import type {PipelineConfig, PipelineScene, ResolvedRenderContext} from './renderContext';
import type {NarrationLike, SubtitleCue, TimelineLike} from './timing';

const DEFAULT_FONT_FACES = [
  '500 28px "Inter Variable"',
  '600 28px "Inter Variable"',
  '700 34px "Inter Variable"',
  '800 96px "Inter Variable"',
];

export type OverlayTheme = {
  W: number;
  H: number;
  SANS: string;
  TEXT_SHADOW: string;
  COLORS: {
    void: string;
    grid: string;
    white: string;
    muted: string;
    amber: string;
    emerald: string;
    [key: string]: string;
  };
  easeInOut: (t: number) => number;
  rise: (f: number, start: number, dur?: number, easing?: (t: number) => number) => number;
  fall: (f: number, start: number, dur?: number, easing?: (t: number) => number) => number;
};

type PlateProps = {
  baseDir?: string;
  opacity?: number;
  startFrom?: number;
  endAt?: number;
  playbackRate?: number;
  muted?: boolean;
};

type ViewEdge = {event: string; offset_sec?: number};
type ViewSpec = {start: ViewEdge | null; end: ViewEdge | null; travel?: object};

export const createOverlays = <T extends TimelineLike, N extends NarrationLike>({
  pipeline,
  script,
  coverage,
  timing,
  clock,
  timingHelpers,
  renderContext,
  theme,
  fontFaces = DEFAULT_FONT_FACES,
  cueRightMargin = {},
}: {
  pipeline: PipelineConfig;
  script: N;
  coverage: Record<string, readonly ViewSpec[]>;
  timing: T;
  clock: FilmClock;
  timingHelpers: {
    seconds: (n: number) => number;
    smooth: (t: number) => number;
    reveal: (f: number, at: number, span?: number) => number;
    visible: (f: number, start: number, end: number, ramp?: number) => number;
  };
  renderContext: {
    findScene: (sceneId: string) => {index: number; scene: PipelineScene};
    useRenderContext: () => ResolvedRenderContext;
  };
  theme: OverlayTheme;
  fontFaces?: readonly string[];
  cueRightMargin?: Record<string, number>;
}) => {
  const {useRate, useTick, sceneSpan} = clock;
  const {seconds, smooth, reveal, visible} = timingHelpers;
  const {findScene, useRenderContext} = renderContext;
  const {W, H, COLORS, SANS, TEXT_SHADOW, easeInOut, fall} = theme;

  type SceneKey = keyof T['motion'] & string;
  type VoiceKey = keyof T['voice'] & string;
  type BoundPlate = PlateProps & {sceneId: SceneKey};

  const FontGate: React.FC<{children: React.ReactNode}> = ({children}) => {
    const [handle] = useState(() => delayRender('Loading fonts'));
    useEffect(() => {
      Promise.all(fontFaces.map((face) => document.fonts.load(face)))
        .then(() => document.fonts.ready)
        .then(() => continueRender(handle))
        .catch(() => continueRender(handle));
    }, [handle]);
    return <>{children}</>;
  };

  const EngineeringGrid: React.FC<{opacity?: number}> = ({opacity = 1}) => (
    <AbsoluteFill style={{backgroundColor: COLORS.void, opacity, pointerEvents: 'none'}}>
      <svg width={W} height={H} style={{position: 'absolute', inset: 0}}>
        <defs>
          <pattern id="minor-grid" width="20" height="20" patternUnits="userSpaceOnUse">
            <path d="M 20 0 L 0 0 0 20" fill="none" stroke={COLORS.grid} strokeWidth="0.6" strokeOpacity="0.3" />
          </pattern>
          <pattern id="major-grid" width="100" height="100" patternUnits="userSpaceOnUse">
            <rect width="100" height="100" fill="url(#minor-grid)" />
            <path d="M 100 0 L 0 0 0 100" fill="none" stroke={COLORS.grid} strokeWidth="1.2" strokeOpacity="0.85" />
          </pattern>
          <radialGradient id="grid-fade" cx="50%" cy="50%" r="68%">
            <stop offset="0%" stopColor={COLORS.void} stopOpacity="0" />
            <stop offset="72%" stopColor={COLORS.void} stopOpacity="0.38" />
            <stop offset="100%" stopColor={COLORS.void} stopOpacity="0.94" />
          </radialGradient>
        </defs>
        <rect width={W} height={H} fill="url(#major-grid)" />
        <rect width={W} height={H} fill="url(#grid-fade)" />
      </svg>
    </AbsoluteFill>
  );

  const cutMap = new Map(
    script.scenes.map(({id, duration_frames}, index) => {
      const views: readonly ViewSpec[] = coverage[id] ?? [];
      const timed = pipeline.scenes[index]?.cut_events ?? [];
      const local = (key: string) => {
        const ev = timing.events[key];
        if (ev?.sceneId !== id) throw new Error('Camera event in wrong scene: ' + key);
        return ev.local;
      };
      const anchors = timed.map(local);
      for (const view of views) {
        if (view.travel) continue;
        for (const edge of [view.start, view.end]) {
          if (edge) anchors.push(local('a' + index + '.' + edge.event) + seconds(edge.offset_sec ?? 0));
        }
      }
      return [id, [...new Set(anchors.filter((t) => t > 0 && t < duration_frames))]];
    }),
  );

  const PreviewPlate: React.FC<PlateProps & {filename: string}> = ({
    filename,
    baseDir = 'plates',
    opacity = 1,
    startFrom,
    endAt,
    playbackRate = 1,
    muted = true,
  }) => {
    const src = staticFile(`${baseDir}/${filename}`);
    const [available, setAvailable] = useState<boolean | null>(null);
    const [handle] = useState(() => delayRender(`Probing plate ${baseDir}/${filename}`));

    useEffect(() => {
      let cancelled = false;
      fetch(src, {method: 'HEAD'})
        .then((res) => {
          if (!cancelled) setAvailable(res.ok);
        })
        .catch(() => {
          if (!cancelled) setAvailable(false);
        });
      return () => {
        cancelled = true;
      };
    }, [src]);

    useEffect(() => {
      if (available !== null) {
        continueRender(handle);
      }
    }, [available, handle]);

    return (
      <AbsoluteFill style={{backgroundColor: COLORS.void, opacity}}>
        {available === false && <EngineeringGrid opacity={0.96} />}
        {available ? (
          <OffthreadVideo
            src={src}
            startFrom={startFrom}
            endAt={endAt}
            playbackRate={playbackRate}
            muted={muted}
            style={{width: '100%', height: '100%', objectFit: 'cover'}}
          />
        ) : null}
      </AbsoluteFill>
    );
  };

  const PlateFrame: React.FC<BoundPlate> = ({sceneId, ...props}) => {
    const rate = useRate();
    const frame = useCurrentFrame();
    const {index: act, scene} = findScene(sceneId);
    const {plateMode, plateDir} = useRenderContext();
    if (plateMode === 'mp4') {
      return (
        <PreviewPlate
          {...props}
          filename={scene.plate}
          baseDir={props.baseDir ?? plateDir}
          startFrom={props.startFrom !== undefined ? Math.round(props.startFrom * rate) : undefined}
          endAt={props.endAt !== undefined ? Math.round(props.endAt * rate) : undefined}
        />
      );
    }
    const index = frame + Math.round((props.startFrom ?? 0) * rate);
    const last = scene.hold_end
      ? sceneSpan(script.scenes[act].start_frame, script.scenes[act].duration_frames, rate) - 1
      : Infinity;
    const key = String(Math.min(index, last)).padStart(5, '0');
    return (
      <AbsoluteFill style={{opacity: props.opacity ?? 1}}>
        <Img
          src={staticFile([plateDir, act, key + '.png'].join('/'))}
          style={{width: '100%', height: '100%', objectFit: 'cover'}}
        />
      </AbsoluteFill>
    );
  };

  const PlateLayer: React.FC<BoundPlate> = (props) => {
    const rate = useRate();
    const frame = useCurrentFrame();
    const span = seconds(pipeline.transitions.shot_dissolve_seconds) * rate;
    const cut = cutMap
      .get(props.sceneId)
      ?.map((t) => Math.ceil(t * rate - 1e-7))
      .find((n) => Math.abs(frame + 0.5 - n) < span / 2);
    if (cut === undefined || props.startFrom) return <PlateFrame {...props} />;
    const arriving = frame >= cut;
    const weight = smooth(0.5 + (frame + 0.5 - cut) / span);
    const softness = 4 * weight * (1 - weight);
    const layer = <PlateFrame {...props} opacity={1} />;
    const edge = <Freeze frame={arriving ? cut - 1 : cut}>{layer}</Freeze>;
    return (
      <AbsoluteFill style={{opacity: props.opacity ?? 1, overflow: 'hidden'}}>
        <AbsoluteFill
          style={{
            filter: 'blur(' + W * 0.0026 * softness + 'px)',
            transform: 'scale(' + (1 + 0.014 * softness) + ')',
          }}
        >
          {arriving ? edge : layer}
          <AbsoluteFill style={{opacity: weight}}>{arriving ? layer : edge}</AbsoluteFill>
        </AbsoluteFill>
      </AbsoluteFill>
    );
  };

  const TitleScrim: React.FC<{opacity?: number; side?: 'left' | 'right'}> = ({
    opacity = 1,
    side = 'left',
  }) => {
    const right = side === 'right';
    return (
      <AbsoluteFill
        style={{
          pointerEvents: 'none',
          opacity,
          background: right
            ? 'linear-gradient(180deg, rgba(6,12,18,.90), rgba(6,12,18,.78) 19%, transparent 39%)'
            : 'linear-gradient(180deg, rgba(6,12,18,.87), rgba(6,12,18,.76) 12%, transparent 31%)',
          maskImage: right
            ? 'linear-gradient(270deg, black 23%, rgba(0,0,0,.86) 29%, transparent 46%)'
            : 'linear-gradient(90deg, black 21%, rgba(0,0,0,.88) 26%, transparent 43%)',
        }}
      />
    );
  };

  const ActEyebrow: React.FC<{
    text: string;
    color?: string;
    start?: number;
    exitAt?: number;
    exitDur?: number;
    x?: number;
    y?: number;
  }> = ({text, color = COLORS.muted, start = 6, exitAt, exitDur = 10, x = 72, y = 54}) => {
    const f = useTick();
    const enter = reveal(f, start);
    const exit = exitAt !== undefined ? fall(f, exitAt, exitDur, easeInOut) : 1;
    const op = enter * exit;
    if (op <= 0.01) return null;
    const settled = enter >= 1 && exit >= 1;
    const dy = (1 - enter) * 8;
    return (
      <div
        style={{
          position: 'absolute',
          left: x,
          top: y,
          fontFamily: SANS,
          fontSize: 29,
          fontWeight: 650,
          letterSpacing: '0.067em',
          textTransform: 'uppercase',
          color,
          textShadow: TEXT_SHADOW,
          opacity: op,
          transform: settled ? 'none' : `translateY(${dy}px)`,
          pointerEvents: 'none',
          whiteSpace: 'nowrap',
        }}
      >
        {text}
      </div>
    );
  };

  const TitleLine: React.FC<{cue: VoiceKey; children: string}> = ({cue, children}) => {
    const f = useTick();
    const words = timing.voice[cue].tokens;
    const spoken = f >= words[0].localStart - 1e-7 && f < words[words.length - 1].localEnd - 1e-7;
    return (
      <span data-title="true" data-caption={spoken ? cue : undefined}>
        {children}
      </span>
    );
  };

  const accented = new Set(
    Object.values(timing.events).flatMap((event) => ('word_frame' in event && event.word_frame !== undefined ? [event.word_frame] : [])),
  );
  const captionKeywords = new Map(
    timing.subtitles.map((line) => [
      line.id,
      line.tokens.filter((t) => accented.has(t.start_frame)).map((t) => t.word),
    ]),
  );

  const CaptionTrace: React.FC = () => {
    const frame = useCurrentFrame();
    const marker = useRef<HTMLSpanElement>(null);
    useLayoutEffect(() => {
      const parent = marker.current?.parentElement;
      if (!parent) return;
      const elements = Array.from(parent.querySelectorAll<HTMLElement>('[data-caption]'));
      if (!elements.length) return;
      const id = elements[0].dataset.caption;
      const role = elements[0].dataset.title ? 'title' : 'caption';
      const keywords = role === 'caption' ? captionKeywords.get(id ?? '') : [];
      if (
        !id ||
        !keywords ||
        elements.some((el) => el.dataset.caption !== id || el.childElementCount !== keywords.length) ||
        (role === 'caption' && elements.length !== 1)
      ) {
        throw new Error('Unstable or overlapping caption on frame ' + frame);
      }
      const text = elements.map((el) => el.textContent?.trim()).join(' ');
      let active = true;
      let timer: number | undefined;
      const handle = delayRender('Measuring the complete caption');
      const measure = (attempt: number) => {
        if (!active) return;
        const bounds = parent.getBoundingClientRect();
        const ink = elements.map((el) => el.getBoundingClientRect());
        if (!bounds.width || !bounds.height || ink.some((rect) => !rect.width || !rect.height)) {
          if (attempt > 90) return cancelRender(new Error('No caption bounds on ' + frame));
          timer = window.setTimeout(() => measure(attempt + 1), 16);
          return;
        }
        const left = Math.min(...ink.map((rect) => rect.left));
        const top = Math.min(...ink.map((rect) => rect.top));
        const right = Math.max(...ink.map((rect) => rect.right));
        const bottom = Math.max(...ink.map((rect) => rect.bottom));
        const box = [
          (left - bounds.left) / bounds.width,
          (top - bounds.top) / bounds.height,
          (right - left) / bounds.width,
          (bottom - top) / bounds.height,
        ].map((v) => +v.toFixed(6));
        const alpha = elements.map((el) => {
          const type = getComputedStyle(el);
          if (role === 'caption' && (type.color !== 'rgb(244, 245, 246)' || type.fontWeight !== '550')) {
            throw new Error('Subtitle styling changed within a phrase at ' + frame);
          }
          Array.from(el.children).forEach((child, index) => {
            const style = getComputedStyle(child);
            if (
              child.tagName !== 'STRONG' ||
              child.childElementCount ||
              child.textContent !== keywords[index] ||
              style.color !== type.color ||
              style.fontWeight !== '680' ||
              style.opacity !== '1'
            ) {
              throw new Error('Unexpected caption emphasis at ' + frame);
            }
          });
          let opacity = 1;
          for (let node: HTMLElement | null = el; node && node !== parent; node = node.parentElement) {
            opacity *= Number(getComputedStyle(node).opacity);
          }
          return opacity;
        });
        const opacity = +Math.min(...alpha).toFixed(6);
        console.log('CAPTION_TRACE ' + JSON.stringify({frame, id, text, box, opacity, role}));
        active = false;
        continueRender(handle);
      };
      document.fonts.ready.then(() => measure(0)).catch(cancelRender);
      return () => {
        window.clearTimeout(timer);
        if (active) continueRender(handle);
        active = false;
      };
    }, [frame]);
    return <span ref={marker} hidden />;
  };

  const SimpleSubtitleBar: React.FC<{cues?: readonly SubtitleCue[]}> = ({cues = timing.subtitles}) => {
    const f = useTick();
    const centre = f + 0.5 / useRate();
    const active = cues.find((c) => f >= c.startFrame - 1e-7 && f < c.endFrame + 1 - 1e-7);
    if (!active) return null;
    const fade = seconds(pipeline.subtitles.phrase_fade_seconds);
    const first = active.tokens[0],
      last = active.tokens[active.tokens.length - 1];
    const enter = smooth((centre - active.startFrame) / fade);
    const exit = smooth((active.endFrame + 1 - centre) / fade);
    const spoken = f >= first.start_frame - 1e-7 && f < last.end_frame - 1e-7;
    const rightMargin = cueRightMargin[active.cueId] ?? 0;
    return (
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: rightMargin ? W * rightMargin : 0,
          bottom: H * 0.033,
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
          pointerEvents: 'none',
          opacity: enter * exit,
          paddingInline: W * 0.036,
        }}
      >
        <div
          style={{
            backgroundColor: 'rgba(8,15,22,.82)',
            padding: '7px 19px 8px',
            borderRadius: 6,
            fontFamily: SANS,
            fontSize: 38,
            lineHeight: 1.23,
            letterSpacing: '-.012em',
            fontWeight: 550,
            color: '#F4F5F6',
            textAlign: 'center',
            textWrap: 'balance',
            textShadow: '0 1px 5px rgba(0,0,0,.48)',
          }}
        >
          <span data-caption={spoken ? active.id : undefined}>
            {captionKeywords.get(active.id)?.length
              ? active.tokens.map((token, i) => (
                  <React.Fragment key={token.start_frame}>
                    {i > 0 ? ' ' : null}
                    {accented.has(token.start_frame) ? (
                      <strong style={{fontWeight: 680}}>{token.word}</strong>
                    ) : (
                      token.word
                    )}
                  </React.Fragment>
                ))
              : active.text}
          </span>
        </div>
      </div>
    );
  };

  const ShotCue: React.FC<{
    text: string;
    from: number;
    until: number;
    tone?: 'neutral' | 'alert' | 'good' | 'bad';
  }> = ({text, from, until, tone = 'neutral'}) => {
    const f = useTick();
    const enter = reveal(f, from);
    const opacity = visible(f, from, until);
    if (opacity <= 0.001) return null;
    return (
      <div
        style={{
          position: 'absolute',
          left: 72,
          top: 104,
          fontFamily: SANS,
          fontSize: 46,
          lineHeight: 1.12,
          fontWeight: 650,
          letterSpacing: '-0.025em',
          opacity,
          textShadow: TEXT_SHADOW,
          color: {neutral: COLORS.white, alert: COLORS.amber, good: COLORS.emerald, bad: '#FF9289'}[tone],
          transform: enter === 1 ? 'none' : `translateY(${8 * (1 - enter)}px)`,
        }}
      >
        {text}
      </div>
    );
  };

  return {
    FontGate,
    EngineeringGrid,
    PlateLayer,
    TitleScrim,
    ActEyebrow,
    TitleLine,
    CaptionTrace,
    SimpleSubtitleBar,
    ShotCue,
  };
};
