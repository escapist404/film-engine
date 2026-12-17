import {createContext, useContext} from 'react';

export type PlateMode = 'mp4' | 'png';

export type RenderProps = {
  fps?: number;
  plateMode?: PlateMode;
  plateDir?: string;
  traceCaptions?: boolean;
};

export type ResolvedRenderContext = {
  plateMode: PlateMode;
  plateDir: string;
};

export type PipelineScene = {
  id: string;
  component: string;
  plate: string;
  hold_end?: boolean;
  cut_events?: readonly string[];
  enter_overlap?: number;
  exit_overlap?: number;
  lead_in_frames?: number;
  bridge_to_next?: {lead_frames: number; fade_frames: number};
  plate_end_frames?: number | {file: string; key: string};
};

export type PipelineConfig = {
  project: {
    name: string;
    composition: string;
    canvas: {width: number; height: number};
    defaults?: {width?: number; height?: number; fps?: number};
  };
  paths: {
    public_dir: string;
    plates_dir: string;
    audio_mix: string;
    [key: string]: string;
  };
  transitions: {
    default_overlap_frames: number;
    dissolve_seconds: number;
    shot_dissolve_seconds: number;
  };
  subtitles: {
    title_cue_ids: readonly string[];
    phrase_fade_seconds: number;
  };
  scenes: readonly PipelineScene[];
};

export const createRenderContext = <T extends PipelineConfig>(pipeline: T) => {
  const PIPELINE = pipeline;
  const PIPELINE_SCENES = pipeline.scenes as readonly PipelineScene[];

  const findScene = (sceneId: string): {index: number; scene: PipelineScene} => {
    const index = PIPELINE_SCENES.findIndex((s) => s.id === sceneId);
    if (index < 0) {
      throw new Error(`Unknown pipeline scene "${sceneId}"`);
    }
    return {index, scene: PIPELINE_SCENES[index]};
  };

  const pub = `${pipeline.paths.public_dir.replace(/\/+$/, '')}/`;
  const plates = pipeline.paths.plates_dir;
  const defaultPlateDir = plates.startsWith(pub) ? plates.slice(pub.length) : plates;

  const RenderContext = createContext<ResolvedRenderContext>({
    plateMode: 'mp4',
    plateDir: defaultPlateDir,
  });

  const useRenderContext = () => useContext(RenderContext);

  return {
    PIPELINE,
    PIPELINE_SCENES,
    findScene,
    RenderContext,
    useRenderContext,
    defaultPlateDir,
  };
};
