// SPIKE (throwaway, for docs/volume-compositor.md): can a pass of ours sample the depth that deck's
// opaque layers wrote, on the page's one WebGPU device? Three routes, one Deck each (remounted on
// switch), the same depth-writing `ParticleLayer` spheres in all of them:
//
// A  a deck Effect with `postRender` (deck's post-process hook);
// B  no effect: after deck's frame (`onAfterRender`), read the canvas framebuffer's depth texture;
// C  deck draws into a framebuffer of ours (`_framebuffer`, colour + depth), we put it on the canvas.
//
// For each it shows whether a depth texture was there, what the probe pass read from it, and the
// device's uncaptured validation errors.

import { type Effect, OrbitView, type OrbitViewState, type PostRenderOptions } from "@deck.gl/core";
import DeckGL from "@deck.gl/react";
import { ParticleLayer } from "@intraspatial/deck";
import type { Device, Framebuffer } from "@luma.gl/core";
import { useEffect, useMemo, useRef, useState } from "react";
import { GLOBAL_DEVICE_PROPS, useGlobalDevice } from "../deck/useGlobalDevice";
import { createDepthProbe, type DepthProbe } from "./depthProbe";

type Route = "A" | "B" | "C";
const ROUTES: Record<Route, string> = {
  A: "deck Effect with postRender",
  B: "after deck: canvas framebuffer's depth",
  C: "deck into our framebuffer (_framebuffer)",
};

const VIEW = new OrbitView({ id: "orbit", orbitAxis: "Y", fovy: 35 });
const START: OrbitViewState = { target: [0, 0, 0], rotationX: 25, rotationOrbit: 35, zoom: 5 };
const SIDE = 6;

/** A SIDE³ lattice of particle centres, 4 f32 each, centred on the origin. */
function lattice(device: GPUDevice): GPUBuffer {
  const data = new Float32Array(SIDE ** 3 * 4);
  let i = 0;
  for (let z = 0; z < SIDE; z++)
    for (let y = 0; y < SIDE; y++)
      for (let x = 0; x < SIDE; x++) {
        data.set([x - (SIDE - 1) / 2, y - (SIDE - 1) / 2, z - (SIDE - 1) / 2, 0], i);
        i += 4;
      }
  const buffer = device.createBuffer({
    label: "spike:lattice",
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

const gpuTexture = (fb: Framebuffer | null | undefined, which: "color" | "depth"): GPUTexture | null => {
  const view = which === "color" ? fb?.colorAttachments[0] : fb?.depthStencilAttachment;
  const handle: unknown = view?.texture.handle;
  return handle instanceof GPUTexture ? handle : null;
};

interface Report {
  depthFound: string;
  errors: string[];
}

export function DepthSpike() {
  const { device, status } = useGlobalDevice();
  const [route, setRoute] = useState<Route>("B");
  const [report, setReport] = useState<Report>({ depthFound: "–", errors: [] });
  const [probeText, setProbeText] = useState("–");
  const probe = useRef<DepthProbe | null>(null);
  const own = useRef<Framebuffer | null>(null);
  const [ownFb, setOwnFb] = useState<Framebuffer | null>(null);

  const points = useMemo(() => (device ? lattice(device) : null), [device]);

  // Uncaptured validation errors, per route.
  useEffect(() => {
    if (!device) return;
    setReport({ depthFound: "–", errors: [] });
    setProbeText("–");
    const onError = (e: Event) => {
      const message = e instanceof GPUUncapturedErrorEvent ? e.error.message : String(e);
      setReport((r) => (r.errors.length >= 6 ? r : { ...r, errors: [...r.errors, message.split("\n")[0] ?? message] }));
    };
    device.addEventListener("uncapturederror", onError);
    const timer = setInterval(() => {
      const r = probe.current?.result();
      setProbeText(r ? `${r.covered.toLocaleString()} px covered, depth ${r.near.toFixed(5)}–${r.far.toFixed(5)}` : "no reading");
    }, 500);
    return () => {
      device.removeEventListener("uncapturederror", onError);
      clearInterval(timer);
      probe.current?.destroy();
      probe.current = null;
      own.current?.destroy();
      own.current = null;
      setOwnFb(null);
    };
  }, [device, route]);

  const probeFor = (luma: Device): DepthProbe | null => {
    if (!device) return null;
    probe.current ??= createDepthProbe(device, luma.preferredColorFormat ?? navigator.gpu.getPreferredCanvasFormat());
    return probe.current;
  };

  // Route A: deck's post-process hook. Records what it is handed and puts deck's picture on screen.
  const effects = useMemo((): Effect[] => {
    if (route !== "A") return [];
    let luma: Device | null = null;
    const effect: Effect = {
      id: "spike-post",
      props: {},
      setup: ({ device: d }) => {
        luma = d;
      },
      preRender: () => {},
      postRender: (opts: PostRenderOptions) => {
        const depth = gpuTexture(opts.inputBuffer, "depth");
        const color = gpuTexture(opts.inputBuffer, "color");
        setReport((r) => ({
          ...r,
          depthFound: `inputBuffer: colour ${color?.format ?? "none"}, depth ${depth ? depth.format : "none (colour-only)"}`,
        }));
        const target = opts.target ?? null;
        const out = gpuTexture(target, "color");
        const p = luma ? probeFor(luma) : null;
        if (p && color && out) p.blit(color, out);
        return target;
      },
      cleanup: () => {},
    };
    return [effect];
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- spike: rebuilt per route only
  }, [route, device]);

  const layers = useMemo(
    () =>
      points
        ? [
            new ParticleLayer({
              id: `spike-particles-${route}`,
              positions: points,
              count: SIDE ** 3,
              radius: 0.38,
              colors: [[220, 225, 235, 255]],
            }),
          ]
        : [],
    // A new instance per route: each route remounts Deck, and a layer handed to a second Deck
    // brings the first one's finalised state with it.
    [points, route],
  );

  const onDeviceInitialized = (luma: Device) => {
    if (route !== "C") return;
    const [width, height] = luma.getDefaultCanvasContext().getDrawingBufferSize();
    const color = luma.createTexture({
      id: "spike:own-color",
      format: luma.preferredColorFormat,
      width,
      height,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    own.current = luma.createFramebuffer({
      id: "spike:own",
      width,
      height,
      colorAttachments: [color],
      depthStencilAttachment: "depth24plus",
    });
    setOwnFb(own.current);
  };

  const onBeforeRender = ({ device: luma }: { device: Device }) => {
    if (route !== "C" || !own.current) return;
    const [width, height] = luma.getDefaultCanvasContext().getDrawingBufferSize();
    own.current.resize({ width, height });
  };

  const onAfterRender = ({ device: luma }: { device: Device }) => {
    const p = probeFor(luma);
    if (!p) return;
    const canvas = luma.getDefaultCanvasContext().getCurrentFramebuffer();
    const screen = gpuTexture(canvas, "color");
    if (!screen) return;
    if (route === "B") {
      const depth = gpuTexture(canvas, "depth");
      setReport((r) =>
        r.depthFound.startsWith("canvas")
          ? r
          : { ...r, depthFound: `canvas framebuffer: depth ${depth ? `${depth.format}, usage ${depth.usage}` : "none"}` },
      );
      if (depth) p.run(depth, screen);
    } else if (route === "C" && own.current) {
      const color = gpuTexture(own.current, "color");
      const depth = gpuTexture(own.current, "depth");
      setReport((r) =>
        r.depthFound.startsWith("own")
          ? r
          : { ...r, depthFound: `own framebuffer: depth ${depth ? `${depth.format}, usage ${depth.usage}` : "none"}` },
      );
      if (color) p.blit(color, screen);
      if (depth) p.run(depth, screen);
    }
  };

  return (
    <div>
      <h2 className="page">Depth after deck — spike</h2>
      <p className="page prototype">
        <strong>Prototype.</strong> Throwaway spike for the volume compositor note: can a pass of ours read the depth deck's opaque layers
        wrote? Where it can, the left half of the picture is tinted by that depth (yellow near, blue far).
      </p>
      <div className="row">
        {(Object.keys(ROUTES) as Route[]).map((r) => (
          <button type="button" key={r} className={r === route ? "chip on" : "chip"} onClick={() => setRoute(r)}>
            {r}: {ROUTES[r]}
          </button>
        ))}
      </div>
      <div className="deck-canvas" style={{ marginTop: 10 }}>
        {device && (
          <DeckGL
            key={route}
            views={VIEW}
            initialViewState={START}
            controller
            _animate
            layers={layers}
            effects={effects}
            deviceProps={GLOBAL_DEVICE_PROPS}
            _framebuffer={route === "C" ? ownFb : null}
            onDeviceInitialized={onDeviceInitialized}
            onBeforeRender={onBeforeRender}
            onAfterRender={onAfterRender}
          />
        )}
      </div>
      <dl id="spike-report" className="status">
        <dt>route</dt>
        <dd>
          {route}: {ROUTES[route]}
        </dd>
        <dt>depth</dt>
        <dd>{report.depthFound}</dd>
        <dt>probe</dt>
        <dd>{probeText}</dd>
        <dt>errors</dt>
        <dd>{report.errors.length ? report.errors.map((e) => <div key={e}>{e}</div>) : "none"}</dd>
      </dl>
      <div className="hint">{status}</div>
    </div>
  );
}
