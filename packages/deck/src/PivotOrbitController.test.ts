// The pivot controller's one promise: while the scene is turned, the picked point stays on the
// pixel where the drag began. Checked against deck's own OrbitViewport, with deck's plain
// OrbitController beside it to show the difference.
import { OrbitController, OrbitViewport } from "@deck.gl/core";
import { describe, expect, it } from "vite-plus/test";
import { anchorUnder, nearestPoint, PivotOrbitController } from "./PivotOrbitController";

const VIEW = { width: 800, height: 600, target: [0, 0, 0] as [number, number, number], zoom: 4, rotationX: 20, rotationOrbit: 30 };
const makeViewport = (props: Record<string, unknown>) => new OrbitViewport({ orbitAxis: "Y", fovy: 35, ...props });

/** A controller, with stand-ins for deck's timeline and event manager, which these tests never reach. */
function controllerOf<C extends typeof OrbitController>(Controller: C): InstanceType<C> {
  const opts = {
    timeline: { addChannel: () => 0, removeChannel() {}, getTime: () => 0 },
    eventManager: { on() {}, off() {}, watch() {}, unwatch() {} },
    onViewStateChange() {},
    onStateChange() {},
    makeViewport,
  } as object as ConstructorParameters<typeof OrbitController>[0];
  return new Controller(opts) as InstanceType<C>;
}

/** A controller's state, built the way deck builds it, with the pivot picker in its options. */
function stateOf(Controller: typeof OrbitController, pivot: number[] | null) {
  const controller = controllerOf(Controller);
  const options = { ...VIEW, makeViewport, pickPivot: () => pivot };
  return new controller.ControllerState(options);
}

/** Rotate by dragging from `from` to `to`, and say where `point` ends up on screen. */
function dragAndProject(
  Controller: typeof OrbitController,
  point: number[],
  pivot: number[] | null,
  from: [number, number],
  to: [number, number],
) {
  const end = stateOf(Controller, pivot).rotateStart({ pos: from }).rotate({ pos: to });
  const props = end.getViewportProps();
  return { pixel: makeViewport(props).project(point), props };
}

describe("PivotOrbitController", () => {
  // Off-centre and off the target's depth: the case a fixed-target orbit gets wrong.
  const point = [6, -3, 4];
  const home = makeViewport(VIEW).project(point);
  const moved = (pixel: number[]) => Math.hypot(pixel[0]! - home[0]!, pixel[1]! - home[1]!);

  it("keeps the pivot where it is on screen, wherever the drag is made", () => {
    // Once grabbing the point itself, once dragging far from it (a tracked object).
    for (const from of [[home[0]!, home[1]!] as [number, number], [120, 500] as [number, number]]) {
      const { pixel, props } = dragAndProject(PivotOrbitController, point, point, from, [from[0] + 140, from[1] - 60]);
      expect(moved(pixel)).toBeLessThan(0.01);
      // It did turn, and it moved the target to do it.
      expect(props.rotationOrbit).not.toBe(VIEW.rotationOrbit);
      expect(Math.hypot(...props.target!)).toBeGreaterThan(0.1);
    }
  });

  it("is deck's own orbit when there is no pivot", () => {
    const from: [number, number] = [home[0]!, home[1]!];
    const to: [number, number] = [from[0] + 140, from[1] - 60];
    const plain = dragAndProject(OrbitController, point, null, from, to);
    const unpicked = dragAndProject(PivotOrbitController, point, null, from, to);
    expect(unpicked.props).toEqual(plain.props);
    // And deck's own orbit lets the point slide away.
    expect(moved(plain.pixel)).toBeGreaterThan(5);
  });

  it("still has its picker in a state built from another, as a pinch does", () => {
    // deck's pinch start is zoomStart().rotateStart(): the second state is made from the first.
    const state = stateOf(PivotOrbitController, point)
      .zoomStart({ pos: [10, 10] })
      .rotateStart({ pos: [10, 10] });
    expect(state.getState()).toMatchObject({ startRotatePivot: point });
  });

  it("picks the pivot where the button went down, not where deck saw a drag", () => {
    const asked: number[][] = [];
    const controller = controllerOf(PivotOrbitController);
    const getPivot = (pos: [number, number]) => {
      asked.push(pos);
      return point;
    };
    // As a view's `controller` prop reaches it: the pickers ride along with deck's own props.
    const props = { ...VIEW, id: "orbit", x: 10, y: 20, getPivot };
    controller.setProps(props);
    // deck's panstart: at (310, 220) on the page, 12 px right of and 5 px above the press.
    const panstart = {
      type: "panstart",
      offsetCenter: { x: 310, y: 220 },
      deltaX: 12,
      deltaY: -5,
      srcEvent: {},
      leftButton: true,
      stopPropagation() {},
    };
    controller.handleEvent(panstart as object as Parameters<typeof controller.handleEvent>[0]);
    expect(asked).toEqual([[288, 205]]);
  });

  it("picks where the button went down under a CSS scale too", () => {
    const asked: number[][] = [];
    const controller = controllerOf(PivotOrbitController);
    const getPivot = (pos: [number, number]) => {
      asked.push(pos);
      return point;
    };
    const props = { ...VIEW, id: "orbit", x: 0, y: 0, getPivot };
    controller.setProps(props);
    // A canvas drawn at twice its size: mjolnir halves the position (client 220 → 110) but gives
    // the distance moved in client pixels (20, so the press was at client 200, i.e. 100).
    const rootElement = { offsetWidth: 400, offsetHeight: 300, getBoundingClientRect: () => ({ width: 800, height: 600 }) };
    const panstart = {
      type: "panstart",
      offsetCenter: { x: 110, y: 60 },
      deltaX: 20,
      deltaY: -10,
      rootElement,
      srcEvent: {},
      leftButton: true,
      stopPropagation() {},
    };
    controller.handleEvent(panstart as object as Parameters<typeof controller.handleEvent>[0]);
    expect(asked).toEqual([[100, 65]]);
  });

  it("forgets the pivot when the drag ends", () => {
    const state = stateOf(PivotOrbitController, point).rotateStart({ pos: [10, 10] });
    expect(state.getState()).toMatchObject({ startRotatePivot: point });
    expect(state.rotateEnd().getState()).toMatchObject({ startRotatePivot: null, startRotatePivotPixel: null });
  });
});

describe("nearestPoint", () => {
  // Screen position is x, y; depth is z: an identity "viewport".
  const flat = { project: (p: number[]) => p };
  const positions = new Float32Array([0, 0, 0.5, 0, 100, 0, 0.5, 0, 103, 0, 0.1, 0, 400, 400, 0, 0]);

  it("picks the nearest on screen, and the nearer to the camera among close rivals", () => {
    expect(nearestPoint(positions, [2, 1], flat)?.index).toBe(0);
    // Points 1 and 2 are both within a pixel or so of the pointer: 2 is in front.
    expect(nearestPoint(positions, [101.5, 0], flat)?.index).toBe(2);
  });

  it("picks nothing beyond the reach, and honours skip", () => {
    expect(nearestPoint(positions, [250, 250], flat)).toBeNull();
    expect(nearestPoint(positions, [101.5, 0], flat, { skip: (i) => i === 2 })?.index).toBe(1);
    expect(nearestPoint(positions, [2, 1], flat, { count: 0 })).toBeNull();
  });

  it("never picks a point behind the camera, though deck gives it a place on screen", () => {
    const viewport = makeViewport({ ...VIEW, rotationX: 0, rotationOrbit: 0 });
    // The camera is about 59 units out along z. This point is behind it and projects to the centre.
    const behind = [0, 0, 120];
    const [x, y, depth] = viewport.project(behind);
    expect([Math.round(x!), Math.round(y!)]).toEqual([400, 300]);
    expect(depth).toBeGreaterThan(1);
    const visible = [3, 0, 0];
    const hit = nearestPoint(new Float32Array([...behind, 0, ...visible, 0]), [400, 300], viewport, { maxPixels: 200 });
    expect(hit?.index).toBe(1);
    expect(nearestPoint(new Float32Array([...behind, 0]), [400, 300], viewport)).toBeNull();
  });
});

describe("anchorUnder", () => {
  it("gives the point under the pointer at the nearest point's depth, not the point itself", () => {
    const viewport = makeViewport(VIEW);
    const molecule = [6, -3, 4];
    const [mx, my, depth] = viewport.project(molecule);
    // The pointer is 30 pixels to the left of the molecule.
    const pointer: [number, number] = [mx! - 30, my!];
    const anchor = anchorUnder(new Float32Array([...molecule, 0]), pointer, viewport, { maxPixels: 40 });
    const [ax, ay, ad] = viewport.project(anchor!);
    expect(Math.hypot(ax! - pointer[0], ay! - pointer[1])).toBeLessThan(0.01);
    expect(Math.abs(ad! - depth!)).toBeLessThan(1e-6);
    expect(anchorUnder(new Float32Array([...molecule, 0]), [mx! - 300, my!], viewport, { maxPixels: 40 })).toBeNull();
  });
});
