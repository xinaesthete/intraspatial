---
"@intraspatial/deck": minor
---

A volume compositor (ADR-0025): translucent volumes drawn over deck in one march after each frame,
ended by deck's opaque depth. `VolumeCompositor` draws up to four dense fields as nested shells and
one multiscale image (`BrickAtlas`, up to four channels) as glow, with a lower-resolution preview,
empty and dark bricks skipped, and a step sized to the brick at each point. `DeckVolumeCompositor`
wires it to a Deck: frames, preview while moving, and the point under the pointer for picking and
`PivotOrbitController`. `leftOut` reports what a draw had no room for. `scatter` (with `light`) lets light through the shells as if they were wax: thin parts glow, thick ones darken.

`PivotOrbitController` turns about the point under the pointer where the button went down, not
where the drag was recognised.
