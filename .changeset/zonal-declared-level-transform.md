---
"intraspatial": minor
---

`zonalStatsTiled` places a coarse pyramid level by its declared transform, scale and translation,
instead of by the ratio of its dims to level 0's (9 / 4 = 2.25 where the multiscales say 2, and any
translation lost). `Multiscale` gains optional `levelTransforms` (level-L array → level-0 array per
level, `undefined` where a level declares nothing), which `levelTransformsFromNgff` reads from
OME-NGFF `multiscales` metadata. `levelToLevel0(ms, level)` returns the declared transform, or the
dims ratio with no translation when there is none, so a store that declares nothing keeps today's
placement. `zonalStatsTiled` takes an optional `levelTransform` override, and refuses polygon
regions over sources placed differently at the level. Level 0 is always the identity.
`chunkArrayBox` (tile selection and rendering) still places levels by the dims ratio.
