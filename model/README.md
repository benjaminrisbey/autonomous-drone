# The Air65 model

A model of the BETAFPV Air65 **Racing** in transparent blue with the clear canopy, a LAVA 260 mAh
battery and Gemfan 1219S propellers. It is written as a Blender script, so every size is a number
that can be changed.

```bash
blender --background --factory-startup --python model/air65.py -- OUT_DIR
blender --background OUT_DIR/air65.blend --python model/render.py -- OUT_DIR
```

The first makes `OUT_DIR/air65.blend`, and the two files the viewers load:
`src/air65/air65.glb` (31,442 triangles, for the browser) and `src/air65/air65.npy` (2,718, for the
thousand drones in Raylib). The second makes pictures, on the processor. Made with Blender 5.3.

## Sizes that are published

| Part | Size | Source |
|---|---|---|
| Between opposite motors | 65 mm | [Air65][air65], [frame][frame] |
| Duct, inside, at the rim | 34.9 mm | [frame][frame] |
| Duct wall, height | 4 mm | [frame][frame] |
| Frame, height | 14.5 mm | [frame][frame] |
| Flight controller's holes | 26 × 26 mm | [frame][frame], [flight controller][fc] |
| Motor's holes | 3 × M1.4 on a 6.6 mm circle | [frame][frame], [motor][motor] |
| Battery slot | 11.6 × 6.0 mm | [frame][frame] |
| Motor, 0702SE II | 9 mm across, 8.55 mm tall; shaft 1 mm × 4.2 mm | [motor][motor] |
| Propeller | 31 mm across | [propeller][prop] |
| Camera, C03 | 11 × 15 × 14 mm; lens 10 mm across | [camera][camera] |
| Battery | 54 × 11 × 6.5 mm | [battery][battery] |
| Flight controller's board | 0.8 mm thick | [flight controller][fc] |
| Canopy's tilt | 25° to 50° | [canopy][canopy] |

Another BETAFPV table gives the battery as 54.5 × 10 × 6 mm.

## Sizes that are not

- **Measured in pictures**: the frame's spokes, side bars, straps and pads, the duct's thickness,
  the propeller blades' outline, the canopy, the board's outline, the wires and the antenna.
  Drawn over BETAFPV's picture of the frame from above, the model's frame covers the same area to
  88 % (the shared part of all that either covers), and its outline is within 3 pixels of 787, or
  about 0.3 mm. Heights had no such picture to be checked against, so they are less certain.
- **Chosen**: the camera tilts 32°, which is what the simulator's camera does.
- **Estimated**: the centre of mass, 8.5 mm above the bottom of the frame. It is the model's origin.
- **Only alike**: the small parts on the circuit board are not a copy of the real layout.

Colours were matched to BETAFPV's pictures, so they depend on its lighting.

[air65]: https://betafpv.com/products/air65-brushless-whoop-quadcopter
[frame]: https://betafpv.com/products/air65-brushless-whoop-frame
[motor]: https://betafpv.com/products/0702-ii-brushless-motors
[camera]: https://betafpv.com/products/c03-fpv-micro-camera
[canopy]: https://betafpv.com/products/air-canopy
[fc]: https://betafpv.com/products/air-brushless-flight-controller
[prop]: https://betafpv.com/products/gemfan-1219s-3-blade-propellers-1-0mm-shaft
[battery]: https://betafpv.com/products/lava-1s-260mah-80c-battery-5pcs
