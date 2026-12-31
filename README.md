# Adaptive matrix headlight

A headlight prototype that dims only the part of the beam facing other vehicles, and keeps the rest of the road lit.

A camera feed is split into left, center and right zones. YOLOv8 finds vehicles and OpenCV finds bright lights. The state of each zone goes over serial to an STM32, which drives a 3 x 3 LED matrix.

## Files

- `AdaptiveHeadlight/fast_prototype.py`: detection only, shown on screen
- `AdaptiveHeadlight/prototype_with_stm32.py`: sends the zones to the STM32 over serial
- `AdaptiveHeadlight/prototype_with_wokwi.py`: sends the zones to a Wokwi simulation
- `AdaptiveHeadlight/presentation_matrix.py`: the full matrix demo
- `STM32_MatrixHeadlight/`: the code that runs on the STM32

## Run it

```bash
pip install ultralytics opencv-python numpy pyserial websocket-client
python AdaptiveHeadlight/fast_prototype.py
```

You need a webcam. For the hardware version, set `stm32_port` in the script to your board's port first.
