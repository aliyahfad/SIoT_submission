"""Live L515 depth preview 
Run inside lidar-env:  python lidar_preview.py      press q to quit
Colours: blue = near, red = far (about 4 m). Black = no reading (too far, shiny, or sunlight).
"""
import cv2
import numpy as np
import pyrealsense2 as rs

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)   # depth only, modest resolution
profile = pipe.start(cfg)

scale = profile.get_device().first_depth_sensor().get_depth_scale()  # metres per raw unit (0.00025 on L515)
MAX_M = 4.0                                                          # distance that maps to full red

try:
    while True:
        depth = np.asanyarray(pipe.wait_for_frames().get_depth_frame().get_data())
        img = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255 / (MAX_M / scale)), cv2.COLORMAP_JET)
        img[depth == 0] = 0                                          # show missing pixels as black

        centre_m = depth[240, 320] * scale                           # distance at the crosshair
        cv2.drawMarker(img, (320, 240), (255, 255, 255))
        cv2.putText(img, f"centre: {centre_m:.2f} m", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("L515 depth  (q to quit)", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    pipe.stop()
    cv2.destroyAllWindows()