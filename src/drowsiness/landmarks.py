"""MediaPipe FaceMesh indices used by the analyzers (468 points plus iris)."""

from __future__ import annotations

# Six points per eye in EAR order: corners first, then the upper and lower pairs.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (263, 387, 385, 362, 380, 373)

# Inner-lip vertical pairs and mouth corners used by the Mouth Aspect Ratio.
MOUTH_VERTICAL_PAIRS = ((13, 14), (82, 87), (312, 317))
MOUTH_CORNERS = (78, 308)

# Points used for head pose estimation with solvePnP.
HEAD_POSE_INDICES = (1, 152, 33, 263, 61, 291)
