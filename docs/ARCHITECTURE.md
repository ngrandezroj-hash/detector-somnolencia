# Arquitectura

## Objetivos de diseño

1. **Núcleo independiente de la interfaz**: los algoritmos se ejecutan y se
   prueban sin cámara, sin ventana y sin sonido.
2. **Modularidad pragmática**: módulos con una responsabilidad clara, sin capas
   empresariales ni microservicios.
3. **Configuración centralizada**: ningún umbral disperso por el código.
4. **Trazabilidad**: cada estado se explica con una lista de razones.
5. **Privacidad por diseño**: no se almacenan imágenes ni video.
6. **Preparado para separar captura y procesamiento** en un futuro despliegue
   cliente/servidor.

## Capas

```text
┌──────────────────────────── app/ (E/S y presentación) ────────────────────────────┐
│  main.py        bucle en vivo, teclado, ciclo de calibración, simulación, sesión  │
│  interface.py   dibujo OpenCV: malla, HUD, banner de alerta                       │
│  calibration_panel.py  panel de calibración: textos, comprobaciones y dibujo      │
└───────────────────────────────────────▲───────────────────────────────────────────┘
                                        │ DrowsinessReport, EyeMetrics, HeadPose...
┌───────────────────────────────────────┴───────────────────────────────────────────┐
│                         src/drowsiness (núcleo, sin UI)                           │
│                                                                                   │
│  camera.py            CameraSource (protocolo) + OpenCVCamera                     │
│  face_detector.py     FaceDetector + MediaPipeFaceDetector + NullFaceDetector     │
│  landmarks.py         índices FaceMesh compartidos                                │
│  metrics.py           EAR, MAR, PERCLOS y frecuencia de parpadeo (funciones puras)│
│  eye_analyzer.py      umbral EAR, calibración, clasificación abierto/cerrado      │
│  mouth_analyzer.py    MAR y bostezos sostenidos                                   │
│  head_pose.py         solvePnP + EMA + referencia neutra                          │
│  drowsiness_detector.py  máquina de estados y fusión de señales                   │
│  adaptive_threshold.py  umbral EAR automático aprendido observando al usuario     │
│  calibration.py       calibración guiada en tres fases (opcional)                 │
│  alert_manager.py     decisión de alerta + reproductor de sonido                  │
│  session_manager.py   eventos JSONL + resumen CSV                                 │
│  config.py            carga/validación YAML + variables de entorno                │
│  types.py             contratos de datos tipados                                  │
└───────────────────────────────────────────────────────────────────────────────────┘
```

Regla de dependencia: `app → drowsiness`. El núcleo nunca importa `app/`, y los
módulos de algoritmos no dependen de `cv2` salvo `head_pose` (por `solvePnP`) y
los adaptadores de cámara/detector.

## Flujo por frame

```text
frame BGR
  └─ FaceDetector.detect ──► FaceLandmarks (478×3) o None
        ├─ None ──► MouthAnalyzer.interrupt(), HeadPoseEstimator.reset()
        └─ rostro ─┬─ EyeAnalyzer.analyze      ──► EyeMetrics
                   ├─ MouthAnalyzer.update     ──► MouthMetrics
                   └─ HeadPoseEstimator.estimate ──► HeadPose
  └─ DrowsinessDetector.update(eye, mouth, head, t, judge_eyes) ──► DrowsinessReport
        ├─ AdaptiveEarThreshold.update(ear) ──► EyeAnalyzer.set_threshold(...)
        ├─ AlertManager.process(report)   (solo DROWSY, con cooldown)
        ├─ SessionManager.log(report)     (eventos al cambiar estado o motivos)
        └─ render_frame(...)              (malla + HUD + banner)
```

Mientras hay calibración activa, la alerta y el registro se suprimen para no
guardar datos de una prueba deliberada de ojos cerrados.

## Adaptación automática

```text
 arranque, r o n (nuevo conductor)
        │
        ▼
  aprendiendo: 15 s de rostro usable (|yaw| ≤ 30°); judge_eyes = False
        │   pausa sin rostro, con la cabeza girada o durante la calibración guiada
        ▼
  listo: umbral = ratio × p80(EAR de 60 s); referencia de cabeza = mediana de
        │ las poses del aprendizaje; el nivel se sigue actualizando con los
        │ frames con ojos evaluables
        ▼
  calibración guiada aceptada ─► umbral fijo (adaptación desactivada hasta r)
```

## Ciclo de calibración guiada

```text
 tecla c (o primer rostro si auto_start)
        │
        ▼
  CalibrationSession: OPEN ─► CLOSED ─► NEUTRAL      (pitido en cada cambio;
        │   pausa si no hay rostro o |yaw| > 30°)      c reinicia, Esc cancela
        ▼
  revisión: CalibrationResult + assess_calibration()
        │   Enter ─► aplicar umbral y pose neutra
        │   5 s sin respuesta ─► sin avisos: aplicar
        │                        con avisos o fallida: repetir (máx. 3 intentos),
        │                        después descartar
        │   c ─► repetir          Esc ─► descartar (umbral anterior)
        ▼
  monitorización normal (n: nueva sesión ─► volver a aprender)
```

`calibration.py` (núcleo) decide muestras, fases y calidad sin saber nada de la
pantalla. `calibration_panel.py` construye un `CalibrationView` por frame (textos
y comprobaciones, comprobables sin ventana) y lo dibuja; `render_frame` lo
muestra en lugar del HUD.

## Contratos de datos

| Tipo | Campos principales | Productor |
|---|---|---|
| `FaceLandmarks` | `points (N,3)`, `timestamp` | `face_detector` |
| `EyeMetrics` | `ear_left`, `ear_right`, `ear`, `is_closed` | `eye_analyzer` |
| `MouthMetrics` | `mar`, `is_yawning`, `yawn_duration`, `yawn_count` | `mouth_analyzer` |
| `HeadPose` | `yaw`, `pitch`, `roll` (grados), `relative` | `head_pose` |
| `DrowsinessReport` | `state`, `reasons`, métricas, duración del estado | `drowsiness_detector` |

`DrowsinessReport.reasons` es la explicación legible del estado:
`eye_closure`, `perclos_warning`, `perclos_drowsy`, `yawn`, `head_down`,
`distraction`, `no_face`, `face_lost`, `simulation`. `DrowsinessReport.distracted`
indica si la cabeza está girada en este frame (sin histéresis) y decide la
alerta sonora de distracción.

## Máquina de estados

```text
                 rostro estable
   UNKNOWN ───────────────────────► NORMAL ◄──────────────┐
      ▲                              │                    │
      │ pérdida > grace              │ señales           │ recuperación
      │                              ▼                    │
      └────────────────────────── WARNING ────────────────┤
                                     │                    │
                                     ▼                    │
                                  DROWSY ─────────────────┘
```

- **UNKNOWN**: sin rostro fiable (arranque o pérdida prolongada).
- **NORMAL**: sin señales relevantes.
- **WARNING**: PERCLOS en banda de aviso, bostezo sostenido, cabeceo o
  distracción (cabeza girada a un lado).
- **DROWSY**: cierre ocular ≥ `eye_closure_seconds` o PERCLOS ≥ umbral alto.

La escalada es inmediata; la desescalada espera `recovery_seconds` para evitar
parpadeo entre estados. Durante `unknown_grace_seconds` se conserva el estado
anterior y se marca `face_lost`.

## Configuración

`load_settings()` aplica esta precedencia:

1. Variables de entorno (`DROWSINESS_*`).
2. Archivo indicado con `--config` o `DROWSINESS_CONFIG`.
3. `./config/settings.yaml`.
4. Valores por defecto del código.

Cada valor se valida (tipo, rango y coherencia; por ejemplo, el umbral de aviso
debe ser menor que el de somnolencia). Un error produce `ConfigError` con la
clave exacta, en lugar de un comportamiento silencioso.

## Rendimiento

- La detección FaceLandmarker tarda ~12 ms por frame en un Apple M1 (imagen de
  prueba), compatible con 30 FPS.
- PERCLOS y el estado son O(n) sobre la ventana temporal (máximo ~1800 muestras
  a 30 FPS y 60 s). El coste es despreciable frente a la detección.
- El bucle es monohilo; la reproducción de sonido es asíncrona. No se usa
  `pandas` ni se dibuja más de lo necesario.

## Separación captura/procesamiento

`CameraSource` es un protocolo mínimo (`is_open`, `read`, `release`). La cámara
vive en el dispositivo del usuario; el núcleo solo consume frames o, en el
futuro, secuencias de landmarks.

Para un despliegue servidor:

- El cliente captura y puede enviar **landmarks o métricas**, no video por
  defecto.
- El servidor ejecuta `DrowsinessDetector` y devuelve el reporte.
- `MediaPipeFaceDetector` puede sustituirse por otro `FaceDetector` (por ejemplo,
  un modelo del lado servidor) sin tocar el resto del sistema.

## Puntos de extensión

| Extensión | Cómo |
|---|---|
| Nueva señal (p. ej. mirada) | Añadir analizador + campo en `DrowsinessReport` y regla en `_evaluate` |
| Otro detector facial | Implementar `FaceDetector` y inyectarlo en `Application` |
| Otra interfaz | Consumir el núcleo y renderizar `DrowsinessReport` (Streamlit, web) |
| Núcleo C++ | Implementar las funciones de `metrics.py` y la evaluación temporal con la misma firma; seleccionar backend por configuración |
| Alertas | Implementar `SoundPlayer` o añadir un `AlertSink` visual |

## Manejo de errores

| Situación | Comportamiento |
|---|---|
| Cámara no disponible | `CameraError` con instrucciones; salida 2 |
| Modelo ausente | `FaceDetectorError` indicando `scripts/download_model.py` |
| Sin pantalla (`imshow` falla) | Error claro; salida 3 (modo servidor futuro) |
| Pérdida de rostro | Estado retenido y luego `UNKNOWN`; nunca se alerta a ciegas |
| Calibración insuficiente | Se descarta y se conserva la calibración previa |
| Error al escribir sesión | Se registra y se continúa sin bloquear la detección |

## Privacidad

- Los frames se procesan en memoria y se descartan.
- Solo se persisten métricas y transiciones de estado (JSONL/CSV), desactivables.
- No hay telemetría ni red en tiempo de ejecución; la única descarga es el modelo,
  en la instalación.
