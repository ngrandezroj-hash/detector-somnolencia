# Driver Drowsiness Detector

Sistema **experimental** de detección de somnolencia en conductores mediante
visión computacional (Python + OpenCV + MediaPipe FaceLandmarker).

> ⚠️ **Aviso**: esta herramienta es un proyecto académico y experimental de
> asistencia y monitoreo. **No** es un dispositivo certificado de seguridad
> vehicular y no debe usarse como sustituto de la atención del conductor ni de
> los sistemas de seguridad del vehículo.

![HUD normal](docs/images/hud-normal.png)

| Alerta de somnolencia | Calibración guiada |
|---|---|
| ![HUD alerta](docs/images/hud-alert.png) | ![HUD calibración](docs/images/hud-calibration.png) |

> Las capturas son maquetas del HUD renderizadas con datos sintéticos (sin
> personas reales). Si publicas el proyecto, sustitúyelas por capturas propias
> de tu cámara.

## Características

- Detección facial con 478 landmarks (MediaPipe FaceLandmarker, Tasks API).
- **EAR** por ojo; decide el ojo más abierto, para que un reflejo en las gafas no se lea como ojo cerrado.
- **PERCLOS** ponderado por tiempo (independiente de los FPS).
- Conteo de parpadeos y detección de cierres prolongados.
- **MAR** y detección de bostezos sostenidos.
- Pose de cabeza con `solvePnP`, suavizado y referencia neutra.
- **Distracción**: alerta sonora si la cabeza permanece girada a un lado.
- Estados explicables `NORMAL / WARNING / DROWSY / UNKNOWN` con histéresis.
- Alertas visuales y sonoras multiplataforma con cooldown.
- **Se adapta sola a cada usuario**: aprende sus ojos abiertos mirándolo unos
  segundos, sin instrucciones, y se sigue ajustando. Calibración guiada opcional
  con EAR en vivo y control de calidad.
- Registro de sesiones en JSONL + resumen CSV, sin imágenes.
- Modo simulación para probar alertas y registro.

## Estado

Funcional y probado de extremo a extremo: captura, detección de landmarks,
métricas, estados, calibración, alertas y registro de sesiones.

Detector: **MediaPipe FaceLandmarker (Tasks API)**, 478 landmarks por rostro.
La API legacy `mp.solutions` fue retirada en las versiones recientes de MediaPipe.

## Requisitos

- Python **3.11 o 3.12** (MediaPipe no soporta aún 3.13).
- Cámara web (o un video compatible con OpenCV).
- macOS, Linux o Windows. En macOS hay que conceder permiso de cámara a la terminal.
- 1 GB de RAM libre; GPU no necesaria.

## Instalación

```bash
cd driver-drowsiness
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/download_model.py   # modelo FaceLandmarker (una vez)
```

El modelo `models/face_landmarker.task` (~3.6 MB) no se versiona en Git; el
script lo descarga desde los servidores oficiales de MediaPipe y verifica su
checksum SHA-256. Si falta, la aplicación lo indica al arrancar.

Sin instalar el paquete también se puede lanzar desde el repositorio:

```bash
python scripts/run.py
```

## Ejecución

```bash
python scripts/run.py
# o, si se instaló el paquete:
driver-drowsiness --camera 0
```

En Windows, `Iniciar detector.bat` abre la app con doble clic (usa `.venv` y
`models/face_landmarker.task`); se le puede crear un acceso directo en el escritorio.

| Tecla | Acción |
|---|---|
| `c` | Iniciar (o repetir) la calibración guiada (opcional) |
| `Enter` | Aceptar el resultado de la calibración sin esperar |
| `r` | Olvidar lo aprendido y volver a aprender tus ojos |
| `s` | Activar/desactivar la simulación de somnolencia |
| `n` | Cerrar la sesión actual y empezar otra (vuelve a aprender, nuevo conductor) |
| `q` | Salir (guarda el resumen de la sesión) |
| `Esc` | Cancelar la calibración en curso; fuera de ella, salir |

Opciones: `--camera N`, `--config archivo.yaml`, `--simulate`, `--log-level`.

## Adaptación a cada usuario

Cada persona, sus gafas, la luz y la postura cambian el EAR: un umbral fijo da
falsas alarmas a unos y no detecta cierres en otros.

### Automática (por defecto)

No hay que hacer nada: al arrancar, la app **aprende tus ojos abiertos durante
15 s** de rostro visible mientras miras como siempre (la pantalla muestra
`Aprendiendo tus ojos: n/15 s`). Mientras aprende no evalúa los ojos. Después:

- umbral = 0.60 × el EAR que superas el 20 % del tiempo (percentil 80 de los
  últimos 60 s): con los ojos abiertos la mayor parte del tiempo, ese valor es
  tu nivel de ojos abiertos;
- la postura de esos 15 s pasa a ser la referencia de la cabeza;
- el nivel se sigue actualizando, así que cambios lentos de distancia, luz o
  postura se corrigen solos.

Parámetros en `detection.adaptive`. `r` olvida lo aprendido y vuelve a empezar.

Por qué no se pide cerrar los ojos: en las pruebas, seguir pasos con pitidos
falló una y otra vez (los ojos se cerraban o abrían a destiempo) aunque la
medición era correcta.

### Calibración guiada (opcional, tecla `c`)

Con `detection.calibration.auto_start: true` también arranca sola al detectar
un rostro. Si se acepta, su umbral queda **fijo** (sustituye a la adaptación
automática) hasta pulsar `r`. Un panel guía tres fases (duraciones
configurables):

1. **Ojos abiertos** (4 s): mira a donde miras siempre (la carretera o tu
   pantalla), no a la cámara, sin cerrar los ojos.
2. **Ojos cerrados** (3 s): ciérralos hasta oír el pitido.
3. **Cabeza neutra** (3 s): vuelve a mirar a donde miras siempre.

La postura de las fases 1 y 3 es la que la app vigilará después: si al usarla
miras a otro sitio, el EAR cambia aunque los ojos estén abiertos.

El panel muestra el EAR en vivo con las medias de ojos abiertos y cerrados, y
comprueba rostro, orientación y distancia. Si la cabeza está girada (> 30°) o
no hay rostro, la fase **se pausa** en lugar de tomar muestras malas. Un pitido
marca cada cambio de fase.

Al terminar, el panel muestra el umbral EAR personal y su calidad: diferencia
entre ojos abiertos y cerrados, falsas alarmas estimadas y cierres no detectados
estimados. `Enter` lo aplica, `c` repite y `Esc` lo descarta. Sin respuesta, a
los 5 s:

- una calibración sin avisos **se aplica**;
- una con avisos o fallida **se repite sola**, hasta 3 intentos seguidos, porque
  aplicarla daría falsas alarmas (con `Enter` se puede usar igualmente);
- tras el tercer intento malo se descarta y se conserva el umbral anterior.

### Cabeza girada o inclinada

Con la postura ya aprendida (o calibrada), si la cabeza se aparta de ella más
de 20° de giro o 15° de inclinación (`head_pose.eye_max_yaw_deg` y
`eye_max_pitch_deg`), los ojos **no se evalúan** y la pantalla lo indica. Los
giros fuertes siguen avisando como distracción.

Con `detection.adaptive.enabled: false` y sin calibración, se usa el umbral fijo
`detection.ear_threshold` y los ángulos absolutos, que pueden tener sesgo.

## Sesiones y resultados

Con `session.log_events: true` (por defecto), en `sessions/`:

- `session_<fecha>_events.jsonl`: evento inicial, un evento por cambio de estado
  o de motivos con métricas y razones, y un resumen final.
- `session_<fecha>_summary.csv`: duración, frames, segundos por estado,
  parpadeos, bostezos y estado final.

No se guardan imágenes ni video. Todo el procesamiento es local.

## Configuración

La configuración vive en [`config/settings.yaml`](config/settings.yaml) y se
valida al arrancar. Variables de entorno (ver `.env.example`):

| Variable | Efecto |
|---|---|
| `DROWSINESS_CONFIG` | Ruta a otro archivo YAML |
| `DROWSINESS_CAMERA_INDEX` | Índice de cámara |
| `DROWSINESS_SOUND_ENABLED` | Activa/desactiva sonido |
| `DROWSINESS_LOG_EVENTS` | Activa/desactiva registro de sesión |
| `DROWSINESS_MODEL_PATH` | Ruta al modelo `face_landmarker.task` |

Precedencia: entorno → archivo indicado → `./config/settings.yaml` → defaults.

## Estructura

```text
driver-drowsiness/
├── app/                    # E/S y presentación (main, interface)
├── src/drowsiness/         # núcleo de detección, sin dependencia de la UI
├── tests/                  # 201 pruebas automatizadas
├── config/settings.yaml    # parámetros centralizados
├── docs/                   # arquitectura y algoritmos
├── scripts/                # run.py y download_model.py
├── .github/workflows/ci.yml
├── pyproject.toml
├── LICENSE / NOTICE
└── README.md
```

La lógica de detección no importa nada de `app/`: los algoritmos se ejecutan y
prueban sin cámara ni ventana.

## Documentación

| Documento | Contenido |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Capas, contratos, flujo por frame, estados y extensibilidad |
| [ALGORITHMS.md](docs/ALGORITHMS.md) | Fórmulas EAR/MAR/PERCLOS, pose, reglas y limitaciones |

## Calidad

```bash
pytest
ruff check .
mypy src app
```

- 201 pruebas, sin cámara ni pantalla (landmarks sintéticos).
- CI en GitHub Actions para Python 3.11 y 3.12: lint, tipos, tests y detector real.

## Privacidad

- Procesamiento 100 % local; sin telemetría ni red en ejecución.
- **No se almacenan ni transmiten imágenes ni video.**
- Solo métricas por sesión (JSONL/CSV), desactivables con `session.log_events: false`.

## Limitaciones conocidas

- Los umbrales son experimentales, no valores médicos universales.
- El PERCLOS implementado es un proxy por tiempo con ojos cerrados, no el P80 clínico.
- El MAR no se calibra por persona.
- La pose de cabeza asume una cámara pinhole con focal ≈ ancho de imagen.
- Iluminación, gafas, reflejos y oclusiones degradan los landmarks.
- MediaPipe limita Python (`<3.13`) y `numpy<2`.

## Roadmap

1. Validación con secuencias etiquetadas (sensibilidad/especificidad).
2. Cliente/servidor para captura remota, sin asumir cámara en el servidor.
3. Traducción de la documentación al inglés.

## Licencia

MIT. Ver [`LICENSE`](LICENSE) y [`NOTICE`](NOTICE) para atribuciones de
dependencias, modelo y referencias científicas.

## Contribuir

Antes de un PR ejecuta `pytest`, `ruff check .` y `mypy src app`. No se aceptan
datos personales ni imágenes de personas en el repositorio.
