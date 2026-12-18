# Algoritmos

Este documento describe **qué se calcula y por qué**, con las fórmulas, los
puntos faciales usados y las limitaciones conocidas. Ningún umbral debe
interpretarse como un valor médico universal: son parámetros experimentales que
requieren calibración y validación.

## 1. Puntos faciales

Se usa MediaPipe FaceLandmarker, que devuelve 478 landmarks normalizados
(`x, y ∈ [0,1]`, `z` relativo). Los índices utilizados están centralizados en
`src/drowsiness/landmarks.py`.

| Grupo | Índices |
|---|---|
| Ojo izquierdo (EAR) | `33, 160, 158, 133, 153, 144` |
| Ojo derecho (EAR) | `263, 387, 385, 362, 380, 373` |
| Pares verticales de boca | `(13,14)`, `(82,87)`, `(312,317)` |
| Comisuras de boca | `78, 308` |
| Pose de cabeza | `1` (nariz), `152` (mentón), `33/263` (ojos), `61/291` (boca) |

## 2. Eye Aspect Ratio (EAR)

Para cada ojo, con los seis puntos en orden
`(comisura, arriba-izq, arriba-der, comisura, abajo-der, abajo-izq)`:

```text
EAR = ( ||p2 − p6|| + ||p3 − p5|| ) / ( 2 · ||p1 − p4|| )
```

El EAR es aproximadamente 0.25–0.40 con el ojo abierto y cae hacia 0.05–0.15 al
cerrarlo. Decide el ojo **más abierto**:

```text
EAR = max(EAR_izquierdo, EAR_derecho)
```

La somnolencia cierra los dos ojos. Si uno parece cerrado y el otro abierto,
casi siempre es un error de lectura del primero: un reflejo en un cristal de
las gafas aplana su contorno. Con el promedio, ese único ojo bastaba para
marcar somnolencia todo el tiempo (caso real con gafas, 2026-12-17). En la
captura de diagnóstico, el máximo y el promedio detectan igual los cierres
reales. Contrapartida: un guiño no cuenta como cierre, lo que no importa para
la somnolencia. El HUD muestra cada ojo por separado, con el color de su
contorno.

**Cierre ocular**: `EAR < τ`. Si el denominador es cero (detección
degenerada), el EAR se define como 0.

### Umbral automático (por defecto)

`AdaptiveEarThreshold` aprende el umbral **observando**, sin pedir nada:

```text
N_abierto = percentil 80 del EAR en los últimos 60 s (frames con ojos evaluables)
τ         = 0.60 · N_abierto,   limitado a [0.05, 0.60]
```

- Los ojos están abiertos la mayor parte del tiempo, así que el valor que se
  supera el 20 % del tiempo es el nivel de ojos abiertos. Ese nivel ya incluye
  la postura, las gafas y la luz de esa persona.
- **Aprendizaje inicial**: 15 s de rostro usable (`|yaw|` ≤ 30°). Mientras
  tanto los ojos no se evalúan (`judge_eyes = False`). Sin rostro o con la
  cabeza girada, el reloj se pausa. La mediana de las poses de esos 15 s pasa a
  ser la referencia neutra de la cabeza.
- **Seguimiento**: la ventana sigue deslizando, de modo que la distancia, la luz
  o la postura que cambian despacio se corrigen solas.
- **Por qué no baja durante la somnolencia**: el nivel solo cae si los ojos
  parecen cerrados más del 80 % de la ventana (48 de 60 s). Con PERCLOS de
  0.35 (DROWSY) el percentil 80 sigue siendo un valor de ojo abierto. Un cierre
  continuo tan largo lleva alertando desde el segundo 2.
- **Por qué 0.60**: en la captura de diagnóstico, con gafas, sin gafas y cerca
  de la pantalla, los resultados apenas cambian entre 0.55 y 0.70. Los valores
  de ojos abiertos y cerrados forman dos grupos bien separados.

Motivación: con la calibración guiada, un usuario real falló 5 de 6 intentos.
Abría los ojos en la fase "cerrados" y los cerraba en la de "abiertos", aunque
el EAR medía bien el cierre. Seguir instrucciones con pitidos resultó más frágil
que la propia medición.

### Calibración guiada (opcional)

La tecla `c` abre un panel guiado. Si se acepta, su umbral queda fijo y sustituye
al automático hasta pulsar `r`. Con un nivel de ojos abiertos (`N_abierto`) y
otro de ojos cerrados (`N_cerrado`):

```text
τ = N_cerrado + α · ( N_abierto − N_cerrado ),   α = 0.5 por defecto
```

Los niveles son **robustos**, no medias: `N_abierto` es la mediana de la fase de
ojos abiertos (los parpadeos no la mueven) y `N_cerrado` el percentil 25 de la
fase de ojos cerrados (el cierre sostenido). Es habitual entreabrir los ojos
para mirar si la fase terminó: en una captura real con gafas, esos vistazos
subían la media de "cerrados" por encima de la de "abiertos" y la calibración
fallaba, aunque el cierre se medía bien (EAR 0.50 abiertos frente a 0.17–0.20
cerrados).

`α = 0.5` es el punto medio; valores menores son más estrictos. El resultado se
limita a `[0.05, 0.60]` para evitar umbrales absurdos por muestras malas. Si la
separación relativa `(N_abierto − N_cerrado) / N_abierto` es menor del 20 %, los
ojos no llegaron a cerrarse y la calibración se rechaza (`no_closure`).

Toma de muestras:

- Se descartan los primeros `min(0.5 s, 25 % de la fase)` de cada fase: es el
  tiempo de reacción a la nueva instrucción.
- Solo se toman muestras con el rostro detectado y `|yaw| ≤ 30°`; si no, el
  reloj de la fase se pausa (un ojo de perfil deforma el EAR).

Calidad del resultado (`assess_calibration`), sobre las propias muestras:

| Medida | Definición | Aviso si |
|---|---|---|
| Separación | `(N_abierto − N_cerrado) / N_abierto` | `< 30 %` (`low_separation`) |
| Falsas alarmas estimadas | % de muestras abiertas con `EAR < τ` | `> 10 %` (`open_unstable`) |
| Ojos abiertos en la fase 2 | % de muestras "cerradas" con `EAR ≥ τ` | `> 40 %` (`closed_unstable`) |

Una calibración con avisos **no se aplica sola**. Con un 29 % de falsas alarmas
estimadas, el umbral marca como cerrados unos ojos abiertos y el estado se queda
en DROWSY (caso real del 2026-12-17). Si nadie responde en 5 s, se repite (hasta
3 intentos seguidos) y, tras el último, se descarta. `Enter` la aplica de todos
modos.

Las fases 1 y 3 piden mirar **a donde se mira siempre** (carretera o pantalla),
no a la cámara. El nivel de ojos abiertos y la pose neutra deben corresponder a
la postura que se vigilará después.

Con `detection.adaptive.enabled: false` y sin calibración guiada se usa el umbral fijo `detection.ear_threshold` (0.21).

## 3. Parpadeos y cierres

El detector temporal clasifica el cierre según su duración:

| Duración del cierre | Interpretación |
|---|---|
| 60–400 ms | Parpadeo normal (se cuenta) |
| < 60 ms | Ruido de detección (no se cuenta) |
| > 400 ms | Cierre anómalo; no es parpadeo y alimenta el tiempo de cierre |

La frecuencia de parpadeo se calcula sobre una ventana de 60 s usando el tiempo
real observado desde el inicio de la sesión; no se reporta hasta que transcurren
10 s para evitar cifras inestables.

## 4. PERCLOS

PERCLOS es la proporción de tiempo con los ojos cerrados en una ventana
deslizante. La implementación es **ponderada por tiempo**, no por frames:

```text
PERCLOS = Σ duración(segmentos cerrados) / Σ duración(segmentos observados)
```

Cada muestra `(t, cerrado)` se extiende hasta la siguiente muestra (o hasta el
último timestamp). Así el resultado no depende de los FPS.

- Ventana por defecto: 60 s (`perclos_window_seconds`).
- Historia mínima: 5 s (`perclos_min_history_seconds`) antes de usar PERCLOS.
  Evita falsos positivos al arrancar y con una sola muestra.
- Umbral de aviso: 0.20; umbral de somnolencia: 0.35 (fracciones 0–1).

**Limitación**: PERCLOS clínico suele definirse como P80 (proporción de tiempo
con párpado ≥80 % cerrado). Esta implementación es un proxy práctico basado en
la clasificación binaria abierto/cerrado, no una medición P80 exacta. Se
documenta como tal y no debe compararse con valores clínicos sin validación.

## 5. Mouth Aspect Ratio (MAR) y bostezos

```text
MAR = ( d(13,14) + d(82,87) + d(312,317) ) / ( 2 · d(78,308) )
```

Es la misma estructura que el EAR: tres aperturas verticales del labio interior
normalizadas por el ancho de la boca. Un valor mayor indica mayor apertura.

Un **bostezo** requiere que `MAR ≥ mar_threshold` (0.60 por defecto) durante al
menos `yawn_min_seconds` (0.5 s). Así se descartan hablar y gestos breves. Al
cerrarse la boca se incrementa el contador de bostezos. Si se pierde el rostro,
el analizador interrumpe la apertura en curso sin contarla.

**Limitación**: el umbral MAR es fijo; no se calibra por persona (a diferencia
del EAR). Personas con distinta morfología pueden requerir ajuste.

## 6. Pose de cabeza

Se resuelve un problema PnP con `cv2.solvePnP` usando seis puntos estables y el
modelo canónico oficial de MediaPipe (`canonical_face_model.obj`), cuyos
vértices coinciden con la topología FaceMesh. Se invierten los ejes `y` y `z`
para alinear el modelo con las coordenadas de imagen (`y` hacia abajo).

Supuestos:

- Cámara pinhole con distancia focal `f = ancho_imagen` y centro óptico en el
  centro de la imagen; sin distorsión.
- Los landmarks 2D se convierten a píxeles: `x·W`, `y·H`.

De la matriz de rotación se extraen ángulos Euler con `cv2.RQDecomp3x3`:

- `pitch`: positivo cuando la cabeza se inclina **hacia abajo**.
- `yaw`: positivo cuando la nariz se desplaza hacia la izquierda de la imagen.
- `roll`: inclinación lateral.

Se aplica un suavizado exponencial (EMA) para reducir ruido:

```text
pose_t = β · pose_{t−1} + (1 − β) · pose_actual,   β = 0.4 en la app
```

Como la altura de la cámara y la geometría facial introducen un sesgo constante,
la calibración captura una **pose neutra** y el sistema reporta ángulos
relativos. Sin referencia, los ángulos son absolutos y pueden tener sesgo.

**Limitación**: la focal fija es una aproximación; con lentes muy angulares o
cámaras lejanas el error crece. Cerca de ±90° los ángulos Euler pierden
estabilidad.

## 7. Fusión y estados

`DrowsinessDetector` evalúa reglas configurables cada frame:

| Condición | Severidad | Razón |
|---|---|---|
| Cierre continuo ≥ `eye_closure_seconds` (2.0 s) | DROWSY | `eye_closure` |
| PERCLOS ≥ `perclos_drowsy_threshold` (0.35) | DROWSY | `perclos_drowsy` |
| PERCLOS ≥ `perclos_warning_threshold` (0.20) | WARNING | `perclos_warning` |
| Bostezo sostenido | WARNING | `yawn` |
| `pitch` ≥ `pitch_warning_deg` (25°) durante ≥ `head_down_seconds` (1.5 s) | WARNING | `head_down` |
| `\|yaw\|` ≥ `yaw_warning_deg` (35°) durante ≥ `distraction_seconds` (2 s) | WARNING + sonido | `distraction` |
| Sin rostro durante > `unknown_grace_seconds` (3 s) | UNKNOWN | `no_face` |

**Ojos evaluables.** El EAR depende del ángulo de la cabeza respecto a la
cámara, no solo de los párpados. En la captura de diagnóstico, con los ojos
abiertos, la mediana bajó de 0.50 a 0.27 al cambiar 15° la inclinación. Por
eso, con una pose **relativa** (postura aprendida o calibrada), si `|yaw|` ≥
`eye_max_yaw_deg` (20°) o `|pitch|` ≥ `eye_max_pitch_deg` (15°):

- el frame no entra en PERCLOS;
- un cierre en curso se interrumpe sin contarse como parpadeo;
- el reporte lleva `eyes_measurable = False` y el HUD lo muestra.

Antes de aprender la postura, los ángulos son absolutos (dependen de dónde está la cámara) y
los ojos siempre se evalúan. Contrapartida: un cabeceo moderado (15–25°) con los
ojos cerrados no dispara `eye_closure`; uno mayor lo cubre `head_down`.

Las reglas de cabeza (`head_down`, `distraction`) y la regla de ojos evaluables
se desactivan con `head_pose.enabled: false`. Si el rostro se pierde mientras la cabeza estaba
girada, la distracción continúa (`distraction` + `face_lost`) en lugar de pasar
a `UNKNOWN`: un giro fuerte es precisamente lo que hace desaparecer el rostro.

La severidad máxima decide el estado objetivo. La escalada es inmediata; la
desescalada espera `recovery_seconds` (4 s) con una severidad menor sostenida.
Esto evita oscilaciones entre estados.

Ejemplo de reporte:

```python
DrowsinessReport(
    state=DrowsinessState.DROWSY,
    reasons=("eye_closure", "perclos_drowsy"),
    ear=0.17,
    perclos=0.42,
    eye_closed_seconds=2.3,
    ...
)
```

## 8. Alertas

`DROWSY` y la distracción en curso producen sonido, con un cooldown de 3 s
compartido: un conductor que mira a otro lado no ve un aviso visual. El resto
de `WARNING` es visual. El banner rojo permanece mientras el estado sea
`DROWSY`; el naranja ("MIRA AL FRENTE") solo mientras la cabeza siga girada. El modo simulación fuerza
el estado para probar la cadena de alerta y registro sin inducir somnolencia.

## 9. Validación y limitaciones generales

- **No hay validación clínica ni certificación**: es una herramienta académica
  de asistencia.
- Los umbrales iniciales provienen de literatura y práctica común, no de un
  estudio propio con conductores.
- Iluminación baja, gafas, reflejos, barba/mascarillas y oclusiones degradan la
  detección de landmarks.
- El rostro debe estar razonablemente centrado y a 40–100 cm de la cámara.
- Un único frame no basta: el sistema depende de la ventana temporal.
- La calibración de ojos y cabeza es necesaria para resultados fiables; el MAR
  aún no se calibra.

Trabajo futuro de validación: grabar secuencias etiquetadas (normal, parpadeos,
microsueños, bostezos), medir sensibilidad/especificidad por umbral y comparar
con anotación humana. Esa validación debería hacerse con consentimiento y sin
conservar video.

## Referencias

1. T. Soukupová y J. Čech, *Real-Time Eye Blink Detection Using Facial
   Landmarks*, 21st Computer Vision Winter Workshop, 2016.
2. W. W. Wierwille et al., *Research on vehicle-based driver status/performance
   monitoring*, NHTSA, 1994.
3. D. F. Dinges y R. Grace, *PERCLOS: A valid psychophysiological measure of
   alertness as assessed by psychomotor vigilance*, NHTSA, 1998.
4. MediaPipe Face Landmarker:
   <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker>
5. OpenCV `solvePnP`:
   <https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html>
