# Código del TFM: segmentación de lesiones de EM

Este directorio reúne el código principal para preparar los datos, generar lesiones sintéticas con MSRepaint, entrenar modelos nnU-Net 2D y evaluar sus predicciones. Los programas aceptan rutas proporcionadas por quien los ejecuta; no dependen de la carpeta de trabajo original del TFM.

El paquete no contiene datos de pacientes, máscaras, imágenes sintéticas, pesos entrenados ni resultados individuales. Las imágenes de ImaginEM y sus derivados se facilitaron para uso exclusivo del TFM y no deben redistribuirse. Los pesos y los demás conjuntos de datos deben obtenerse por separado, de acuerdo con sus respectivas condiciones de uso. El archivo `.gitignore` ayuda a evitar incluir datos o pesos por accidente, pero no sustituye una revisión del contenido antes de compartirlo.

## Estructura

| Ruta | Función |
| --- | --- |
| `preparacion/prepare_mslesseg.py` | Convierte MSLesSeg y genera cinco particiones agrupadas por paciente. |
| `preparacion/prepare_ms3seg.py` | Prepara imágenes y máscaras de MS3SEG en carpetas separadas. |
| `preparacion/build_training_dataset.py` | Construye un conjunto real, aumentado o exclusivamente sintético a partir de un CSV. |
| `sintesis/prepare_case.py` | Registra T2 y FLAIR a T1 y transfiere una máscara de donante al cerebro sano. |
| `sintesis/synthesize_case.py` | Ejecuta MSRepaint en tres planos, fusiona y compone las lesiones. |
| `sintesis/finalize_synthesis.py` | Contiene la calibración local y la composición dentro de la máscara. |
| `entrenamiento/` | Imagen Docker, entrenador con parada temprana y comandos para nnU-Net. |
| `config/nnUNetPlans_5GB.json` | Plan 2D de referencia: parches 192 × 160, lote 66 y normalización con máscara. |
| `evaluacion/` | Dice, precisión, sensibilidad y exactitud para MS3SEG, y visualización de máscaras. La exactitud incluye el fondo de la rejilla completa. |

Los canales de nnU-Net se ordenan como **FLAIR, T1 y T2**. La tarea es segmentación binaria de las lesiones de una exploración, no detección longitudinal de lesiones nuevas.

## Requisitos

- Python 3.10 y las dependencias de `requirements.txt` para los programas de preparación y evaluación.
- Docker con GPU NVIDIA para la síntesis y el entrenamiento; el experimento se ejecutó en una GPU de 6 GB.
- La herramienta [SynthStrip](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/) para obtener la máscara cerebral del sujeto sano.
- Los pesos de difusión y fusión de [MSRepaint](https://github.com/Jinwei1209/msrepaint), obtenidos por separado de sus autores o repositorio de distribución.
- Acceso autorizado a los datos que se vayan a utilizar.

Los ejemplos siguientes usan PowerShell. Se ejecutan desde esta carpeta y almacenan los datos en un directorio de trabajo separado. Sustituye `C:\ruta\workspace` y las demás rutas de ejemplo por rutas propias.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
$tfmPython = (Resolve-Path .\.venv\Scripts\python.exe).Path
$tfmCode = (Get-Location).Path
$tfmWorkspace = 'C:\ruta\workspace'
```

La estructura de trabajo esperada es `datasets/nnUNet_raw`, `datasets/nnUNet_preprocessed` y `outputs/nnUNet_results` dentro de `$tfmWorkspace`. La imagen Docker de nnU-Net utiliza esos directorios mediante el montaje `/workspace`.

## 1. Datos reales y particiones

MSLesSeg debe conservar su organización original `train/P.../T...` y `test/P...`. El convertidor agrupa las visitas del mismo paciente en la misma partición y mantiene el conjunto oficial de prueba fuera del entrenamiento.

```powershell
& $tfmPython .\preparacion\prepare_mslesseg.py `
  --source 'C:\ruta\MSLesSeg Dataset' `
  --destination "$tfmWorkspace\datasets\nnUNet_raw\Dataset501_MSLesSeg" `
  --splits-output "$tfmWorkspace\splits" --verify

Copy-Item "$tfmWorkspace\splits\splits_final.json" `
  "$tfmWorkspace\datasets\nnUNet_raw\Dataset501_MSLesSeg\splits_final.json"
```

El programa copia los NIfTI por defecto. Necesita espacio adicional. Los archivos generados, incluidos los manifiestos con rutas locales e identificadores, deben permanecer en el entorno autorizado de los datos.

## 2. Preparar un caso para síntesis

Primero se obtiene una máscara cerebral binaria en el espacio de la T1 sana con SynthStrip. La T1 del donante debe estar preprocesada y su máscara de etiquetas debe compartir su espacio. En el TFM se combinaron las etiquetas 1 y 2 de ImaginEM; este programa exige que ambas estén presentes y rechaza etiquetas adicionales.

```powershell
mri_synthstrip -i 'C:\ruta\sano_T1.nii.gz' -m 'C:\ruta\sano_mascara_cerebral.nii.gz'

& $tfmPython .\sintesis\prepare_case.py `
  --t1 'C:\ruta\sano_T1.nii.gz' --t2 'C:\ruta\sano_T2.nii.gz' `
  --flair 'C:\ruta\sano_FLAIR.nii.gz' --brain-mask 'C:\ruta\sano_mascara_cerebral.nii.gz' `
  --donor-t1 'C:\ruta\donante_T1.nii.gz' --donor-labels 'C:\ruta\donante_etiquetas.nii.gz' `
  --output "$tfmWorkspace\caso_preparado"
```

Se registran rígidamente T2 y FLAIR a la T1 sana. Después se registra el donante al espacio sano y las etiquetas se remuestrean por vecino más próximo. Los controles comprueban, entre otros aspectos, la geometría, el solapamiento cerebral, la cobertura de las modalidades y los cambios de volumen de las etiquetas. Si falla un control, revisa los datos y la alineación; un solapamiento global satisfactorio tampoco garantiza una ubicación anatómica correcta para cada lesión. Inspecciona los archivos de `input` y `qc` en 3D Slicer antes de continuar.

Este programa prepara **un par de sujetos**. La selección de donantes, la división independiente por paciente y la elección de las 60 parejas utilizadas en el estudio original requieren sus manifiestos y autorizaciones, que no se distribuyen en este paquete.

## 3. Generar y componer las lesiones

La imagen siguiente instala los módulos originales de inferencia de MSRepaint a partir de la revisión `49fb7eab748a26f2f17fc761e08ccdd96caf1dcc`. Coloca `epoch_0153_model.pt` y `fusion.pt` en `$tfmWorkspace\weights` después de obtenerlos por separado.

```powershell
docker build -t tfm-msrepaint:share .\sintesis
docker run --rm --gpus all --shm-size=8g `
  -v "${tfmWorkspace}:/workspace" -v "${tfmCode}:/code:ro" `
  tfm-msrepaint:share /code/sintesis/synthesize_case.py `
  --input /workspace/caso_preparado/input `
  --output /workspace/caso_sintetico `
  --diffusion-weights /workspace/weights/epoch_0153_model.pt `
  --fusion-weights /workspace/weights/fusion.pt
```

Se generan las predicciones axial, coronal y sagital; las dos últimas utilizan la salida axial como entrada sintética. Después se fusionan por modalidad. La composición calibra localmente las intensidades y conserva los valores de entrada fuera de la máscara. El resultado contiene las tres imágenes `*_lesionsynth_composited.nii.gz` y `lesion_mask.nii.gz`. Las salidas por plano también se conservan; requieren espacio en disco. Las rutas utilizadas para la fusión no deben contener comas.

Revisa las imágenes y sus máscaras antes de utilizarlas para entrenar. El programa no convierte automáticamente una inspección visual en una validación clínica.

## 4. Construir los conjuntos de entrenamiento

Para los modelos con datos sintéticos, prepara un CSV con las columnas `case_id,kind,flair,t1,t2,mask`. Cada fila es una exploración o un caso sintético. `kind` es `real` o `synthetic`; las rutas pueden ser absolutas o relativas al CSV. Usa las imágenes compuestas para los casos sintéticos y una máscara binaria en la misma geometría. Incluye todas las exploraciones reales de entrenamiento de MSLesSeg para que coincidan con las particiones guardadas; no incluyas el conjunto de prueba.

```csv
case_id,kind,flair,t1,t2,mask
P001_T01,real,real/flair.nii.gz,real/t1.nii.gz,real/t2.nii.gz,real/mask.nii.gz
SYN001,synthetic,sintetico/flair.nii.gz,sintetico/t1.nii.gz,sintetico/t2.nii.gz,sintetico/mask.nii.gz
```

El CSV anterior solo ilustra el formato; no es una lista completa de entrenamiento. Para añadir los sintéticos al pliegue 0, crea un conjunto específico para ese pliegue:

```powershell
& $tfmPython .\preparacion\build_training_dataset.py `
  --manifest "$tfmWorkspace\casos.csv" --real-splits "$tfmWorkspace\splits\splits_final.json" `
  --output "$tfmWorkspace\datasets\nnUNet_raw\Dataset520_ImaginEMF0" `
  --mode augmented --fold 0
```

Repite con otro identificador y `--fold` para cada pliegue aumentado. El modo `synthetic-only` utiliza todos los casos sintéticos del CSV para entrenar los cinco modelos y reserva las exploraciones reales correspondientes para su validación. En ese caso los datos reales intervienen en la selección del punto de control, aunque no en las actualizaciones de pesos; no es validación cruzada independiente sobre el conjunto sintético. El modo `real` acepta únicamente filas reales.

Las divisiones evitan mezclar visitas del mismo paciente de MSLesSeg en entrenamiento y validación. Por sí solas no comprueban si existe un mismo paciente en MSLesSeg y el conjunto donante: esto debe comprobarse cuando las autorizaciones y los identificadores lo permitan.

## 5. Preprocesar y entrenar nnU-Net

Construye la imagen desde el directorio de este paquete:

```powershell
docker build -t tfm-nnunet:2.8.1-es .\entrenamiento
& $tfmPython .\entrenamiento\nnunet.py --workspace $tfmWorkspace --dataset 501 preprocess
& $tfmPython .\entrenamiento\nnunet.py --workspace $tfmWorkspace --dataset 501 train --fold 0
```

El preprocesamiento usa el plan guardado en `config/`, con el nombre del conjunto adaptado, y las particiones del directorio de datos. Para una configuración aumentada o exclusivamente sintética, cambia el identificador de conjunto y preprocesa antes de entrenar. Los cinco modelos de la referencia y del modelo exclusivamente sintético utilizan los pliegues 0–4; para los aumentados se entrena únicamente el pliegue correspondiente a cada conjunto preparado.

El progreso aparece en la consola. La parada temprana observa la media móvil exponencial del Dice aproximado, con 50 épocas mínimas y paciencia de 50. Se guarda `checkpoint_latest.pth` cada cinco épocas y se usa `checkpoint_best.pth` para la validación final. Para reanudar un entrenamiento interrumpido desde `checkpoint_latest.pth`:

```powershell
& $tfmPython .\entrenamiento\nnunet.py --workspace $tfmWorkspace --dataset 501 train --fold 0 --resume
```

El comando rechaza iniciar de nuevo un pliegue que ya contiene pesos sin `--resume`. Si se interrumpe el proceso, el progreso posterior al último punto guardado puede perderse. La ejecución y los puntos de control requieren espacio adicional.

## 6. Evaluación en MS3SEG

Prepara las imágenes y etiquetas de MS3SEG. Las etiquetas se guardan en `labelsTs`, separadas de `imagesTs`; únicamente las imágenes se pasan a nnU-Net durante la predicción.

```powershell
& $tfmPython .\preparacion\prepare_ms3seg.py `
  --images-root 'C:\ruta\MS_100_patient_registered' `
  --masks-root 'C:\ruta\MS_100_patient_masks\abWMH_Masks' `
  --destination "$tfmWorkspace\MS3SEG"

& $tfmPython .\entrenamiento\nnunet.py --workspace $tfmWorkspace --dataset 501 predict `
  --input "$tfmWorkspace\MS3SEG\imagesTs" --output "$tfmWorkspace\predicciones_baseline"

& $tfmPython .\evaluacion\evaluate_ms3seg.py `
  --predictions "$tfmWorkspace\predicciones_baseline" --references "$tfmWorkspace\MS3SEG\labelsTs" `
  --output "$tfmWorkspace\predicciones_baseline\metrics.json"
```

La predicción anterior combina probabilidades de los cinco pliegues y usa `checkpoint_best.pth`. Cuando los cinco modelos están en directorios de conjuntos diferentes, `entrenamiento/assemble_ensemble.py --help` explica cómo copiarlos a un identificador de inferencia libre, comprobar que sus planes y canales coinciden y verificar las copias con SHA-256. Después se utiliza ese identificador con `predict`. Las copias de cinco puntos de control requieren espacio adicional.

`evaluacion/plot_comparison.py --help` permite representar en un mismo corte FLAIR la referencia y tres predicciones, señalando coincidencias, falsos positivos y falsos negativos. El índice del corte se refiere al volumen reorientado a RAS; los ejemplos son ilustrativos y el Dice se calcula sobre el volumen completo.

En el trabajo, MS3SEG se examinó durante el desarrollo y la comparación externa es exploratoria. Para una evaluación final ciega debe reservarse una cohorte independiente que no se utilice para ajustar o seleccionar el procedimiento.

## Alcance y reproducibilidad

Este paquete conserva las operaciones centrales y el plan de entrenamiento utilizado, pero no incluye los manifiestos privados, particiones de donantes, resultados anteriores ni los scripts de gestión de los experimentos. La ejecución de estos comandos sobre otros datos o con otra selección de donantes no reproduce necesariamente los números del TFM; los procesos de generación y entrenamiento también son estocásticos. Las versiones, pesos, particiones y datos autorizados son necesarios para una reproducción más estrecha.

MSRepaint, nnU-Net y SynthStrip son dependencias externas y conservan sus propias licencias y condiciones de uso. Consulta las referencias de cada proyecto y las condiciones de los datasets antes de compartir o reutilizar cualquier material.

## Comprobación del código

Se realizó una prueba local aislada con imágenes autorizadas: se preparó un caso sano y una máscara donante, se generaron las tres modalidades con MSRepaint y se construyó un conjunto de prueba con cinco exploraciones reales y una sintética. Se verificó que las imágenes generadas cambiaban dentro de la máscara y conservaban sus valores fuera de ella. El preprocesamiento de nnU-Net y un entrenamiento de prueba de una época, limitado a dos iteraciones, finalizaron junto con la validación de una exploración real. Esta prueba comprueba la ejecución, no la calidad del modelo ni el resultado de un entrenamiento completo.

La prueba utilizó imágenes Docker ya instaladas. Los módulos de inferencia y fusión de la imagen de MSRepaint coincidían con la revisión de código indicada; no se comprobó una construcción desde cero del Dockerfile de síntesis. Los datos y las salidas de la prueba no forman parte de este paquete.

Para ejecutar los controles automáticos de configuración del preprocesamiento, sin datos ni Docker:

```powershell
& $tfmPython -B -m unittest discover -s .\tests -v
```

El archivo `evaluacion/analisis_m4.py` reconstruye las curvas de entrenamiento y las estadísticas de MS3SEG descritas en la memoria a partir de las salidas locales originales. Espera la estructura de directorios `outputs/`, `datasets/` y `TFM_COMPLETO/imagenes/` junto a la carpeta del código; ajusta `ROOT` y las rutas de `MODELS`, `TEST` y `RESULT` si usas otra organización. No incluye los datos, las predicciones, las máscaras ni los registros que se necesitan para ejecutarlo.
