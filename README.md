# Detección de especies marinas con YOLOv8  
Estudio comparativo de tres variantes (YOLOv8n, YOLOv8s y YOLOv8m) aplicado al dataset **MarineDataset_v5**.  

## 📂 Ruta elegida y dataset  
- **Ruta:** Detección de objetos.  
- **Dataset:** [MarineDataset_v5](https://universe.roboflow.com/california-state-university-east-bay-wkf0d/underwater-marine-species) (licencia pública).  
- **Particiones:**  
  - Train: 82% (5644 imágenes)  
  - Valid: 12% (799 imágenes)  
  - Test: 6% (410 imágenes)  

## ⚙️ Ejecución  
Este proyecto fue implementado en **Google Colab** con aceleración por GPU.  
1. Abrir el notebook en Colab.  
2. Conectar entorno con **GPU** (`Entorno > Cambiar tipo de hardware > GPU`).  
3. Montar Google Drive para acceder al dataset y guardar resultados.  

## 🏋️‍♂️ Entrenamiento y evaluación  
1. Entrenar cada modelo desde pesos pre-entrenados:  
   ```python
   from ultralytics import YOLO

   model = YOLO("yolov8s.pt")  # cambiar por yolov8n o yolov8m
   model.train(data="data.yaml", epochs=20, imgsz=640)
   ```  
2. Guardar resultados en la carpeta `/YOLO_Resultados/<modelo>`.  
3. Evaluar el modelo en el conjunto de prueba:  
   ```python
   best_model = YOLO("/YOLO_Resultados/train_yolov8s/weights/best.pt")
   results = best_model.predict(source="test/images", save=True, conf=0.25)
   ```  

## 📊 Generar tabla y gráficos de métricas  
1. Ejecutar el script comparativo:  
   ```python
   import os, pandas as pd, matplotlib.pyplot as plt

   BASE_DIR = "/content/drive/MyDrive/Detección de objetos/YOLO_Resultados"
   modelos = ["train_yolov8_m", "train_yolov8n", "train_yolov8s"]
   resultados = {}

   for modelo in modelos:
       df = pd.read_csv(os.path.join(BASE_DIR, modelo, "results.csv"))
       ultima = df.iloc[-1]
       resultados[modelo] = {
           "Precision": ultima["metrics/precision(B)"],
           "Recall": ultima["metrics/recall(B)"],
           "mAP@0.5": ultima["metrics/mAP50(B)"],
           "mAP@[.5:.95]": ultima["metrics/mAP50-95(B)"]
       }

   df_comp = pd.DataFrame(resultados).T
   df_comp.to_csv(os.path.join(BASE_DIR, "comparativa/tabla_comparativa.csv"))
   df_comp.plot(kind="bar", figsize=(8,5))
   plt.title("Comparación de modelos YOLOv8 - Dataset Marino")
   plt.savefig(os.path.join(BASE_DIR, "comparativa/metricas.png"))
   plt.show()
   ```
2. Se generará:  
   - **tabla_comparativa.csv** → tabla con métricas finales.  
   - **metricas.png** → gráfico comparativo entre YOLOv8n, YOLOv8s y YOLOv8m.  

## ✅ Resultado final  
El modelo **YOLOv8s** obtuvo el mejor desempeño global, destacando en precisión, recall y mAP, siendo elegido como el modelo final para la detección de especies marinas.  
