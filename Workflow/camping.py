import torch 
from torch import nn
import matplotlib.pyplot as plt



#1. Data.
# Días de camping (X) y Costo total (Y)
# X: 1, 2, 3, 4, 5 días
X = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
# Y: 150, 200, 250, 300, 350 dólares
Y = torch.tensor([[150.0], [200.0], [250.0], [300.0], [350.0]])

#2. Model (Construccion de la arquitectura)
class CampingPriceModel(nn.Module):
    def __init__(self):
        super().__init__()
        #Definimos una capa lineal (1 entrada -> 1 salida)
        self.linear_layar = nn.Linear(in_features=1, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #Aqui definimos la computacion (y = wx + b)
        return self.linear_layar(x)

#Instanciamos el modelo
model_0 = CampingPriceModel()

#3. Loss & optimizer (criterio y entrenamiento)
#Usamos L1loss (MAE) porque es facil de entender en dinero 
loss_fn = nn.L1Loss()
#El optimizador ajustara los parametros (peso) del modelo
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.05)

#4. Training Loop (el ciclo de aprendizaje)
epochs = 20000 #Vamos a darle 500 vueltas para que sea preciso 

for epoch in range(epochs):
    model_0.train() #Ponemos el modelo en modo entrenamiento
    
    #Paso 1: Forward pass (predecir)
    y_pred = model_0(X)

    #Paso 2: Calcule loss (calcular error)
    loss = loss_fn(y_pred, Y)

    #Paso 3: Optimier step (ajustar los pesos)
    optimizer.zero_grad()

    #Paso 4: Perform backpropagation (calcular gradientes)
    loss.backward()

    #Paso 5: Optimizer step (ajustar los pesos)
    optimizer.step()

    #Imprimir progreso cada 100 epocas
    if epoch % 100 == 0:
        print(f"Epoca: {epoch} | Error: {loss.item():.4f}")

# 5. INFERENCE (Predicción final)
model_0.eval() # Modo evaluación
with torch.inference_mode():
    # Queremos saber cuánto cuestan 10 días
    nuevo_dato = torch.tensor([[10.0]])
    prediccion = model_0(nuevo_dato)
    print(f"\nPredicción para 10 días de camping: ${prediccion.item():.2f}")