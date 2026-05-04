
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Gerar dados sintéticos para 200 pessoas
# Verdadeiros valores: 0 = Sem COVID, 1 = Com COVID
# Assumindo distribuição aleatória com 50% de chance de ter COVID
y_reais = np.random.choice([0, 1], size=200, p=[0.5, 0.5])

# Valores preditivos: simulando um modelo com 80% de acurácia
# Para simplicidade, adicionar ruído aos verdadeiros valores
y_preditos = y_reais.copy()
# Inverter alguns valores para simular erros (cerca de 20% erro)
error_indices = np.random.choice(200, size=int(0.2 * 200), replace=False)
y_preditos[error_indices] = 1 - y_preditos[error_indices]

# Calcular matriz de confusão
cm = confusion_matrix(y_reais, y_preditos)

# Plotar matriz de confusão
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Sem COVID', 'Com COVID'], yticklabels=['Sem COVID', 'Com COVID'])
plt.xlabel('Predito')
plt.ylabel('Real')
plt.title('Matriz de Confusão - Teste de COVID')
plt.show()

# Calcular métricas
acuracia = accuracy_score(y_reais, y_preditos)
precisao = precision_score(y_reais, y_preditos)
sensibilidade = recall_score(y_reais, y_preditos)  # Sensibilidade = Recall
f1 = f1_score(y_reais, y_preditos)

# Exibir métricas em porcentagem
print(f"Acurácia: {acuracia * 100:.2f}%")
print(f"Precisão: {precisao * 100:.2f}%")
print(f"Sensibilidade: {sensibilidade * 100:.2f}%")
print(f"F1 Score: {f1 * 100:.2f}%")

# Plotar métricas em um gráfico de pizza
metricas = ['Acurácia', 'Precisão', 'Sensibilidade', 'F1 Score']
valores = [acuracia * 100, precisao * 100, sensibilidade * 100, f1 * 100]

plt.figure(figsize=(8, 8))
plt.pie(valores, labels=metricas, autopct='%1.1f%%', colors=['blue', 'green', 'red', 'purple'], startangle=140)
plt.title('Métricas de Desempenho do Modelo de COVID')
plt.axis('equal')  # Para garantir que o gráfico seja um círculo
plt.show()
