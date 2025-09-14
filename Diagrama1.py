import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')
sns.set_palette("husl")
#1. Carga y Exploracion del dataset
print("="*60)
print("1. Carga y Exploracion del dataset")
print("="*60)

iris= load_iris()
df=pd.DataFrame(iris.data, columns=iris.feature_names)
df['target']=iris.target
df['species']=df['target'].apply(lambda x: iris.target_names[x])

print("Primeras 5 filas del dataset:")
print(df.head())
#2. Analisis Estatico - Media,Mediana y Desviacion Estandar
print("\n" + "="*60)
print("2. Analisis Estatico - Media,Mediana y Desviacion Estandar")
print("="*60)

stats_data=[]
features=iris.feature_names

for feature in features:
    mean_val=df[feature].mean()
    median_val=df[feature].median()
    std_val=df[feature].std()
    stats_data.append([features ,mean_val, median_val, std_val])

print(f"{feature}:")
print(f" Media:{mean_val:.2f}")
print(f" Mediana:{median_val:.2f}")
print(f" Desviacion estandar:{std_val:.2f}")
print()

stats_df = pd.DataFrame(stats_data , columns=['caracteristica','Media','Mediana','Desviacion Estandar'])

plt.figure(figsize=(14,8))

x_pos= np.arange(len(features))
width=0.25

plt.bar(x_pos - width, stats_df['Media'],width,label='Media', alpha=0.8, color='skyblue', edgecolor='black')
plt.bar(x_pos, stats_df['Mediana'], width, label='Mediana', alpha=0.8, color='lightgreen', edgecolor='black')
plt.bar(x_pos + width, stats_df['Desviacion Estandar'], width,label='Desviacion Estandar', alpha=0.8, color='salmon', edgecolor='black')


for i, (media,mediana,std) in enumerate(zip(stats_df['Media'],stats_df['Mediana'], stats_df['Desviacion Estandar'])):
    plt.text(i - width,media + 0.05,f'{media:.2f}', ha='center',va='bottom', fontweight='bold')
    plt.text(i,mediana + 0.05,f'{mediana:.2f}', ha='center',va='bottom', fontweight='bold')
    plt.text(i + width,std + 0.05,f'{std:.2f}', ha='center',va='bottom', fontweight='bold')

plt.xlabel('Caracteristicas del dataset IRIS' , fontsize=12, fontweight='bold')
plt.ylabel('valores', fontsize=12, fontweight='bold')
plt.title('Comparacion de Media, Mediana y Desviacion Estandar' , fontsize=14, fontweight='bold')
plt.xticks(x_pos,[f'{feat}\n(n={len(df[feat])})'for feat in features])
plt.legend()
plt.grid(axis='y', alpha=0.3)

table_data=[]
for i, row in stats_df.iterrows():
    table_data.append([
    row['caracteristica'],
    f"{row['Media']:.2f}",   
    f"{row['Mediana']:.2f}",  
    f"{row['Desviacion Estandar']:.2f}" 
    ])
plt.table(cellText=table_data,
    colLabels=['caracteristica','Media','Mediana','Desviacion Estandar'],          
    cellLoc='center',
    loc='bottom',
    bbox=[0.1, -0.5, 0.8, 0.3])

plt.tight_layout()
plt.subplots_adjust(bottom=0.3)
plt.show()
#3.Analisis Dispersion y valores atipicos
print("="*60)
print("3.Analisis Dispersion y valores atipicos")
print("="*60)

print("diagramas atipicos(fuera de Desviacion Estandar):")
for feature in features:
    mean=df[feature].mean()
    std=df[feature].std()
    lower_bound=mean - 2*std
    upper_bound=mean + 2*std
    outliers=df[(df[feature]<lower_bound) | (df[feature]> upper_bound)]

    print(f"{feature}:")
    print(f"Rango normal: [{lower_bound:.2f},{upper_bound:.2f}]")
    print(f"valores atipicos: {len(outliers)} ({len(outliers)/len(df)*100:.1f}%)")
    if len(outliers)>0:
        print(f" valores: {outliers[feature].values}")
    print()


plt.figure(figsize=(10,6))

colors=['lightblue', 'lightgreen', 'salmon' , 'orange']

bars =plt.bar(features, stats_df['Desviacion Estandar'], color=colors, edgecolor='black', alpha=0.7)
plt.title('Desviacion Estandar caracteristica', fontsize=14,fontweight='bold')
plt.ylabel('Desviacion Estandar', fontsize=12,fontweight='bold')
plt.xlabel('caracteristica', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)


for bar, std in zip(bars,stats_df['Desviacion Estandar']):
    height=bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
    f'{std:.2f}' ,ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()
#4.Resumen Estatico completo
print("\n" + "="*60)
print("4. Resumen Estatico completo:")
print("="*60)

print("resumen estadistico:")
print(df[features].describe().round(2))
print(f"\ncoeficiente variacion (CV= STD/Media):")
for feature in features:
    cv =(df[feature].std() / df[feature].mean())*100
    print(f"{feature}: {cv:.1}% de variacion relativa")

print(f"\n RangoIntercuartilico (IQR):")
for feature in features:
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    print(f"{feature}: IQR = {IQR:.2f}")







