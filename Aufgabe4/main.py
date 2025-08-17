from ggplot import ggplot
from sklearn.cluster import KMeans
from kmodes.kprototypes import KPrototypes
import matplotlib.pyplot as plt
import pandas as pd
import plotnine as plotnine
from numpy import concatenate
from sklearn.manifold import TSNE



df = pd.read_csv('pinguin_kundendaten_clustered.csv', sep=";").copy()
df["Lieblingsfisch_Code"] = df["Lieblingsfisch"].astype("category").cat.codes

df_clustering_data = df[['Lieblingsfisch_Code', 'Besuchshaeufigkeit', 'Ausgaben_pro_Besuch' ]]
kproto =  KPrototypes(n_clusters=3, init='Cao')
df['Cluster'] = kproto.fit_predict(df_clustering_data, categorical=[0])

print(df_clustering_data)
print(kproto.cluster_centroids_)

cluster_summary = df.groupby("Cluster").agg({
    "Lieblingsfisch": lambda x: x.mode()[0],
    "Besuchshaeufigkeit": "mean",
    "Ausgaben_pro_Besuch": "mean",
    "Pinguin_ID": "count"
}).rename(columns={"Pinguin_ID": "Anzahl_Kunden"})

print(cluster_summary)

# Choose optimal K using Elbow method
'''dfMatrix = features_for_clustering.to_numpy()


cost = []
for cluster in range(1, 10):
    try:
        kprototype = KPrototypes(n_jobs = -1, n_clusters = cluster, init = 'Huang', random_state = 0)
        kprototype.fit_predict(dfMatrix, categorical = num_indices)
        cost.append(kprototype.cost_)
        print('Cluster initiation: {}'.format(cluster))
    except:
        break
# Converting the results into a dataframe and plotting them
df_cost = pd.DataFrame({'Cluster':range(1, 10), 'Cost':cost})
df_cost.plot(x='Cluster')

#plt.plot(df_cost)
plt.ylabel('Cost')
plt.xlabel('Number of Clusters')

print(df_cost)
plt.show()'''



#print(df_encoded.to_string())
#print(kmeans.cluster_centers_)
