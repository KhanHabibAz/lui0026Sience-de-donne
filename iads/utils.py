# -*- coding: utf-8 -*-

"""
Package: iads
File: utils.py
Année: LU3IN026 - semestre 2 - 2025-2026, Sorbonne Université
"""


# Fonctions utiles
# Version de départ : Février 2026

# import externe
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
# ------------------------ 

def genere_dataset_uniform(d, nc, binf=-1, bsup=1):
    """ int * int * float^2 -> tuple[array, array]
        Hyp: n est pair
        d: nombre de dimensions de la description
        nc: nombre d'exemples de chaque classe
        les valeurs générées uniformément sont dans [binf,bsup]
    """
    
    # #####################
    # COMPLETER ICI (et enlever la ligne suivante qui lève une exception)
    # #####################
    
    data1=np.random.uniform(binf,bsup,(2*nc,d))
    labels=np.array([1 for i in range (nc)]+[-1 for i in range (nc)])
    return data1,labels


def genere_dataset_gaussian(positive_center, positive_sigma, negative_center, negative_sigma, nc):

    # 1. Tirage de la classe négative (-1)
    # On utilise multivariate_normal pour générer des points 2D
    data_neg = np.random.multivariate_normal(mean=negative_center, 
                                             cov=negative_sigma, 
                                             size=nc)
    
    # 2. Tirage de la classe positive (+1)
    data_pos = np.random.multivariate_normal(mean=positive_center, 
                                             cov=positive_sigma, 
                                             size=nc)
    
    # 3. Fusion des deux ensembles (bout à bout)
    # On empile les négatifs en haut, les positifs en bas
    data_desc = np.vstack((data_neg, data_pos))
    
    # 4. Création des labels correspondants
    # D'abord les nc labels -1, puis les nc labels +1
    data_labels = np.array([-1] * nc + [1] * nc)
    
    return data_desc, data_labels

def genere_train_test(desc_set, label_set, n_pos, n_neg):
    # 1. Séparation des indices par classe
    indices_pos = np.where(label_set == 1)[0]
    indices_neg = np.where(label_set == -1)[0]
    

    train_idx_pos = random.sample(list(indices_pos), n_pos)
    train_idx_neg = random.sample(list(indices_neg), n_neg)
    

    train_indices = train_idx_pos + train_idx_neg
    

    train_desc = desc_set[train_indices]
    train_label = label_set[train_indices]

    mask_test = np.ones(len(desc_set), dtype=bool)
    mask_test[train_indices] = False
    
    test_desc = desc_set[mask_test]
    test_label = label_set[mask_test]
    
    return (train_desc, train_label), (test_desc, test_label)



# ------------------------ REPRENDRE ICI LES FONCTIONS SUIVANTES DU TME 2:
# genere_dataset_uniform:
def genere_dataset_uniform(d, nc, binf=-1, bsup=1):
    """ int * int * float^2 -> tuple[array, array]
        Hyp: n est pair
        d: nombre de dimensions de la description
        nc: nombre d'exemples de chaque classe
        les valeurs générées uniformément sont dans [binf,bsup]
    """
    
    # #####################
    # COMPLETER ICI (et enlever la ligne suivante qui lève une exception)
    # #####################
    
    data1=np.random.uniform(binf,bsup,(2*nc,d))
    labels=np.array([1 for i in range (nc)]+[-1 for i in range (nc)])
    return data1,labels 

# genere_dataset_gaussian:
def genere_dataset_gaussian(positive_center, positive_sigma, negative_center, negative_sigma, nc):

    # 1. Tirage de la classe négative (-1)
    # On utilise multivariate_normal pour générer des points 2D
    data_neg = np.random.multivariate_normal(mean=negative_center, 
                                             cov=negative_sigma, 
                                             size=nc)
    
    # 2. Tirage de la classe positive (+1)
    data_pos = np.random.multivariate_normal(mean=positive_center, 
                                             cov=positive_sigma, 
                                             size=nc)
    
    # 3. Fusion des deux ensembles (bout à bout)
    # On empile les négatifs en haut, les positifs en bas
    data_desc = np.vstack((data_neg, data_pos))
    
    # 4. Création des labels correspondants
    # D'abord les nc labels -1, puis les nc labels +1
    data_labels = np.array([-1] * nc + [1] * nc)
    
    return data_desc, data_labels

# plot2DSet:
def plot2DSet(desc,labels,nom_dataset= "Dataset", avec_grid=True):    
    """ array * array * str * bool-> affichage
        nom_dataset (str): nom du dataset pour la légende
        avec_grid (bool) : True si on veut afficher la grille, False sinon
        la fonction doit utiliser la couleur 'red' pour la classe -1 et 'blue' pour la +1
    """

            #####################################
            # COMPLETER ICI (puis enlever la ligne suivante)
        # Tracé de l'ensemble des exemples :
    data2_negatifs = desc[labels==-1]
    data2_positifs = desc[labels==1]
    plt.scatter(data2_negatifs[:,0],data2_negatifs[:,1],marker='x', color="blue", label='classe -1')
    plt.scatter(data2_positifs[:,0],data2_positifs[:,1],marker='o', color="red", label='classe +1')
        
        # Informations d'affichage :
    plt.title("data2")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.grid()  # Grille: à mettre, ou pas
        
        # Visualisation du résultat
    if avec_grid :
            plt.show()

# plot_frontiere:
def plot_frontiere(desc_set, label_set, classifier, step=30):
    """ desc_set * label_set * Classifier * int -> NoneType
        Remarque: le 4e argument est optionnel et donne la "résolution" du tracé: plus il est important
        et plus le tracé de la frontière sera précis.        
        Cette fonction affiche la frontière de décision associée au classifieur
    """
    mmax=desc_set.max(0)
    mmin=desc_set.min(0)
    x1grid,x2grid=np.meshgrid(np.linspace(mmin[0],mmax[0],step),np.linspace(mmin[1],mmax[1],step))
    grid=np.hstack((x1grid.reshape(x1grid.size,1),x2grid.reshape(x2grid.size,1)))
    
    # calcul de la prediction pour chaque point de la grille
    res=np.array([classifier.predict(grid[i,:]) for i in range(len(grid)) ])
    res=res.reshape(x1grid.shape)
    # tracer des frontieres
    # colors[0] est la couleur des -1 et colors[1] est la couleur des +1
    plt.contourf(x1grid,x2grid,res,colors=["darksalmon","skyblue"],levels=[-1000,0,1000])



# ------------------------ COMPLETER LES INSTRUCTIONS DANS CETTE BOITE 
def create_XOR(n, var):
    """ int * float -> tuple[ndarray, ndarray]
        Hyp: n et var sont positifs
        n: nombre de points voulus
        var: variance sur chaque dimension
    """ 
    n_per_cluster = n // 4  # Nombre de points par gaussienne
    sigma = np.sqrt(var)    # L'écart-type est la racine de la variance

    # Génération des 4 clusters
    C1 = np.random.randn(n_per_cluster, 2) * sigma + [1, 1]   # Classe +1
    C2 = np.random.randn(n_per_cluster, 2) * sigma + [-1, -1] # Classe +1
    C3 = np.random.randn(n_per_cluster, 2) * sigma + [-1, 1]  # Classe -1
    C4 = np.random.randn(n_per_cluster, 2) * sigma + [1, -1]  # Classe -1

    # Concaténation des points
    data_xor = np.vstack((C1, C2, C3, C4))
    
    # Création des labels (-1 pour les classes C3 et C4, +1 pour C1 et C2)
    label_xor = np.hstack((-np.ones(n_per_cluster * 2), +np.ones(n_per_cluster * 2)))

    return data_xor, label_xor

def plot2DTrainTestSet(d_train,l_train, d_test,l_test, nom_dataset= "Dataset", avec_grid=True):    
    """ array * array array * array * str * bool-> affichage
        nom_dataset (str): nom du dataset pour la légende
        avec_grid (bool) : True si on veut afficher la grille, False sinon
        la fonction doit utiliser les couleurs suivantes:
        - pour les données d'apprentissage : la couleur 'red' pour la classe -1 et 'blue' pour la +1
        - pour les données de test : la couleur 'jaune' pour la classe -1 et 'verte' pour la +1
    """

    d_trainNeg=d_train[l_train==-1]
    d_trainPos=d_train[l_train==1]


    d_testNeg=d_test[l_test==-1]
    d_testPos=d_test[l_test==1]
    
    ###############################################
###############################################
    # Données d'apprentissage : 'x'
    plt.scatter(d_trainNeg[:,0], d_trainNeg[:,1], marker='x', color='red', label='Train -1')
    plt.scatter(d_trainPos[:,0], d_trainPos[:,1], marker='x', color='blue', label='Train +1')

    # Données de test : 'o'
    plt.scatter(d_testNeg[:,0], d_testNeg[:,1], marker='o', color='yellow', label='Test -1')
    plt.scatter(d_testPos[:,0], d_testPos[:,1], marker='o', color='green', label='Test +1')
    ###############################################
    ###############################################
    
    # Informations d'affichage :
    plt.title(nom_dataset)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.grid(avec_grid)  # Grille: à mettre, ou pas

    # Visualisation du résultat
    plt.show()

 




