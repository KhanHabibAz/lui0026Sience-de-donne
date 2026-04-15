# -*- coding: utf-8 -*-

"""
Package: iads
File: evaluation.py
Année: LU3IN026 - semestre 2 - 2025-2026, Sorbonne Université
"""

# ---------------------------
# Fonctions d'évaluation de classifieurs

# import externe
import numpy as np
import pandas as pd

# ------------------------ 
def crossval(X, Y, n_iterations, iteration):
    t=len(X)//n_iterations

    start=iteration*t
    end=iteration*t +t

    Xtest=X[start:end]
    Ytest=Y[start:end]
    Xapp =np.concatenate((X[:start],X[end:]))
    Yapp = np.concatenate((Y[:start], Y[end:]))
    
    
    return Xapp, Yapp, Xtest, Ytest

def crossval_strat(X, Y, n_iterations, iteration):
    """
    Validation croisée stratifiée qui s'adapte à n'importe quel nombre de classes.
    """
    # 1. On trouve toutes les classes uniques dans Y (ex: 0, 1, 2... 9)
    classes = np.unique(Y)
    
    # 2. On prépare des listes pour stocker les morceaux de chaque classe
    Xapp_list, Yapp_list, Xtest_list, Ytest_list = [], [], [], []
    
    # 3. On boucle sur chaque classe pour faire le découpage
    for c in classes:
        # On isole les données de la classe 'c'
        idx = (Y == c)
        Xc = X[idx]
        Yc = Y[idx]
        
        # On découpe cette classe spécifiquement
        Xapp_c, Yapp_c, Xtest_c, Ytest_c = crossval(Xc, Yc, n_iterations, iteration)
        
        # On stocke les morceaux
        Xapp_list.append(Xapp_c)
        Yapp_list.append(Yapp_c)
        Xtest_list.append(Xtest_c)
        Ytest_list.append(Ytest_c)
        
    # 4. On recolle tous les morceaux d'apprentissage ensemble, et pareil pour le test
    Xapp = np.concatenate(Xapp_list)
    Yapp = np.concatenate(Yapp_list)
    Xtest = np.concatenate(Xtest_list)
    Ytest = np.concatenate(Ytest_list)
    
    return Xapp, Yapp, Xtest, Ytest

def analyse_perfs(L):
    """
    Prend une liste de performances L et renvoie le tuple (moyenne, écart_type).
    """
    moyenne = np.mean(L)
    ecart_type = np.std(L)
    
    return moyenne, ecart_type
    
import copy
def validation_croisee(C, DS, nb_iter, verbose = False):
    """ Classifieur * tuple[array, array] * int -> tuple[ list[float], float, float]
        Arguments:
            - C (Classifieur): un classifieur déjà défini (mais pas entraîné) 
            - DS (tuple[array,array]: un tuple composé d'un dataset (data, labels)
            - nb_iter (int): nombre d'itérations à réaliser
            - verbose: pour dire si on veut afficher des messages au cours de l'exécution
        Retour: tuple[ list[float], float, float]
            - triplet contenant la liste des performances obtenues, la performance moyenne et l'écart type
    """
    #############
    X, Y = DS
    perf_list=[]
    for i in range(nb_iter) :
        Xapp, Yapp, Xtest, Ytest = crossval(X, Y, nb_iter, i) 
        classif=copy.deepcopy(C)  
        classif.train(Xapp,Yapp )
        perf_train = classif.accuracy(Xapp, Yapp)
        perf_test = classif.accuracy(Xtest, Ytest)
        perf_list.append(perf_test)

        if verbose:
            print(f"Itération {i+1}: taille base app.= {len(Xapp)}\t taille base test= {len(Xtest)}")
            print(f"\t Taux de bonne classif train: \t {perf_train:.4f}")
            print(f"\t Taux de bonne classif test: \t {perf_test:.4f}")

    moyenne, ecart_type = analyse_perfs(perf_list)
    
    return perf_list, moyenne, ecart_type
        
        
        
        
    
    #############    
    

