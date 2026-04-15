# -*- coding: utf-8 -*-

"""
Package: iads
File: Classifiers.py
Année: LU3IN026 - semestre 2 - 2025-2026, Sorbonne Université
"""

# Classfieurs implémentés en LU3IN026
# Version de départ : Février 2026

# Import de packages externes
import numpy as np
import pandas as pd
import math

import copy

from abc import ABC, abstractmethod

# ---------------------------
# Fonctions utilitaires pour les arbres de décision

def classe_majoritaire(Y):
    """ Retourne la classe majoritaire du vecteur Y
        Y: array contenant les labels
    """
    valeurs, compte = np.unique(Y, return_counts=True)
    return valeurs[np.argmax(compte)]

def entropie(Y):
    """ Calcule l'entropie de Shannon du vecteur Y
        Y: array contenant les labels
        Formule: H(Y) = -sum(p_i * log2(p_i)) pour chaque classe i
    """
    valeurs, compte = np.unique(Y, return_counts=True)
    probas = compte / len(Y)
    # Ignorer les probabilités nulles pour éviter log(0)
    probas = probas[probas > 0]
    return -np.sum(probas * np.log2(probas))

# ---------------------------
# ------------------------ A COMPLETER :
# importation de la librairie abc:
from abc import ABC, abstractmethod

class Classifier(ABC):
    """ Classe (abstraite) pour représenter un classifieur
        Attention: cette classe est ne doit pas être instanciée.
    """
    __nombre_crees: int = 0  # Variable de classe pour compter le nombre de classifiers créés
    
    def __init__(self, input_dimension):
        """ Constructeur de Classifier
            Argument:
                - intput_dimension (int) : dimension de la description des exemples
            Hypothèse : input_dimension > 0
        """
        Classifier.__nombre_crees += 1
        self.__ident = Classifier.__nombre_crees  # identifiant du classifieur (unique)
        self.__dimension = input_dimension
        
    def get_dimension(self):
        """ Accesseur de la variable __dimension 
        """
        return self.__dimension
        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet 
        """
        return f'Classifier #{self.__ident} (d{self.__dimension})'
        
    @abstractmethod
    def train(self, desc_set, label_set) -> None:
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: array avec des descriptions
            label_set: array avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """        
        pass

    @abstractmethod
    def score(self,x) -> float:
        """ rend le score de prédiction sur x (valeur réelle)
            x: une description
        """
        pass
    
    @abstractmethod
    def predict(self, x) -> int:
        """ rend la prediction sur x (soit -1 ou soit +1)
            x: une description
        """
        pass

    def accuracy(self, desc_set, label_set) -> float:
        """ rend le taux d'exemples bien classés dans le dataset
            desc_set: array avec des descriptions
            label_set: array avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """


        l= np.array([ 1 if label_set[x] ==self.predict(desc_set[x]) else 0 for x in range(len(desc_set))  ] ) 

        return np.mean(l)


# ------------------------ A COMPLETER :

class ClassifierKNN(Classifier):
    """ Classe pour représenter un classifieur par K plus proches voisins.
        Cette classe hérite de la classe Classifier
    """
    def __init__(self, input_dimension, k):
        """ Constructeur de Classifier
            Argument:
                - intput_dimension (int) : dimension d'entrée des exemples
                - k (int) : nombre de voisins à considérer
            Hypothèse : input_dimension > 0
        """
        super().__init__(input_dimension)  # Appel du constructeur de la classe mère
        self.__k= k
        # les 2 variables suivantes seront utilisées dans la méthode train()
        self.__desc_set= None   
        self.__labels_set= None

        def __str__(self) -> str:
            """ rend une chaîne de caractères (méthode toString) """
            return f"ClassifierKNN (k={self.__k}, input_dimension={self.input_dimension})"

    def train(self, desc_set, label_set) -> None:
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: array avec des descriptions
            label_set: array avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """ 
        self.__desc_set=desc_set
        self.__labels_set=label_set


    def score(self,x) -> float:
        """ rend la proportion de +1 parmi les k ppv de x (valeur réelle)
            x: une description : un array
        """
        dists=np.linalg.norm(self.__desc_set-x,axis=1)
        indices_tries=np.argsort(dists)
        k_indices=indices_tries[:self.__k]
        result=[self.__labels_set[i] for i in k_indices]
        n=np.mean(np.array(result) == 1)
        return 2*(n-0.5)


        
        
    
    def predict(self, x) -> int:
        """ rend la prediction sur x (-1 ou +1)
            x: une description : un array
        """
        n=self.score(x)
        if n>= 0 :
            return 1 
        else  :
            return -1 


# ------------------------ A COMPLETER :
class ClassifierLineaireRandom(Classifier):
    """ Classe pour représenter un classifieur linéaire aléatoire
        Cette classe hérite de la classe Classifier
    """
    
    def __init__(self, input_dimension):
        """ Constructeur de Classifier
            Argument:
                - intput_dimension (int) : dimension de la description des exemples
            Hypothèse : input_dimension > 0
        """
        super().__init__(input_dimension)
        ########### A COMPLETER -> les variables d'instances doivent être privées
        self.__w =  np.random.randn(input_dimension)
        self.__input_dimension=input_dimension
        
    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet 
        """
        return f"ClassifierLineaireRandom (dim={self.__input_dimension})"
     
    def train(self, desc_set, label_set) -> None:
        """ Permet d'entrainer le modele sur l'ensemble donné
            desc_set: array avec des descriptions
            label_set: array avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """        
        pass 

    def score(self,x) -> float:
        """ rend la proportion de +1 parmi les k ppv de x (valeur réelle)
            x: une description : un array
        """
        return np.dot(x, self.__w) 
    
    def predict(self, x) -> int:
        """ rend la prediction sur x (-1 ou +1)
            x: une description : un array
        """
        if self.score(x) >= 0.0:
            return 1
        else:
            return -1



class ClassifierPerceptronTME3(Classifier):
    """ Perceptron de Rosenblatt (sans biais) """
    
    def __init__(self, input_dimension, learning_rate=0.01, init=True, verbose=False):
        super().__init__(input_dimension)
        self.learning_rate = learning_rate
        self.input_dimension = input_dimension
        
        if init:
            self.w = np.zeros(input_dimension)
        else:
            self.w = (np.random.rand(input_dimension) * 2 - 1) * 0.001
            
        # Initialisation de la liste pour mémoriser les poids
        self._allw = [self.w.copy()]
            
        if verbose:
            print(f"Initialisation Perceptron (learning rate= {self.learning_rate}) w= {self.w}")

    def train_step(self, desc_set, label_set, stabilised=False):
        """ Réalise une unique itération sur tous les exemples du dataset """
        idx = list(range(len(desc_set)))
        np.random.shuffle(idx)

        # On boucle sur les indices mélangés
        for i in idx:
            x_i = desc_set[i]
            y_i = label_set[i]
            
            prediction_score = self.score(x_i)
            

            modified = False

            if stabilised:

                if y_i * prediction_score < 1:
                    self.w = self.w + self.learning_rate * (y_i - prediction_score) * x_i
                    modified = True
            else:
                # Perceptron classique
                if y_i * prediction_score <= 0:
                    self.w = self.w + self.learning_rate * y_i * x_i
                    modified = True

            if modified:
                self._allw.append(self.w.copy())

    def train(self, desc_set, label_set, nb_max=100, seuil=0.001, stabilised=False, verbose=False):
        """ Apprentissage complet """
        liste_diff = []
        for i in range(nb_max):
            ancienW = self.w.copy()
            
            # Transmission de l'argument stabilised
            self.train_step(desc_set, label_set, stabilised=stabilised)

            d = np.linalg.norm(self.w - ancienW)
            liste_diff.append(d)
            
            if d < seuil:
                if verbose:
                    print(f"Convergence atteinte à l'itération {i}")
                break
                
        return liste_diff

    def score(self, x):
        """ Produit scalaire entre x et w (sans biais) """
        
        return np.dot(x, self.w)
    
    def predict(self, x):
        """ Prediction +1 ou -1 """
        return 1 if self.score(x) > 0 else -1

    def __str__(self) -> str:
        return f"PerceptronTME3(dim={self.input_dimension}, lr={self.learning_rate})"

    def get_allw(self):
        """ Permet de récupérer l'historique des poids """
        return self._allw

class ClassifierPerceptron(Classifier):
    """ Perceptron de Rosenblatt
    """
    def __init__(self, input_dimension, learning_rate=0.01, init=True, verbose=False):
        super().__init__(input_dimension)

        self.learning_rate = learning_rate
        self.input_dimension=input_dimension+1
        
        

        if init:
            self.w = np.zeros(self.input_dimension)
        else:
            self.w = (np.random.rand(self.input_dimension) * 2 - 1) * 0.001

        
        self._allw=[self.w.copy()]
            
        if verbose:

            print(f"Initialisation Perceptron (learning rate= {self.learning_rate}) w= {self.w}")

    def train_step(self, desc_set, label_set,stabilised=False):
        """ Réalise une unique itération sur tous les exemples du dataset """
        
        idx = list(range(len(desc_set)))


        np.random.shuffle(idx)
        
        # On boucle sur les indices mélangés
        for i in idx:
            x_i = desc_set[i]
            y_i = label_set[i]
            

            prediction_score = self.score(x_i)
            
            xBis=np.append(x_i,-1)
            if stabilised :
                if y_i*prediction_score <1 :
                    self.w = self.w + self.learning_rate * (y_i - prediction_score) * xBis
            else :
                if y_i * prediction_score <= 0:
                
                    self.w = self.w + self.learning_rate * y_i * xBis

        self._allw.append(self.w.copy())
        


     
    def train(self, desc_set, label_set, nb_max=100, seuil=0.0001,stabilised=False, verbose=False ):
        """ Apprentissage complet """
        liste_diff = []
        for i in range(nb_max):
    
            ancienW = self.w.copy()
            
            self.train_step(desc_set, label_set,stabilised)
            

            d = np.linalg.norm(self.w - ancienW)
            liste_diff.append(d)
            
            
            if d < seuil:
                if verbose:
                    print(f"Convergence atteinte à l'itération {i}")
                break
        
        return liste_diff

    def score(self, x):

   
        xBis=np.append(x,-1)
        return np.dot(xBis, self.w)
    
    def predict(self, x):
        """ Prediction +1 ou -1 """
        
        return 1 if self.score(x) > 0 else -1

    def __str__(self) -> str:
        return f"Perceptron(dim={self.input_dimension}, lr={self.learning_rate})"

    def get_allw(self) :
        return self._allw

# Donner la définition de la classe ClassifierMultiOAA

# Vous pouvez avoir besoin d'utiliser la fonction deepcopy de la librairie standard copy:
import copy 


# ------------------------ A COMPLETER :

class ClassifierMultiOAA(Classifier):
    """ Classifieur multi-classes
    """
    def __init__(self, cl_bin):
        """ Constructeur de Classifier
            Argument:
                - input_dimension (int) : dimension de la description des exemples (espace originel)
                - cl_bin: classifieur binaire positif/négatif
            Hypothèse : input_dimension > 0
        """
        self.cl_ref=cl_bin
        self.lisClass=[]
        
        
        
    def train(self, desc_set, label_set):
        """ Permet d'entrainer le modele sur l'ensemble donné
            réalise une itération sur l'ensemble des données prises aléatoirement
            desc_set: ndarray avec des descriptions
            label_set: ndarray avec les labels correspondants
            Hypothèse: desc_set et label_set ont le même nombre de lignes
        """  
        self.classes=np.unique(label_set)
        for c in self.classes :
            cl_clone=copy.deepcopy(self.cl_ref)
            y_tmp=np.where(label_set==c,1,-1)
            cl_clone.train(desc_set,y_tmp)

            self.lisClass.append(cl_clone)
            
        
        
    
    def score(self,x):
        """ rend le score de prédiction sur x (valeur réelle)
            x: une description
        """
      

  
        scores=[l.score(x) for l in self.lisClass]
        return scores
        
    def predict(self, x):
        """ rend la prediction sur x (soit -1 ou soit +1)
            x: une description
        """
        scores=self.score(x)
        index_max = np.argmax(scores)
        
        # On convertit cet indice en vrai label (ex: si self.classes[3] est le chiffre '4')
        return self.classes[index_max]
        

############################## A COMPLETER 
class ClassifierPerceptronStable(ClassifierPerceptron):
    """ Perceptron de Rosenblatt stabilisé
    """
    def __init__(self, input_dimension, learning_rate=0.01, init=True,verbose=False):
        """ Constructeur de Classifier
            Argument:
                - input_dimension (int) : dimension de la description des exemples (>0)
                - learning_rate (par défaut 0.01): epsilon
                - init est le mode d'initialisation de w:
                    - si True (par défaut): initialisation à 0 de w,
                    - si False : initialisation par tirage aléatoire de valeurs petites
                - verbose: pour dire si on veut afficher la valeur d'initialisation
        """
        super().__init__(input_dimension, learning_rate, init,verbose)  # Appel du constructeur de la classe mère
        if verbose:
            print(f"{super().__str__()} (stabilise)")

    def __str__(self) -> str:
        """ rend une chaîne de caractères (méthode toString)
            Par exemple, pour afficher des informations sur l'objet
        """
        ################### A COMPLETER
        return f"Perceptron Stabilisé - Vecteur de poids (w) : {self.w}"

    
    def train(self, desc_set, label_set, nb_max=100, seuil=0.001,stabilised=True, verbose=False):
        """ Apprentissage itératif du perceptron sur le dataset donné.
            Arguments:
                - desc_set: array avec des descriptions
                - label_set: array avec les labels correspondants
                - nb_max (par défaut: 100) : nombre d'itérations maximale
                - seuil (par défaut: 0.01) : seuil de convergence
                - verbose (par défaut: False): affichage de messages d'information
            Retour: la fonction rend une liste
                - liste des valeurs de norme de différences
        """
        ################### A COMPLETER        
        return super().train(desc_set, label_set, nb_max=100, seuil=0.001,stabilised=True )

