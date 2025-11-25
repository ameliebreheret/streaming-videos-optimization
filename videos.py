# -*- coding: utf-8 -*-
import sys
import time
import gurobipy as gp
from gurobipy import GRB

def parse_input(filepath):
    """
    Parse le fichier d'entrée au format spécifié par le Hash Code 2017.
    """
    print(f"Reading dataset from {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        # Lecture de tout le contenu et découpage par espaces blancs
        content = f.read().split()
    
    iterator = iter(content)
    
    try:
        # Header: V (Videos), E (Endpoints), R (Requests), C (Caches), X (Capacity)
        V = int(next(iterator))
        E = int(next(iterator))
        R = int(next(iterator))
        C = int(next(iterator))
        X = int(next(iterator))
        
        # Tailles des vidéos
        video_sizes = [int(next(iterator)) for _ in range(V)]
        
        # Endpoints
        endpoints = []
        for _ in range(E):
            L_D = int(next(iterator)) # Latence Data Center
            K = int(next(iterator))   # Nombre de caches connectés
            cache_links = {}
            for _ in range(K):
                c_id = int(next(iterator))
                l_c = int(next(iterator))
                cache_links[c_id] = l_c
            endpoints.append({'L_D': L_D, 'links': cache_links})
            
        # Requêtes
        requests = []
        for _ in range(R):
            Rv = int(next(iterator)) # ID Video
            Re = int(next(iterator)) # ID Endpoint
            Rn = int(next(iterator)) # Nombre de requêtes
            requests.append({'v': Rv, 'e': Re, 'n': Rn})
            
        print(f"Data loaded: {V} videos, {E} endpoints, {R} requests, {C} caches.")
        return V, E, R, C, X, video_sizes, endpoints, requests

    except StopIteration:
        print("Erreur: Format de fichier inattendu.")
        sys.exit(1)

def solve_videos(filepath):
    # 1. Parsing des données
    V, E, R, C, X, video_sizes, endpoints, requests = parse_input(filepath)
    
    # 2. Création du modèle Gurobi
    print("Building Gurobi model...")
    model = gp.Model("streaming_videos")
    
    # Paramètres du solveur demandés
    model.Params.MIPGap = 0.005  # 0.5% gap
    model.Params.OutputFlag = 1   # Afficher les traces
    model.Params.TimeLimit = 600  # Sécurité (10 minutes max), optionnel
    
    # --- Variables de décision ---
    # x[v, c] = 1 si la vidéo v est dans le cache c
    # Note: On ne crée des variables x que si la vidéo est demandée au moins une fois
    # et pourrait potentiellement être mise dans ce cache.
    x = {} 
    
    # y[r, c] = 1 si la requête r est servie par le cache c
    # On ne crée cette variable que si le cache c est connecté au endpoint de la requête
    # ET que la latence cache < latence datacenter.
    y = {}
    
    # --- Construction de la Fonction Objectif (Maximiser le gain) ---
    # Gain = Somme (nb_requetes * (Latence_DC - Latence_Cache))
    obj_expr = 0
    
    # Dictionnaire pour suivre quels x[v,c] sont nécessaires pour les contraintes de lien
    needed_x = set()
    
    print("Creating variables and objective...")
    
    for r_idx, req in enumerate(requests):
        video_id = req['v']
        endpoint_id = req['e']
        num_requests = req['n']
        ep_data = endpoints[endpoint_id]
        L_D = ep_data['L_D']
        
        # Pour chaque cache connecté à cet endpoint
        for c_id, L_c in ep_data['links'].items():
            # On ne considère le cache que si on gagne du temps
            gain = L_D - L_c
            if gain > 0:
                # Variable y: cette requête est-elle servie par ce cache ?
                y[r_idx, c_id] = model.addVar(vtype=GRB.BINARY, name=f"y_{r_idx}_{c_id}")
                
                # Ajout à l'objectif
                obj_expr += (gain * num_requests) * y[r_idx, c_id]
                
                # On note qu'on aura besoin de la variable x[video_id, c_id]
                needed_x.add((video_id, c_id))

    model.setObjective(obj_expr, GRB.MAXIMIZE)

    # Création des variables X nécessaires
    for (v, c) in needed_x:
        x[v, c] = model.addVar(vtype=GRB.BINARY, name=f"x_{v}_{c}")

    # --- Contraintes ---
    print("Adding constraints...")
    
    # 1. Capacité des caches : Somme (taille_video * x_vc) <= X pour chaque cache
    # On regroupe les x par cache
    x_by_cache = {c: [] for c in range(C)}
    for (v, c), var in x.items():
        x_by_cache[c].append((video_sizes[v], var))
        
    for c in range(C):
        if x_by_cache[c]: # Si le cache est utilisé
            model.addConstr(
                gp.quicksum(size * var for size, var in x_by_cache[c]) <= X, 
                name=f"Cap_{c}"
            )

    # 2. Une requête est servie par AU PLUS un cache (ou par le DC, implicite)
    # Pour chaque requête, somme(y_rc) <= 1
    # On regroupe les y par requête
    y_by_req = {}
    for (r_idx, c_id), var in y.items():
        if r_idx not in y_by_req:
            y_by_req[r_idx] = []
        y_by_req[r_idx].append(var)
        
    for r_idx, vars_list in y_by_req.items():
        model.addConstr(gp.quicksum(vars_list) <= 1, name=f"OneSource_{r_idx}")

    # 3. Contrainte de lien : y_rc <= x_vc
    # Une requête ne peut être servie par un cache que si la vidéo y est.
    for (r_idx, c_id), y_var in y.items():
        video_id = requests[r_idx]['v']
        model.addConstr(y_var <= x[video_id, c_id], name=f"Link_{r_idx}_{c_id}")

    # --- Résolution ---
    print("Exporting model to videos.mps...")
    model.write("videos.mps")

    print("Optimizing...")
    model.optimize()

    # --- Génération de la sortie ---
    if model.SolCount > 0:
        print(f"Solution found! Objective: {model.ObjVal}")
        generate_output(C, x)
    else:
        print("No solution found.")

def generate_output(num_caches, x_vars):
    """
    Génère le fichier videos.out au format attendu.
    Format:
    N (nombre de caches utilisés)
    ID_Cache V0 V1 V2...
    """
    print("Writing videos.out...")
    
    # Organiser les résultats: Cache ID -> Liste de Vidéos
    cache_content = {}
    
    for (v, c), var in x_vars.items():
        # On vérifie si la variable est à 1 (avec une tolérance pour les flottants)
        if var.X > 0.5:
            if c not in cache_content:
                cache_content[c] = []
            cache_content[c].append(str(v))
            
    with open('videos.out', 'w', encoding='utf-8') as f:
        # Nombre de caches décrits
        f.write(f"{len(cache_content)}\n")
        
        for c_id, videos in cache_content.items():
            # Ligne: ID_Cache Video1 Video2 ...
            line = f"{c_id} {' '.join(videos)}\n"
            f.write(line)
    
    print("Done.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python videos.py [path_to_dataset]")
        sys.exit(1)
    
    dataset_path = sys.argv[1]
    solve_videos(dataset_path)