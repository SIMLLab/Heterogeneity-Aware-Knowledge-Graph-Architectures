import collections
import numpy as np


def construct_kg(kgTriples):
    print('Generate Knowledge Graph Index Map')
    kg = dict()
    for triple in kgTriples:
        head = triple[0]
        relation = triple[1]
        tail = triple[2]
        if head not in kg:
            kg[head] = []
        kg[head].append((tail, relation))
        if tail not in kg:
            kg[tail] = []
        kg[tail].append((head, relation))
    return kg


def getKgIndexsFromKgTriples(kg_triples):
    kg_indexs = collections.defaultdict(list)
    for h, r, t in kg_triples:
        kg_indexs[str(h)].append([int(t), int(r)]) # Tail Entities and Relations Corresponding to the Head Entity
    return kg_indexs


def filetDateSet(dataSet, user_pos):
    return [i for i in dataSet if str(i[0]) in user_pos]


# Obtain Entity Adjacency List and Relation Adjacency List from the KG Adjacency List
def construct_adj(neighbor_sample_size, kg_indexes, entity_num):
    print('Generate Entity Adjacency List and Relation Adjacency List')
    adj_entity = np.zeros([entity_num, neighbor_sample_size], dtype=np.int64)
    adj_relation = np.zeros([entity_num, neighbor_sample_size], dtype=np.int64)
    for entity in range(entity_num):
        neighbors = kg_indexes[str(entity)]
        n_neighbors = len(neighbors)
        if n_neighbors == 0:
            continue
        if n_neighbors >= neighbor_sample_size:
            sampled_indices = np.random.choice(list(range(n_neighbors)),
                                               size=neighbor_sample_size, replace=False)
        else:
            sampled_indices = np.random.choice(list(range(n_neighbors)),
                                               size=neighbor_sample_size, replace=True)
        adj_entity[entity] = np.array([neighbors[i][0] for i in sampled_indices])
        adj_relation[entity] = np.array([neighbors[i][1] for i in sampled_indices])
    return adj_entity, adj_relation
