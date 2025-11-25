

import argparse
import random
import time
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, accuracy_score, roc_curve
from tqdm import tqdm  # Generate a progress bar
import load_gat, dataloader4KGNN
import copy
from utils import evaluate
from torch.utils.data import DataLoader
import sklearn.metrics as m
import math

# >>> add imports for plotting
import matplotlib.pyplot as plt
import os

# >>> add imports for embedding visualization
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
try:
    import umap.umap_ as umap
    _has_umap = True
except Exception:
    _has_umap = False


# >>> small helpers to save plots
def _ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def plot_roc_pr(curves, out_dir, title_suffix=""):
    _ensure_dir(out_dir)
    # ROC
    plt.figure()
    plt.plot(curves["roc"]["fpr"], curves["roc"]["tpr"])
    plt.plot([0,1], [0,1], linestyle='--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"ROC{title_suffix}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"ROC{title_suffix}.png"), dpi=200)
    plt.close()

    # PR
    plt.figure()
    plt.plot(curves["pr"]["recall"], curves["pr"]["precision"])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PR{title_suffix}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"PR{title_suffix}.png"), dpi=200)
    plt.close()

def plot_bars(values, labels, out_path, title, xlab, ylab):
    _ensure_dir(os.path.dirname(out_path) or ".")
    plt.figure()
    x = np.arange(len(values))
    plt.bar(x, values)
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_lines(x, y_list, legends, out_path, title, xlab, ylab):
    _ensure_dir(os.path.dirname(out_path) or ".")
    plt.figure()
    for y in y_list:
        plt.plot(x, y, marker='o')
    if legends:
        plt.legend(legends)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_scatter_2d(X2d, labels, out_path, title, xlab="Dim-1", ylab="Dim-2"):
    _ensure_dir(os.path.dirname(out_path) or ".")
    plt.figure()
    plt.scatter(X2d[:, 0], X2d[:, 1], c=labels, s=12, alpha=0.85)
    plt.xlabel(xlab); plt.ylabel(ylab); plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()

def reduce_2d(X, method="tsne", random_state=42):
    n = X.shape[0]
    # t-SNE needs perplexity < n; choose a safe value
    perplexity = max(5, min(30, n - 1))
    if method == "umap" and _has_umap and n > 2:
        reducer = umap.UMAP(n_components=2, random_state=random_state)
        return reducer.fit_transform(X)
    reducer = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=random_state)
    return reducer.fit_transform(X)

def kmeans_colors(X, max_k=12, random_state=42):
    n = X.shape[0]
    k = max(2, min(max_k, int(np.sqrt(max(1, n)))))  # auto k
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    return km.fit_predict(X)


def eval_classification(labels, logits):
    # labels, logits are torch tensors; convert to numpy
    labels_np = labels.detach().cpu().numpy()
    logits_np = logits.detach().cpu().numpy()

    auc = roc_auc_score(y_true=labels_np, y_score=logits_np)

    # PR curve
    p, r, t_pr = precision_recall_curve(y_true=labels_np, probas_pred=logits_np)
    aupr = m.auc(r, p)

    # ROC curve
    fpr, tpr, t_roc = roc_curve(labels_np, logits_np)

    # Youden threshold
    spc = 1 - fpr
    j_scores = tpr - fpr
    best_youden, youden_thresh, youden_sen, youden_spc = sorted(zip(j_scores, t_roc, tpr, spc))[-1]
    youden_thresh = float(np.round(youden_thresh, 3))
    print(youden_thresh)

    predicted_label = (logits_np >= youden_thresh).astype(int)
    p_1 = evaluate.precision(y_true=labels_np, y_pred=predicted_label)
    r_1 = evaluate.recall(y_true=labels_np, y_pred=predicted_label)
    acc = accuracy_score(y_true=labels_np, y_pred=predicted_label)
    f1 = f1_score(y_true=labels_np, y_pred=predicted_label)

    curves = {
        "roc": {"fpr": fpr, "tpr": tpr},
        "pr": {"precision": p, "recall": r}
    }
    return p_1, r_1, acc, auc, aupr, f1, curves


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    now = time.strftime("%Y-%m-%d-%H_%M", time.localtime(time.time()))
    hours = time.strftime("%Y-%m-%d-%H_%M", time.localtime(time.time()))

    parser = argparse.ArgumentParser()
    parser.add_argument('--CV', type=int, default=1, help='the number of CV')
    parser.add_argument('--n_epochs', type=int, default=100, help='the number of epochs')
    parser.add_argument('--n_heads', type=int, default=2, help='the number of multi-head')
    parser.add_argument('--n_neighbors', type=int, default=6, help='the number of neighbors to be sampled')

    parser.add_argument('--e_dim', type=int, default=64, help='dimension of user and entity embeddings')
    parser.add_argument('--r_dim', type=int, default=64, help='dimension of user and relation embeddings')
    parser.add_argument('--n_iter', type=int, default=3,
                        help='number of iterations when computing entity representation')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')  # OS
    parser.add_argument('--l2_weight', type=float, default=1e-4, help='weight of l2 regularization')
    parser.add_argument('--patience', type=int, default=10,
                        help='how long to wait after last time validation loss improved')
    parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')  # OS
    # parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--dropout', type=float, default=0.01, help='dropout')
    parser.add_argument('--train_test_mode', type=int, default=1, help='Judeg train or test.')

    # >>> GCL hyperparams (NEW)
    parser.add_argument('--gcl_weight', type=float, default=0.1, help='weight for GCL auxiliary loss')
    parser.add_argument('--gcl_tau', type=float, default=0.2, help='temperature for InfoNCE')
    parser.add_argument('--gcl_feat_drop', type=float, default=0.2, help='feature dropout prob for contrastive views')

    args = parser.parse_args(['--l2_weight', '1e-4'])

    auc_all = []
    aupr_all = []
    acc_all = []

    for cv in range(1):
        auc_cv = []
        aupr_cv = []
        acc_cv = []

        drug1, drug2, cells, triples = load_gat.readRecData(path='KGANSynergy/data_set/DrugCombDB/comb_final.txt')  # Read drug combination synergy data
        entitys, relations, kgTriples = load_gat.readKGData(path='KGANSynergy/data_set/DrugCombDB/kg_final2.txt')  # Read knowledge graph data
        kg_indexes = dataloader4KGNN.getKgIndexsFromKgTriples(kgTriples)  # Obtain triples

        adj_entity, adj_relation = dataloader4KGNN.construct_adj(args.n_neighbors, kg_indexes, len(entitys))

        # Inspect adj_entity and adj_relation
        print("Max entity ID:", max(entitys))
        print("adj_entity shape:", adj_entity.shape)
        print("Max index in adj_entity:", np.max(adj_entity))
        print("Min index in adj_entity:", np.min(adj_entity))
        adj_entity = torch.LongTensor(adj_entity)
        adj_relation = torch.LongTensor(adj_relation)

        loss_fcn = nn.BCELoss()
        np.random.seed(23)
        random.shuffle(triples)
        triples_DF = pd.DataFrame(triples)

        test_fold = 0
        for i in range(5):
            auc_kfold = []
            aupr_kfold = []
            acc_kfold = []
            idx_test = np.where(triples_DF[4] == test_fold)
            idx_train = np.where(triples_DF[4] != test_fold)
            test_set = [triples[xx] for xx in idx_test[0]]
            train_set = [triples[xx] for xx in idx_train[0]]
            print(len(train_set) // args.batch_size)

            net = KGANS(args, max(entitys) + 1, max(relations) + 1,
                        args.e_dim, args.r_dim, adj_entity, adj_relation)
            net = net.to(device) 

            optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=5e-4)

            if args.train_test_mode == 1:
                t_total = time.time()
                # Create 'model' directory if it doesn't exist
                if not os.path.exists('model'):
                    os.makedirs('model')
                for e in range(args.n_epochs):
                    net.train()
                    all_loss = 0.0
                    all_bce = 0.0
                    all_gcl = 0.0
                    n_batches = 0

                    for u1, u2, c, r, fold in DataLoader(train_set, batch_size=args.batch_size, shuffle=True):
                        u1 = u1.to(device)
                        u2 = u2.to(device)
                        c = c.to(device)
                        r = r.to(device)
                        
                        logits = net(u1, u2, c)

                        optimizer.zero_grad()

                        # BCE loss
                        bce = loss_fcn(logits, r.float())
                        loss = bce

                        # >>> add GCL loss (only if weight > 0)
                        if getattr(net, 'gcl_weight', 0.0) > 0 and net.training:
                            gcl = net.gcl_loss(u1, u2, c)
                            loss = loss + net.gcl_weight * gcl
                        else:
                            gcl = torch.tensor(0.0)

                        loss.backward()
                        optimizer.step()

                        all_loss += float(loss.item())
                        all_bce  += float(bce.item())
                        all_gcl  += float(gcl.item())
                        n_batches += 1

                    loss_train = all_loss / max(1, n_batches)
                    bce_train  = all_bce  / max(1, n_batches)
                    gcl_train  = all_gcl  / max(1, n_batches)

                    print('[test_fold {}, epoch {}], avg_loss={:.4f} | BCE={:.4f} | GCL={:.4f}'.format(
                        test_fold, e, loss_train, bce_train, gcl_train))

                    # early stop
                    if e == 0:
                        best_train_loss = loss_train
                        torch.save(net.state_dict(), 'model/{}_decoder{}.pkl'.format(now, test_fold))
                        print("save model")
                        earlystop_count = 0
                    else:
                        if best_train_loss > loss_train:
                            best_train_loss = loss_train
                            torch.save(net.state_dict(), 'model/{}_decoder{}.pkl'.format(now, test_fold))
                            print("save model")
                            earlystop_count = 0
                        if earlystop_count != args.patience:
                            earlystop_count += 1
                        else:
                            print("early stop!!!!")
                            break

                print("\nOptimization Finished!")
                print("Total time elapsed: {:.4f}s".format(time.time() - t_total))


            # ---- Evaluation on this fold ----

            net = KGANS(args, max(entitys) + 1, max(relations) + 1,
                        args.e_dim, args.r_dim, adj_entity, adj_relation)
            net.load_state_dict(torch.load('model/{}_decoder{}.pkl'.format(now, test_fold), 
                                            map_location=device))
            net = net.to(device)

            
            test_set = torch.LongTensor(test_set)
            with torch.no_grad():
                net.eval()
                drug1_ids = test_set[:, 0].to(device) 
                drug2_ids = test_set[:, 1].to(device)
                cell_ids  = test_set[:, 2].to(device)
                labels    = test_set[:, 3]
                logits    = net(drug1_ids, drug2_ids, cell_ids)


                p, r, acc, auc, aupr, f1, curves = eval_classification(labels, logits)
                print('test: Precision {:.4f} | Recall {:.4f} | accuracy {:.4f} | auc {:.4f} | aupr {:.4f} | F1 {:.4f}'.format(
                    p, r, acc, auc, aupr, f1))

                # save fold-wise curves
                plot_roc_pr(curves, out_dir=f"plots/fold_{test_fold}", title_suffix=f"_fold{test_fold}")

                # collect metrics
                auc_kfold.append(auc)
                aupr_kfold.append(aupr)
                acc_kfold.append(acc)
                auc_cv.append(auc)
                aupr_cv.append(aupr)
                acc_cv.append(acc)

                # ---------- Embedding visualizations (t-SNE / UMAP) ----------
                emb_dir = f"plots/fold_{test_fold}/embeddings"
                _ensure_dir(emb_dir)

                # unique drugs & cells in this fold
                uniq_drugs = torch.unique(torch.cat([drug1_ids, drug2_ids], dim=0))
                uniq_cells = torch.unique(cell_ids)

                # batched encoding for memory safety
                def _encode_in_batches(ids, encode_fn, batch=256):
                    embs = []
                    for i in range(0, ids.shape[0], batch):
                        chunk = ids[i:i+batch]
                        z = encode_fn(chunk)
                        embs.append(z.detach().cpu().numpy())
                    return np.vstack(embs)

                # final embeddings via model encoders
                drug_embeddings = _encode_in_batches(uniq_drugs, net.encode_drug)
                cell_embeddings = _encode_in_batches(uniq_cells,  net.encode_cell)

                # unsupervised color labels to visualize clustering quality
                drug_colors = kmeans_colors(drug_embeddings)
                cell_colors = kmeans_colors(cell_embeddings)

                # --- t-SNE ---
                if drug_embeddings.shape[0] >= 2:
                    drug_tsne = reduce_2d(drug_embeddings, method="tsne")
                    plot_scatter_2d(drug_tsne, drug_colors,
                                    os.path.join(emb_dir, "drugs_tsne.png"),
                                    title="Drug Embeddings (t-SNE, KMeans colors)")
                if cell_embeddings.shape[0] >= 2:
                    cell_tsne = reduce_2d(cell_embeddings,  method="tsne")
                    plot_scatter_2d(cell_tsne, cell_colors,
                                    os.path.join(emb_dir, "cells_tsne.png"),
                                    title="Cell-line Embeddings (t-SNE, KMeans colors)")

                # --- UMAP (if available) ---
                if _has_umap:
                    if drug_embeddings.shape[0] >= 2:
                        drug_umap = reduce_2d(drug_embeddings, method="umap")
                        plot_scatter_2d(drug_umap, drug_colors,
                                        os.path.join(emb_dir, "drugs_umap.png"),
                                        title="Drug Embeddings (UMAP, KMeans colors)")
                    if cell_embeddings.shape[0] >= 2:
                        cell_umap = reduce_2d(cell_embeddings,  method="umap")
                        plot_scatter_2d(cell_umap, cell_colors,
                                        os.path.join(emb_dir, "cells_umap.png"),
                                        title="Cell-line Embeddings (UMAP, KMeans colors)")
                else:
                    print("[warn] UMAP not installed; only t-SNE plots were saved for embeddings.")

            del net
            test_fold += 1

        auc_mean = np.mean(auc_cv)
        aupr_mean = np.mean(aupr_cv)
        acc_mean = np.mean(acc_cv)
        auc_all.append(auc_mean)
        aupr_all.append(aupr_mean)
        acc_all.append(acc_mean)
        print('result: auc {:.4f} | aupr {:.4f} | accuracy {:.4f}'.format(auc_mean, aupr_mean, acc_mean))

    final_auc = np.mean(auc_all)
    final_aupr = np.mean(aupr_all)
    final_acc = np.mean(acc_all)
    print('Final result: auc {:.4f} | aupr {:.4f} | accuracy {:.4f}'.format(final_auc, final_aupr, final_acc))

    # >>> bar plots across folds
    fold_labels = [f"Fold {i}" for i in range(5)]
    plot_bars(auc_cv, fold_labels, out_path="plots/AUC_per_fold.png",
              title="AUC per Fold", xlab="Fold", ylab="AUC")
    plot_bars(aupr_cv, fold_labels, out_path="plots/AUPR_per_fold.png",
              title="AUPR per Fold", xlab="Fold", ylab="AUPR")
    plot_bars(acc_cv, fold_labels, out_path="plots/ACC_per_fold.png",
              title="Accuracy per Fold", xlab="Fold", ylab="Accuracy")


if __name__ == '__main__':
    seed = 55
    random.seed(seed)
    np.random.seed(seed)
    train()