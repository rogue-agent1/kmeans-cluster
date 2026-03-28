#!/usr/bin/env python3
"""kmeans_cluster - K-means clustering algorithm."""
import sys, random, math, json

def dist(a, b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))

def kmeans(points, k, max_iter=100):
    centroids = random.sample(points, k)
    for _ in range(max_iter):
        clusters = [[] for _ in range(k)]
        for p in points:
            closest = min(range(k), key=lambda i: dist(p, centroids[i]))
            clusters[closest].append(p)
        new_centroids = []
        for cluster in clusters:
            if cluster:
                new_centroids.append(tuple(sum(d)/len(cluster) for d in zip(*cluster)))
            else:
                new_centroids.append(random.choice(points))
        if new_centroids == centroids: break
        centroids = new_centroids
    return centroids, clusters

def demo():
    random.seed(42)
    points = [(random.gauss(0,1), random.gauss(0,1)) for _ in range(30)]
    points += [(random.gauss(5,1), random.gauss(5,1)) for _ in range(30)]
    points += [(random.gauss(0,1), random.gauss(5,1)) for _ in range(30)]
    centroids, clusters = kmeans(points, 3)
    icons = ['🔴','🔵','🟢']
    for i, (c, cluster) in enumerate(zip(centroids, clusters)):
        print(f"\n{icons[i]} Cluster {i+1}: {len(cluster)} points, centroid=({c[0]:.2f}, {c[1]:.2f})")

def main():
    args = sys.argv[1:]
    if not args or args[0] == 'demo': demo()
    elif args[0] == '-h': print("Usage: kmeans_cluster.py demo | kmeans_cluster.py FILE K")
    else:
        data = json.loads(open(args[0]).read())
        k = int(args[1]) if len(args) > 1 else 3
        points = [tuple(p) for p in data]
        centroids, clusters = kmeans(points, k)
        for i, (c, cl) in enumerate(zip(centroids, clusters)):
            print(f"Cluster {i}: n={len(cl)}, centroid={[round(x,3) for x in c]}")

if __name__ == '__main__': main()
