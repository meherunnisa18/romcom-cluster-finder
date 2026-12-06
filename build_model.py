"""Re-runs the notebook's clustering pipeline (Part 3) and exports data.json for the website."""
import ast, json, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import pairwise_distances

SRC = sys.argv[1]; OUT = sys.argv[2]
df = pd.read_csv(SRC, low_memory=False)
for c in ["budget", "popularity", "id"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
df["year"] = df["release_date"].dt.year
df = df.dropna(subset=["id", "title", "year"]).drop_duplicates(subset="id")
def get_genres(s):
    try: return [g["name"] for g in ast.literal_eval(s)]
    except Exception: return []
df["genre_list"] = df["genres"].apply(get_genres)
for c in ["revenue", "runtime", "vote_average", "vote_count"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

favs = ["Clueless","Mean Girls","13 Going on 30","10 Things I Hate About You","How to Lose a Guy in 10 Days","The House Bunny","A Cinderella Story"]
fav_years = {"Clueless":1995,"Mean Girls":2004,"13 Going on 30":2004,"10 Things I Hate About You":1999,"How to Lose a Guy in 10 Days":2003,"The House Bunny":2008,"A Cinderella Story":2004}
is_romcom = df["genre_list"].apply(lambda g: "Romance" in g and "Comedy" in g)
rom = df[is_romcom | df["title"].isin(favs)].copy()
fav_rom = rom.apply(lambda r: fav_years.get(r["title"]) == r["year"], axis=1)
good = (rom["budget"]>=10000)&(rom["revenue"]>=10000)&(rom["runtime"]>0)&(rom["vote_count"]>=20)
m = rom[good | fav_rom].copy()
med_b = rom.loc[good,"budget"].median(); med_r = rom.loc[good,"revenue"].median()
m.loc[m["budget"]<10000,"budget"]=med_b; m.loc[m["revenue"]<10000,"revenue"]=med_r
m = m.drop_duplicates(subset=["title","year"]).reset_index(drop=True)
assert len(m)==444, len(m)

GEN = ["Drama","Family","Music","Fantasy"]
def add_feats(d, tfidf, svd):
    d = d.copy()
    for g in GEN: d["g_"+g.lower()] = d["genre_list"].apply(lambda l: int(g in l))
    t = svd.transform(tfidf.transform(d["overview"].fillna("")))
    for i in range(3): d[f"plot_topic{i+1}"] = t[:,i]
    for c in ["budget","revenue","vote_count","popularity"]: d["log_"+c]=np.log1p(d[c])
    return d
cols = ["log_budget","log_revenue","runtime","year","vote_average","log_vote_count","log_popularity",
        "g_drama","g_family","g_music","g_fantasy","plot_topic1","plot_topic2","plot_topic3"]

# --- identical fit to the notebook (fit_transform on the 444) ---
tfidf = TfidfVectorizer(stop_words="english", max_features=3000, min_df=5)
svd = TruncatedSVD(n_components=3, random_state=42)
topics = svd.fit_transform(tfidf.fit_transform(m["overview"].fillna("")))
for i in range(3): m[f"plot_topic{i+1}"]=topics[:,i]
for g in GEN: m["g_"+g.lower()] = m["genre_list"].apply(lambda l: int(g in l))
for c in ["budget","revenue","vote_count","popularity"]: m["log_"+c]=np.log1p(m[c])
scaler = StandardScaler().fit(m[cols]); Xs = scaler.transform(m[cols])
km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Xs)
db = DBSCAN(eps=3.0, min_samples=5).fit(Xs)
m["cluster"]=km.labels_; m["dbscan"]=db.labels_
prof = m.groupby("cluster")[cols].mean().round(2); prof["count"]=m.groupby("cluster").size()
print(prof.T)
fm = fav_rom.reindex(range(len(m))).values if False else m.apply(lambda r: fav_years.get(r["title"])==r["year"],axis=1)
print(m.loc[fm,["title","year","cluster"]])

pca = PCA(n_components=2, random_state=42).fit(Xs); P = pca.transform(Xs)
D = pairwise_distances(Xs)

def rec(i, row, cl, ext=False):
    return {"t": row["title"], "y": int(row["year"]), "c": int(cl)}
movies = []
for i,r in m.iterrows():
    tw = np.argsort(D[i])[1:6]
    movies.append({"t":r["title"],"y":int(r["year"]),"c":int(r["cluster"]),"d":int(r["dbscan"]),
        "fav":bool(fm[i]),"x":round(float(P[i,0]),3),"yy":round(float(P[i,1]),3),
        "tw":[int(j) for j in tw],"r":round(float(r["vote_average"]),1),"g":[g for g in r["genre_list"]][:4]})

# --- extra: any other movie in the dataset, classified by the trained model (km.predict) ---
keys = set(zip(m["title"], m["year"].astype(int)))
ext = df[(df["vote_count"]>=10)&(df["runtime"]>0)].copy()
ext = ext[~ext.apply(lambda r:(r["title"],int(r["year"])) in keys, axis=1)].drop_duplicates(subset=["title","year"])
ext["budget"]=ext["budget"].where(ext["budget"]>=10000, med_b); ext["revenue"]=ext["revenue"].where(ext["revenue"]>=10000, med_r)
ext = ext.dropna(subset=["vote_average","popularity"]).reset_index(drop=True)
ext = add_feats(ext, tfidf, svd)
Xe = scaler.transform(ext[cols]); ce = km.predict(Xe)
Pe = pca.transform(Xe)
Dn = pairwise_distances(Xe, Xs)
others = []
for i,r in ext.iterrows():
    tw = np.argsort(Dn[i])[:5]
    others.append({"t":r["title"],"y":int(r["year"]),"c":int(ce[i]),"x":round(float(Pe[i,0]),3),"yy":round(float(Pe[i,1]),3),
                   "tw":[int(j) for j in tw],"r":round(float(r["vote_average"]),1),"g":r["genre_list"][:4]})
print("extra movies:", len(others))
out = {"movies":movies,"others":others,"profile":json.loads(prof.reset_index().to_json(orient="records")),
       "var":round(float(pca.explained_variance_ratio_.sum()),3)}
json.dump(out, open(OUT,"w",encoding="utf8"), separators=(",",":"), ensure_ascii=False)
