#!/usr/bin/env python3
"""Prediksi test M4 (kelompok 09): V1b + CSLS, satu arah teks_ID->gambar.

Metode TERKUNCI (ditetapkan dari val, bukan dari test; test TIDAK dipakai untuk tuning):
  caption ID --NLLB-200 distilled 600M (num_beams=4, max_new_tokens=160)--> EN
  -> menara teks CLIP asli (sentence-transformers/clip-ViT-B-32); gambar: clip-ViT-B-32 (beku)
  skor = cosine(teks EN, gambar) -> CSLS (K=10). Seed 42. Tanpa pelatihan.

Keluaran: hasil_test_kelompok_09.csv  kolom: arah,query_id,rank,hasil_id  (top-10 per query).
Data: SEA-VL Indonesian subset, CC BY-SA 4.0 (Cahyawijaya et al., 2025).
Pengajuan hanya SATU kali: jalankan --inspect dulu (tidak menulis hasil), lalu jalankan penuh sekali.
"""
import argparse, glob, os, random, sys, zipfile
import numpy as np

SEED, K_CSLS, ARAH = 42, 10, "teks_ID->gambar"
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
l2 = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def csls(s, k=K_CSLS):
    kr, kc = min(k, s.shape[1]), min(k, s.shape[0])
    return 2 * s - np.sort(s, 1)[:, -kr:].mean(1, keepdims=True) - np.sort(s, 0)[-kc:, :].mean(0, keepdims=True)


def score_v1b_csls(img_emb, txt_en_emb, k=K_CSLS):
    """(n_query x n_gambar). Inti metode; diuji pada val lewat --selftest."""
    return csls(l2(txt_en_emb) @ l2(img_emb).T, k)


# ---------------- membaca bundel ----------------
def open_bundle(path):
    if os.path.isdir(path): return path
    out = os.path.splitext(path)[0] + "_isi"
    if not os.path.isdir(out):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():   # tolak path berbahaya
                assert not os.path.isabs(n) and ".." not in n.split("/"), n
            z.extractall(out)
    return out


def detect(root, exp_q, exp_g, a):
    import pandas as pd
    files = [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True) if os.path.isfile(p)]
    imgs = sorted(p for p in files if p.lower().endswith(IMG_EXT))
    csvs = sorted(p for p in files if p.lower().endswith(".csv"))
    docs = [p for p in files if os.path.basename(p).lower().startswith(("readme", "petunjuk")) or p.lower().endswith((".md", ".txt"))]
    info = {"root": root, "n_files": len(files), "n_images": len(imgs), "csvs": {}, "docs": docs}
    tabs = {}
    for c in csvs:
        try: tabs[c] = pd.read_csv(c); info["csvs"][c] = (len(tabs[c]), list(tabs[c].columns))
        except Exception as e: info["csvs"][c] = ("gagal dibaca", str(e))
    qpath = a.queries or next((c for c, t in tabs.items() if len(t) == exp_q), None)
    manifest = next((c for c, t in tabs.items() if len(t) == exp_g and c != qpath), None)
    return files, imgs, tabs, qpath, manifest, info


def pick_cols(df, a):
    qid = a.qid_col or next((c for c in df.columns if "query" in c.lower() and "id" in c.lower()), None) \
          or next((c for c in df.columns if c.lower() in ("id", "qid")), df.columns[0])
    cands = ["caption_id", "teks_id", "query_teks", "query", "kueri", "teks", "text", "caption"]
    txt = a.text_col or next((c for c in cands if c in df.columns), None)
    if txt is None:   # kolom teks terpanjang
        obj = [c for c in df.columns if df[c].dtype == object and c != qid]
        txt = max(obj, key=lambda c: df[c].astype(str).str.len().mean())
    return qid, txt


def gallery_ids(imgs, tabs, manifest, a):
    stems = {os.path.splitext(os.path.basename(p))[0]: p for p in imgs}
    names = {os.path.basename(p): p for p in imgs}
    if manifest is None: return [os.path.splitext(os.path.basename(p))[0] for p in imgs], imgs, "nama berkas (tanpa manifest)"
    df = tabs[manifest]
    idc = a.id_col or next((c for c in ["hasil_id", "image_id", "id_gambar", "gambar_id", "id"] if c in df.columns), df.columns[0])
    fc = next((c for c in ["file", "filename", "file_name", "nama_file", "path", "image", "gambar"] if c in df.columns), None)
    paths, ids = [], []
    for _, r in df.iterrows():
        key = os.path.basename(str(r[fc])) if fc else str(r[idc])
        p = names.get(key) or stems.get(os.path.splitext(key)[0]) or stems.get(str(r[idc]))
        assert p, f"gambar untuk {r.to_dict()} tidak ditemukan"
        paths.append(p); ids.append(str(r[idc]))
    return ids, paths, f"manifest {os.path.basename(manifest)} (kolom id: {idc})"


# ---------------- bagian yang butuh model ----------------
def device():
    try:
        import torch; return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception: return "cpu"


def embed_images(paths, batch=32):
    from sentence_transformers import SentenceTransformer
    from PIL import Image
    m = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device=device()); out = []
    for i in range(0, len(paths), batch):
        out.append(m.encode([Image.open(p).convert("RGB") for p in paths[i:i + batch]], convert_to_numpy=True))
    return np.vstack(out)


def translate_id_en(texts, batch=16):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    name = "facebook/nllb-200-distilled-600M"
    tok = AutoTokenizer.from_pretrained(name, src_lang="ind_Latn")
    mt = AutoModelForSeq2SeqLM.from_pretrained(name).eval().to(device()); bos = tok.convert_tokens_to_ids("eng_Latn"); out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=200).to(device())
            gen = mt.generate(**enc, forced_bos_token_id=bos, num_beams=4, max_new_tokens=160)
            out += tok.batch_decode(gen, skip_special_tokens=True)
            print(f"  terjemah {min(i + batch, len(texts))}/{len(texts)}", flush=True)
    return out


def embed_texts_en(texts, batch=64):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device=device())
    return m.encode(texts, batch_size=batch, convert_to_numpy=True)


# ---------------- keluaran dan validasi ----------------
def write_csv(path, qids, gids, S, topk):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["arah", "query_id", "rank", "hasil_id"])
        for qi, q in enumerate(qids):
            for r, j in enumerate(np.argsort(-S[qi], kind="stable")[:topk], 1): w.writerow([ARAH, q, r, gids[j]])


def validate(path, qids, gids, topk):
    import pandas as pd
    d = pd.read_csv(path, dtype=str)
    assert list(d.columns) == ["arah", "query_id", "rank", "hasil_id"], list(d.columns)
    assert (d.arah == ARAH).all()
    assert len(d) == len(qids) * topk, (len(d), len(qids) * topk)
    assert set(d.query_id) == set(qids) and d.query_id.nunique() == len(qids)
    assert d["rank"].astype(int).between(1, topk).all()
    assert set(d.hasil_id) <= set(gids), "ada hasil_id di luar galeri"
    assert not d.duplicated(["query_id", "hasil_id"]).any(), "gambar ganda dalam satu query"
    assert not d.duplicated(["query_id", "rank"]).any()
    print(f"[VALID] {len(qids)} query x top-{topk} = {len(d)} baris; {d.hasil_id.nunique()} gambar berbeda muncul di hasil")


def selftest(repo):
    L = lambda p: l2(np.load(p).astype(np.float32))
    img = L(f"{repo}/M2/cache/val_img.npy"); en = L(f"{repo}/M2/cache/m2_terjemahan_enc_561c224c.npy")
    S = score_v1b_csls(img, en); r = lambda s: float(np.mean((s >= np.diag(s)[:, None]).sum(1) <= 1))
    print(f"[selftest val] R@1 teks->gambar={r(S):.3f} (harap 0,342) | gambar->teks={r(S.T):.3f} (harap 0,415)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle"); ap.add_argument("--out", default="hasil_test_kelompok_09.csv"); ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--expect-q", type=int, default=181); ap.add_argument("--expect-g", type=int, default=416)
    ap.add_argument("--queries"); ap.add_argument("--qid-col"); ap.add_argument("--text-col"); ap.add_argument("--id-col")
    ap.add_argument("--inspect", action="store_true", help="hanya tampilkan isi bundel dan deteksi kolom; tidak menulis hasil")
    ap.add_argument("--selftest", help="path repo untuk uji inti metode pada val")
    ap.add_argument("--dry-run", action="store_true", help="embedding acak, HANYA untuk menguji alur/format (bukan hasil sungguhan)")
    a = ap.parse_args(); random.seed(SEED); np.random.seed(SEED)
    if a.selftest: return selftest(a.selftest)
    import pandas as pd
    root = open_bundle(a.bundle)
    files, imgs, tabs, qpath, manifest, info = detect(root, a.expect_q, a.expect_g, a)
    print("== Isi bundel =="); print(f"berkas: {info['n_files']} | gambar: {info['n_images']}")
    for c, v in info["csvs"].items(): print(f"  CSV {os.path.relpath(c, root)}: {v}")
    for d in info["docs"]: print(f"  DOK {os.path.relpath(d, root)}")
    assert qpath, f"tidak ada CSV dengan {a.expect_q} baris; beri --queries"
    qdf = tabs[qpath] if qpath in tabs else pd.read_csv(qpath); qcol, tcol = pick_cols(qdf, a)
    gids, gpaths, how = gallery_ids(imgs, tabs, manifest, a)
    print(f"query: {os.path.relpath(qpath, root)} | kolom id={qcol!r} teks={tcol!r}\ngaleri: {len(gids)} gambar dari {how}")
    print("contoh query:", qdf[[qcol, tcol]].head(3).to_dict("records")); print("contoh galeri:", list(zip(gids[:3], [os.path.basename(p) for p in gpaths[:3]])))
    assert len(qdf) == a.expect_q, (len(qdf), a.expect_q); assert len(gids) == a.expect_g, (len(gids), a.expect_g)
    assert qdf[qcol].is_unique and len(set(gids)) == len(gids), "id tidak unik"
    if a.inspect: return print("[INSPECT] selesai; tidak ada hasil ditulis. Cek teks dokumen README di atas untuk format yang diminta.")
    qids = qdf[qcol].astype(str).tolist(); texts = qdf[tcol].astype(str).tolist()
    if a.dry_run:
        rng = np.random.default_rng(SEED); img, en = rng.normal(size=(len(gids), 512)), rng.normal(size=(len(qids), 512)); a.out = "DRYRUN_" + os.path.basename(a.out)
    else:
        img = embed_images(gpaths); tr = translate_id_en(texts)
        pd.DataFrame({"query_id": qids, "caption_id": texts, "terjemahan_NLLB": tr}).to_csv("terjemahan_test.csv", index=False)
        en = embed_texts_en(tr)
    S = score_v1b_csls(img, en)
    write_csv(a.out, qids, gids, S, a.topk); validate(a.out, qids, gids, a.topk); print(f"[OK] ditulis: {a.out}")


if __name__ == "__main__":
    main()
