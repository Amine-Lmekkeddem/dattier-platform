from conftest import png


def test_public_flow_and_storage(client, auth):
    files = [("files", ("ok.png", png(100), "image/png")), ("files", ("flou.png", png(10), "image/png")),
             ("files", ("hors.png", png(20), "image/png")), ("files", ("x.txt", b"pas une image", "text/plain"))]
    r = client.post("/api/predict", files=files)
    assert r.status_code == 200
    d = r.json()
    assert [x["stage"] for x in d["results"]] == ["success", "quality_rejected", "ood_rejected"]
    assert d["results"][0]["predicted_class"] == "leaf_spots" and d["results"][0]["gradcam_url"]
    assert d["results"][1]["quality_alert"] and d["results"][2]["ood_alert"]
    assert len(d["errors"]) == 1
    assert client.get(d["results"][0]["image_url"]).status_code == 200     # image conservée côté serveur
    assert client.get("/").status_code == 200 and client.get("/admin/").status_code == 200


def test_admin_requires_auth(client):
    assert client.get("/api/admin/stats").status_code == 401
    assert client.post("/api/admin/login", json={"username": "admin", "password": "mauvais"}).status_code == 401


def test_review_audit_and_counter(client, auth):
    r = client.post("/api/predict", files=[("files", (f"{i}.png", png(100 + i), "image/png")) for i in range(3)])
    ids = [x["id"] for x in r.json()["results"]]
    s0 = client.get("/api/admin/stats", headers=auth).json()
    assert s0["review"]["pending"] >= 3

    # 1) confirmation, 2) correction, 3) re-correction de la même image (sans double comptage)
    a = client.post(f"/api/admin/predictions/{ids[0]}/review", headers=auth, json={"action": "validate", "label": "leaf_spots"}).json()
    assert a["prediction"]["review_status"] == "confirmed" and a["new_images"] == 1
    b = client.post(f"/api/admin/predictions/{ids[1]}/review", headers=auth, json={"action": "validate", "label": "healthy", "comment": "sain"}).json()
    assert b["prediction"]["review_status"] == "corrected" and b["new_images"] == 2
    c = client.post(f"/api/admin/predictions/{ids[1]}/review", headers=auth, json={"action": "validate", "label": "potassium_deficiency"}).json()
    assert c["new_images"] == 2 and len(c["prediction"]["logs"]) == 2
    assert client.post(f"/api/admin/predictions/{ids[2]}/review", headers=auth, json={"action": "validate", "label": "nimporte"}).status_code == 400

    # seuil (3) atteint -> un cycle démarre (échoue ici faute de torch/modèle : l'API doit rester saine)
    d = client.post(f"/api/admin/predictions/{ids[2]}/review", headers=auth, json={"action": "validate", "label": "healthy"}).json()
    assert d["retraining_started"]
    t = client.get("/api/admin/training", headers=auth).json()
    assert len(t["cycles"]) == 1
    assert client.get("/api/predict" if False else "/api/health").status_code == 200


def test_listing_filters(client, auth):
    r = client.get("/api/admin/predictions?status=corrected&page_size=5", headers=auth).json()
    assert r["total"] >= 1 and all(i["review_status"] == "corrected" for i in r["items"])
    r = client.get("/api/admin/predictions?uncertain=true", headers=auth).json()
    assert all(i["stage"] != "success" or i["confidence"] < 0.7 for i in r["items"])
