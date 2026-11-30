import io
import os
import tempfile
import unittest
from PIL import Image

# Use isolated temporary SQLite database for tests
_tmp_dir = tempfile.mkdtemp(prefix="sima_test_")
os.environ["DATA_DIR"] = _tmp_dir
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_tmp_dir, 'test_sima.db').replace(os.sep, '/')}"

from fastapi.testclient import TestClient
from app.main import app, startup
from app import engine, ml, vision


class TestSimaPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        startup()
        cls.client = TestClient(app)

    def _login(self, username: str, password: str) -> str:
        res = self.client.post("/api/login", json={"username": username, "password": password})
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertIn("token", data)
        return data["token"]

    def test_01_pure_engine_functions(self):
        p = dict(engine.DEFAULTS)
        validated = engine.validate_params(dict(p))
        self.assertEqual(validated["supplier"], "nac")

        # Bounds check
        with self.assertRaises(ValueError):
            engine.validate_params({**p, "w_vision": 1.5})
        with self.assertRaises(ValueError):
            engine.validate_params({**p, "warn": 50, "crit": 40})
        with self.assertRaises(ValueError):
            engine.validate_params({**p, "horizon": 0})
        with self.assertRaises(ValueError):
            engine.validate_params({**p, "supplier": "invalido"})

        asset = {
            "id": 1, "code": "T01", "km": 0.0, "height": 20, "age": 24,
            "zone": "Pátio", "cf": 2.0, "wind": 1.0, "clamps": 120,
            "fatigue": 0.35, "p_ml": 0.08, "drivers": ["fadiga acumulada (60%)"]
        }
        insp = {"bad": 12, "severity": 0.6, "conf": 0.85, "defect": "Trinca por fadiga", "source": "simulado"}
        state = engine.evaluate([(asset, insp)], p)
        self.assertEqual(len(state["items"]), 1)
        self.assertIn("nac", state["stock"])
        self.assertIn("condicao", state["strategies"])

    def test_02_ml_and_rainflow(self):
        cycles = ml.rainflow([0, 10, 2, 12, 0])
        self.assertTrue(len(cycles) > 0)
        ws = ml.wind_series("base", days=30)
        self.assertEqual(len(ws), 24 * 30)
        dpd = ml.dmg_per_day(ws)
        self.assertGreater(dpd, 0)
        f = ml.fatigue(dpd, 365, 1.0)
        self.assertTrue(0.0 <= f <= 1.0)
        if ml.AVAILABLE:
            info = ml.info()
            self.assertTrue(info["ready"])
            self.assertGreater(info["auc_xgb"], 0.5)

    def test_03_vision_real_model_and_bounding_boxes(self):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(120, 140, 160)).save(buf, format="PNG")
        r1 = vision.classify(buf.getvalue())
        r2 = vision.classify(buf.getvalue())
        self.assertEqual(r1, r2)
        self.assertIn("boxes", r1)
        self.assertIn("width", r1)
        self.assertIn("height", r1)

        # Test real Wind Fence drone sample photo with YOLO11 model
        sample_path = os.path.join("app", "static", "sample_drone_2.jpg")
        if os.path.exists(sample_path):
            with open(sample_path, "rb") as f:
                data = f.read()
            res = vision.classify(data)
            self.assertIn(res["source"], ("onnx", "yolo-pt"))
            self.assertGreaterEqual(res["n"], 1)
            self.assertEqual(len(res["boxes"]), res["n"])
            bx = res["boxes"][0]
            for k in ("x1", "y1", "x2", "y2", "label", "bad", "conf"):
                self.assertIn(k, bx)

    def test_04_api_health_and_auth(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])

        # Unauthorized access
        self.assertEqual(self.client.get("/api/state").status_code, 401)

        # Wrong password
        self.assertEqual(
            self.client.post("/api/login", json={"username": "admin", "password": "wrong"}).status_code,
            401,
        )

    def test_05_state_settings_and_rbac(self):
        admin_tok = self._login("admin", "admin123")
        eval_tok = self._login("avaliador", "avaliador123")

        st = self.client.get("/api/state", headers={"Authorization": f"Bearer {admin_tok}"})
        self.assertEqual(st.status_code, 200)
        self.assertEqual(len(st.json()["items"]), 30)

        # Avaliador cannot change restricted admin parameters
        r_forbidden = self.client.put(
            "/api/settings",
            json={"fail_cost": 200000},
            headers={"Authorization": f"Bearer {eval_tok}"},
        )
        self.assertEqual(r_forbidden.status_code, 403)

        # Avaliador can change operational parameters within bounds
        r_ok = self.client.put(
            "/api/settings",
            json={"w_vision": 0.7, "capacity": 4},
            headers={"Authorization": f"Bearer {eval_tok}"},
        )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["capacity"], 4)

        # Out-of-bounds parameter rejected with 400
        r_bad = self.client.put(
            "/api/settings",
            json={"w_vision": 2.5},
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        self.assertEqual(r_bad.status_code, 400)

        # Invalid warn >= crit rejected with 400
        r_bad_thresh = self.client.put(
            "/api/settings",
            json={"warn": 60, "crit": 45},
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        self.assertEqual(r_bad_thresh.status_code, 400)

    def test_06_upload_recommendations_and_ml_persistence(self):
        admin_tok = self._login("admin", "admin123")
        headers = {"Authorization": f"Bearer {admin_tok}"}

        # Image upload (using real Wind Fence drone sample photo)
        sample_path = os.path.join("app", "static", "sample_drone_2.jpg")
        if os.path.exists(sample_path):
            with open(sample_path, "rb") as f:
                img_bytes = f.read()
        else:
            buf = io.BytesIO()
            Image.new("RGB", (100, 100), color=(50, 100, 150)).save(buf, format="JPEG")
            img_bytes = buf.getvalue()
        up = self.client.post(
            "/api/assets/1/upload",
            files=[("files", ("clamp.jpg", img_bytes, "image/jpeg"))],
            headers=headers,
        )
        self.assertEqual(up.status_code, 200, up.text)
        up_json = up.json()
        self.assertIn("bad_estimated", up_json)
        self.assertIn("files", up_json)
        self.assertEqual(len(up_json["files"]), 1)
        self.assertIn("boxes", up_json["files"][0])
        self.assertIsInstance(up_json["files"][0]["boxes"], list)

        # Verify history is returned in /api/state
        st_after = self.client.get("/api/state", headers=headers).json()
        self.assertIn("history", st_after["items"][0])
        self.assertGreaterEqual(len(st_after["items"][0]["history"]), 2)

        # Generate and decide recommendation
        gen = self.client.post("/api/recommendations/generate", headers=headers)
        self.assertEqual(gen.status_code, 200)
        recs = self.client.get("/api/recommendations", headers=headers).json()
        self.assertGreater(len(recs), 0)

        rid = recs[0]["id"]
        dec = self.client.post(
            f"/api/recommendations/{rid}/decision",
            json={"decision": "aprovada", "note": "Validado em teste automatizado"},
            headers=headers,
        )
        self.assertEqual(dec.status_code, 200)

        # Custom ML CSV training & persistence in DB
        if ml.AVAILABLE:
            rows = ["idade;fadiga;ruins_pct;severidade;altura;fator;vento;falhou"]
            for i in range(80):
                falhou = 1 if i % 3 == 0 else 0
                fad = "0,75" if falhou else "0,20"
                rows.append(f"{20 + (i % 30)};{fad};0,12;0,65;22;1,5;1,1;{falhou}")
            csv_bytes = "\n".join(rows).encode("utf-8")
            tr = self.client.post(
                "/api/ml/train",
                files={"file": ("historico.csv", csv_bytes, "text/csv")},
                headers=headers,
            )
            self.assertEqual(tr.status_code, 200, tr.text)
            self.assertIn("CSV (80 linhas)", tr.json()["source"])


if __name__ == "__main__":
    unittest.main()
