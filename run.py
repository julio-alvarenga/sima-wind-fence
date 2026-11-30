"""Inicia a plataforma: python run.py  (execute na pasta raiz do projeto)."""
import os
import sys

import uvicorn

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.getcwd())
    port = int(os.getenv("PORT", "8000"))
    print(f"Abra http://localhost:{port}  (login: admin / admin123)")
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
