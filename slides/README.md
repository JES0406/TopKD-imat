# Diapositivas (borrador)

Typst ≥ 0.15 + Touying 0.8.0 y CeTZ 0.5.3 (se descargan solos de Typst Universe).
Desde esta carpeta: `typst compile --font-path fonts main.typ` (o `typst watch …`).
Fuentes Fira Sans / Fira Math en `fonts/` (SIL OFL, ver `fonts/OFL.txt`).

- Instalar Typst: `bash slides/tools/install_typst.sh`
- Compilar todo (PDF + miniaturas en `artifacts/slides-build/`): `bash slides/tools/build.sh`
- Comprobar que cada número sale de la memoria (`report/memoria/`): `python3 -I slides/tools/check_numbers.py`
- Revisión: dashboard https://claude.ai/artifact/Aa1RRnCQr8WCDriSzGd9Rw.
- Para aplicar cambios: en el dashboard filtra por tu nombre, pulsa **"Copiar feedback"** y pégalo en
  Claude Code ("aplica el feedback de las diapos"; skill `.claude/skills/diapos/`). Tu Claude edita,
  comprueba y hace `make push`. El dashboard se actualiza solo desde `main` en unos 15 minutos.
