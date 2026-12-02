"""Prueba automática: ejecuta casos_prueba.csv y compara con lo esperado.

Columnas: archivo, fruta, estado, grupo.
«fruta»: clase real, «otro» (fruta desconocida) o «error» (archivo no válido).
«estado»: buena, mala o vacío si no hay dato.
Termina con código 1 si la exactitud de fruta baja del mínimo o si un archivo
no válido no se rechaza.
"""
import argparse
import csv
import sys
import time

from inferencia import BASE, ErrorApp, SistemaMerma, abrir_imagen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--casos", default=BASE / "casos_prueba.csv")
    parser.add_argument("--minimo", type=float, default=0.50, help="exactitud mínima")
    args = parser.parse_args()

    inicio = time.perf_counter()
    sistema = SistemaMerma()
    print(f"Carga de los dos modelos: {time.perf_counter() - inicio:.1f} s")
    for ruta in sorted((BASE / "modelos").glob("*.keras")):
        print(f"{ruta.name}: {ruta.stat().st_size / 1e6:.1f} MB")

    with open(args.casos, newline="", encoding="utf-8-sig") as f:
        casos = list(csv.DictReader(f))

    ok_fruta = n_fruta = ok_estado = n_estado = sin_estado = errores_mal = 0
    tiempos, filas = [], []
    for caso in casos:
        ruta = BASE / caso["archivo"]
        if not ruta.is_file():
            raise ErrorApp(f"No existe la imagen de prueba: {caso['archivo']}")
        try:
            imagen = abrir_imagen(ruta)
            t = time.perf_counter()
            r = sistema.analizar(imagen)
            tiempos.append((time.perf_counter() - t) * 1000)
        except ErrorApp:
            r = {"fruta": "error", "confianza": 0.0, "estado": None, "accion": "Archivo rechazado"}

        correcto = r["fruta"] == caso["fruta"]
        if caso["fruta"] == "error":
            errores_mal += not correcto
        else:
            n_fruta += 1
            ok_fruta += correcto
        if caso["estado"]:
            if r["estado"] is None:
                sin_estado += 1
            else:
                n_estado += 1
                ok_estado += r["estado"] == caso["estado"]
        filas.append({
            "archivo": caso["archivo"], "grupo": caso["grupo"],
            "fruta_real": caso["fruta"], "fruta_predicha": r["fruta"],
            "confianza": f"{r['confianza']:.3f}", "estado_real": caso["estado"],
            "estado_predicho": r["estado"] or "no evaluado", "accion": r["accion"],
            "fruta_correcta": "si" if correcto else "no",
        })
        print(f"{caso['archivo']:38} {caso['fruta']:9} -> {r['fruta']:9} "
              f"{r['confianza']:6.1%}  estado {caso['estado'] or '-':5} -> "
              f"{r['estado'] or '-':5} {'OK' if correcto else 'FALLA'}")

    if not n_fruta:
        raise ErrorApp("No hay casos con fruta conocida en el CSV.")
    exactitud = ok_fruta / n_fruta
    if tiempos:
        print(f"Respuesta media: {sum(tiempos) / len(tiempos):.0f} ms")
    print(f"Exactitud de fruta: {ok_fruta}/{n_fruta} = {exactitud:.2f} (mínimo {args.minimo:.2f})")
    if n_estado:
        print(f"Exactitud de estado (evaluados): {ok_estado}/{n_estado} = {ok_estado / n_estado:.2f}"
              f" · con dato pero no evaluados: {sin_estado}")

    salida = BASE / "evidencias" / "resultado_pruebas.csv"
    salida.parent.mkdir(exist_ok=True)
    with open(salida, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    return 0 if exactitud >= args.minimo and not errores_mal else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ErrorApp as e:
        print(f"ERROR: {e}")
        sys.exit(2)
