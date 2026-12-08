#!/usr/bin/env bash
set -euo pipefail

# Detecta automáticamente si tu archivo se llama articulo_ieee_obd2_astar_2.tex o articulo_ieee_obd2_astar.tex
if [ -f "articulo_ieee_obd2_astar_2.tex" ]; then
    TEX_FILE="articulo_ieee_obd2_astar_2.tex"
elif [ -f "articulo_ieee_obd2_astar.tex" ]; then
    TEX_FILE="articulo_ieee_obd2_astar.tex"
else
    echo "❌ Error: No se encontró el archivo .tex en la carpeta actual."
    exit 1
fi

BASE_NAME="${TEX_FILE%.tex}"

# Verifica que existan las figuras referenciadas en el documento
for FIG in "figura1_grafo_estados.png" "figura2_escalabilidad.png"; do
    if [ ! -f "$FIG" ]; then
        echo "⚠️ Advertencia: Falta '$FIG' en esta carpeta. La compilación podría fallar."
    fi
done

echo "🔄 Compilando $TEX_FILE (Pasada 1/2: generando estructura y etiquetas)..."
pdflatex -interaction=nonstopmode -halt-on-error "$TEX_FILE" > /dev/null

echo "🔄 Compilando $TEX_FILE (Pasada 2/2: resolviendo citas, tablas y figuras)..."
pdflatex -interaction=nonstopmode -halt-on-error "$TEX_FILE" > /dev/null

echo "🧹 Limpiando archivos auxiliares (.aux, .log, .out)..."
rm -f "${BASE_NAME}.aux" "${BASE_NAME}.log" "${BASE_NAME}.out"

echo "✅ ¡Listo! PDF generado: ${BASE_NAME}.pdf"
