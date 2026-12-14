"""Genera el PDF de una pagina para el aula virtual.

Uso (despues de publicar el video y el repositorio):
    python docs/generar_pdf.py "https://youtu.be/XXXX" "https://github.com/USUARIO/REPO"
"""
import sys
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

video = sys.argv[1] if len(sys.argv) > 1 else "(pegar aqui el enlace del video de YouTube)"
repo = sys.argv[2] if len(sys.argv) > 2 else "https://github.com/rosasrodrigo231207-rgb/pipelines-violencia-mujer-peru"

h = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=15, leading=19, spaceAfter=6)
s = ParagraphStyle("s", fontName="Helvetica", fontSize=10.5, leading=15)
b = ParagraphStyle("b", fontName="Helvetica-Bold", fontSize=10.5, leading=15)
c = ParagraphStyle("c", fontName="Helvetica", fontSize=10, leading=14)

salida = Path(__file__).parent / "Entrega_Rosas_Tuni_Rodrigo_Pipelines.pdf"
doc = SimpleDocTemplate(str(salida), pagesize=A4, leftMargin=2.2*cm, rightMargin=2.2*cm,
                        topMargin=2*cm, bottomMargin=2*cm,
                        title="Preprocesamiento con pipelines", author="Rodrigo Claudio Rosas Tuni")

datos = [
    ["Estudiante", "ROSAS TUNI RODRIGO CLAUDIO"],
    ["Codigo", "231207"],
    ["Programa", "Ingenieria Estadistica e Informatica - UNA Puno"],
    ["Correo institucional", "rodrigorosas@est.unap.edu.pe"],
    ["N.o de lista / Semana", "33 / Semana 3"],
    ["Tema asignado", "Preprocesamiento con pipelines"],
]
t = Table([[Paragraph(a, b), Paragraph(v, s)] for a, v in datos], colWidths=[4.6*cm, 11.8*cm])
t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                       ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                       ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f4f8"))]))

caso = ("<b>Caso aplicado:</b> pronostico mensual de denuncias por violencia contra la mujer e "
        "integrantes del grupo familiar por distrito (Peru, con resultados para Puno), con datos "
        "reales de denuncias policiales 2018-2026 (SIDPOL, Ministerio del Interior). Se compara un "
        "preprocesamiento ingenuo con fuga de datos frente a un Pipeline con validacion temporal.")

enl = [
    [Paragraph("Video (YouTube, publico)", b), Paragraph(f'<link href="{video}" color="blue">{video}</link>' if video.startswith("http") else video, c)],
    [Paragraph("Repositorio (GitHub, publico)", b), Paragraph(f'<link href="{repo}" color="blue">{repo}</link>', c)],
]
t2 = Table(enl, colWidths=[4.6*cm, 11.8*cm])
t2.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f4f8"))]))

doc.build([Paragraph("Trabajo individual - Segunda unidad", h),
           Paragraph("Preprocesamiento con pipelines", h), Spacer(1, 10), t, Spacer(1, 16),
           Paragraph(caso, s), Spacer(1, 16), t2])
print("PDF generado:", salida)
