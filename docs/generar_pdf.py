"""Genera la hoja de entrega de una página (borrador si falta el video)."""
import argparse
from pathlib import Path
from urllib.parse import urlparse
from xml.sax.saxutils import escape, quoteattr
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

REPO = "https://github.com/rosasrodrigo231207-rgb/pipelines-violencia-mujer-peru"

def enlazar(url, texto):
    return f'<link href={quoteattr(url)} color="#1D4ED8"><u>{escape(texto)}</u></link>'

def validar_url(valor, hosts):
    u = urlparse(valor)
    if u.scheme != "https" or u.hostname not in hosts:
        raise ValueError(f"URL no válida: {valor}")
    return valor

def generar(video, repo, nombre, codigo, correo, lista):
    h = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=17, leading=22, spaceAfter=8, textColor=colors.HexColor("#17324D"))
    s = ParagraphStyle("s", fontName="Helvetica", fontSize=11, leading=16)
    b = ParagraphStyle("b", fontName="Helvetica-Bold", fontSize=10.5, leading=15)
    salida = Path(__file__).parent / "Entrega_Pipelines.pdf"
    doc = SimpleDocTemplate(str(salida), pagesize=A4, leftMargin=2.2*cm, rightMargin=2.2*cm,
                            topMargin=2.5*cm, bottomMargin=2.0*cm,
                            title="Preprocesamiento con pipelines", author=nombre)
    def tabla(items):
        t = Table([[Paragraph(a,b), Paragraph(v,s)] for a,v in items], colWidths=[4.5*cm, 11.8*cm])
        t.setStyle(TableStyle([("LINEBELOW",(0,0),(-1,-1),.5,colors.lightgrey),
                               ("VALIGN",(0,0),(-1,-1),"TOP"),
                               ("BACKGROUND",(0,0),(0,-1),colors.HexColor("#F0F4F8")),
                               ("TOPPADDING",(0,0),(-1,-1),7),
                               ("BOTTOMPADDING",(0,0),(-1,-1),7)]))
        return t
    datos = [("Estudiante",escape(nombre)),("Código de matrícula",escape(codigo)),
             ("Programa","Ingeniería Estadística e Informática - UNA Puno"),
             ("Correo institucional",escape(correo)),
             ("Lista / semana",f"{escape(lista)} / Semana 3"),
             ("Tema asignado","Preprocesamiento con pipelines")]
    caso = ("<b>Ejemplo original aplicado:</b> pronóstico mensual de denuncias por violencia contra la mujer "
            "e integrantes del grupo familiar por distrito (Perú y Puno), mediante datos SIDPOL-MININTER. "
            "Comparación del preprocesamiento con fuga frente a un pipeline con validación temporal.")
    links = [("Video público de YouTube",enlazar(video,video) if video else "<b>PENDIENTE:</b> publicar y pegar el enlace real."),
             ("Repositorio público",enlazar(repo,"GitHub · pipelines-violencia-mujer-peru"))]
    contenido = [Paragraph("Trabajo individual - Segunda unidad", h), Paragraph("Preprocesamiento con pipelines", h)]
    if not video:
        contenido += [Paragraph("<b>BORRADOR - falta el enlace del video</b>", s)]
    contenido += [Spacer(1,12),tabla(datos),Spacer(1,24),Paragraph(caso,s),Spacer(1,24),tabla(links)]
    doc.build(contenido)
    print("PDF generado:", salida)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",default="")
    parser.add_argument("--repo",default=REPO)
    args = parser.parse_args()
    if args.video:
        validar_url(args.video, {"youtu.be","youtube.com","www.youtube.com","m.youtube.com"})
    validar_url(args.repo, {"github.com","www.github.com"})
    # Los datos personales se solicitan localmente y no quedan en el código público.
    nombre = input("Nombre completo: ").strip()
    codigo = input("Código de matrícula: ").strip()
    correo = input("Correo institucional: ").strip()
    lista = input("Número de lista: ").strip()
    if not all([nombre, codigo, correo, lista]):
        parser.error("Se requieren los cuatro datos del estudiante")
    generar(args.video,args.repo,nombre,codigo,correo,lista)
