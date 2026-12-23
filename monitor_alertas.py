#!/usr/bin/env python3
"""
Agente continuo de alertas de entrada y salida con notificaciones push via ntfy.sh.
Monitorea tus 15 activos (EE. UU. en USD, ADRs argentinos en USD, TGS en ARS y USD,
y Bitcoin en USD) usando RSI(14), EMA 20/50, variación diaria y extremos de 52 semanas,
con cooldown anti-spam.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# CONFIGURACIÓN PRINCIPAL (podés ajustar estos parámetros a tu gusto)
# ==============================================================================

NTFY_SERVER = os.getenv("NTFY_SERVER", "https://ntfy.sh").rstrip("/")
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "").strip()
STATE_FILE = Path(os.getenv("STATE_FILE", "estado_alertas.json"))
COOLDOWN_HORAS = float(os.getenv("COOLDOWN_HORAS", "6"))

# Umbrales de la estrategia base
RSI_SOBREVENTA = 32.0   # Alerta de ENTRADA si RSI <= 32
RSI_SOBRECOMPRA = 72.0  # Alerta de SALIDA si RSI >= 72
DIST_MIN_52S_PCT = 8.0  # Alerta de ENTRADA si está a <= 8% del mínimo de 52 semanas
DIST_MAX_52S_PCT = 3.0  # Alerta de SALIDA si está a <= 3% del máximo de 52 semanas

# Lista de activos (15 activos; TGS monitoreada tanto en USD como en ARS)
ACTIVOS = [
    # EE. UU. (USD)
    {"ticker": "NVDA", "nombre": "Nvidia", "mercado": "NASDAQ", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": True},
    {"ticker": "GOOGL", "nombre": "Alphabet", "mercado": "NASDAQ", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": False},
    {"ticker": "PLTR", "nombre": "Palantir", "mercado": "NASDAQ", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": False},
    {"ticker": "CAT", "nombre": "Caterpillar", "mercado": "NYSE", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": False},
    {"ticker": "MU", "nombre": "Micron", "mercado": "NASDAQ", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": True},
    {"ticker": "SNDK", "nombre": "SanDisk", "mercado": "NASDAQ", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": False},
    {"ticker": "NFLX", "nombre": "Netflix", "mercado": "NASDAQ", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": False},
    {"ticker": "MELI", "nombre": "MercadoLibre", "mercado": "NASDAQ", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": False},
    {"ticker": "PFE", "nombre": "Pfizer", "mercado": "NYSE", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": False},
    {"ticker": "ORCL", "nombre": "Oracle", "mercado": "NYSE", "moneda": "USD", "caida_alerta": -4.0, "suba_alerta": 5.0, "en_cartera": False},
    # Argentinas en USD (ADRs NYSE)
    {"ticker": "YPF", "nombre": "YPF (ADR)", "mercado": "NYSE", "moneda": "USD", "caida_alerta": -4.5, "suba_alerta": 5.5, "en_cartera": True},
    {"ticker": "VIST", "nombre": "Vista Energy (ADR)", "mercado": "NYSE", "moneda": "USD", "caida_alerta": -4.5, "suba_alerta": 5.5, "en_cartera": True},
    {"ticker": "PAM", "nombre": "Pampa Energía (ADR)", "mercado": "NYSE", "moneda": "USD", "caida_alerta": -4.5, "suba_alerta": 5.5, "en_cartera": True},
    {"ticker": "TGS", "nombre": "TGS (ADR)", "mercado": "NYSE", "moneda": "USD", "caida_alerta": -4.5, "suba_alerta": 5.5, "en_cartera": True},
    # Argentina BYMA en ARS (solo TGSU2)
    {"ticker": "TGSU2.BA", "nombre": "TGS (BYMA)", "mercado": "BYMA", "moneda": "ARS", "caida_alerta": -5.0, "suba_alerta": 6.0, "en_cartera": True},
    # Cripto (USD)
    {"ticker": "BTC-USD", "nombre": "Bitcoin", "mercado": "CRYPTO", "moneda": "USD", "caida_alerta": -6.0, "suba_alerta": 7.0, "en_cartera": False},
]


# ==============================================================================
# UTILIDADES Y CÁLCULOS TÉCNICOS
# ==============================================================================

def formato_ar(valor: float, decimales: int = 2) -> str:
    """Formatea números al estilo argentino: 1.488,75."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def calcular_rsi(cierres: pd.Series, periodo: int = 14) -> Optional[float]:
    """Calcula el RSI(14) con suavizado de Wilder."""
    if len(cierres) < periodo + 2:
        return None
    delta = cierres.diff()
    ganancias = delta.clip(lower=0.0)
    perdidas = -delta.clip(upper=0.0)
    avg_gain = ganancias.ewm(alpha=1 / periodo, min_periods=periodo, adjust=False).mean()
    avg_loss = perdidas.ewm(alpha=1 / periodo, min_periods=periodo, adjust=False).mean()
    ultima_perdida = float(avg_loss.iloc[-1])
    ultima_ganancia = float(avg_gain.iloc[-1])
    if ultima_perdida == 0:
        return 100.0 if ultima_ganancia > 0 else 50.0
    rs = ultima_ganancia / ultima_perdida
    return 100.0 - (100.0 / (1.0 + rs))


def evaluar_activo(activo: Dict, df: pd.DataFrame) -> List[Dict]:
    """Evalúa reglas de ENTRADA y SALIDA sobre el historial diario de un activo."""
    if df is None or df.empty or "Close" not in df.columns:
        return []

    cierres = df["Close"].dropna()
    if len(cierres) < 25:
        return []

    precio_actual = float(cierres.iloc[-1])
    cierre_previo = float(cierres.iloc[-2])
    var_pct = ((precio_actual - cierre_previo) / cierre_previo) * 100.0 if cierre_previo else 0.0

    rsi = calcular_rsi(cierres, 14)
    ema20 = cierres.ewm(span=20, adjust=False).mean()
    ema50 = cierres.ewm(span=50, adjust=False).mean()

    cruce_alcista = len(cierres) >= 52 and (ema20.iloc[-2] <= ema50.iloc[-2]) and (ema20.iloc[-1] > ema50.iloc[-1])
    cruce_bajista = len(cierres) >= 52 and (ema20.iloc[-2] >= ema50.iloc[-2]) and (ema20.iloc[-1] < ema50.iloc[-1])

    ventana_52s = cierres.tail(252)
    min_52s = float(ventana_52s.min())
    max_52s = float(ventana_52s.max())
    dist_min_pct = ((precio_actual - min_52s) / min_52s) * 100.0 if min_52s else 999.0
    dist_max_pct = ((max_52s - precio_actual) / max_52s) * 100.0 if max_52s else 999.0

    motivos_entrada: List[str] = []
    motivos_salida: List[str] = []

    if rsi is not None and rsi <= RSI_SOBREVENTA:
        motivos_entrada.append(f"RSI sobreventa ({formato_ar(rsi, 1)})")
    if var_pct <= activo["caida_alerta"]:
        motivos_entrada.append(f"Caida diaria fuerte ({formato_ar(var_pct, 2)}%)")
    if cruce_alcista:
        motivos_entrada.append("Cruce alcista EMA20 > EMA50")
    if dist_min_pct <= DIST_MIN_52S_PCT:
        motivos_entrada.append(f"Cerca de minimo 52s (+{formato_ar(dist_min_pct, 1)}%)")

    if rsi is not None and rsi >= RSI_SOBRECOMPRA:
        motivos_salida.append(f"RSI sobrecompra ({formato_ar(rsi, 1)})")
    if var_pct >= activo["suba_alerta"]:
        motivos_salida.append(f"Suba diaria fuerte (+{formato_ar(var_pct, 2)}%)")
    if cruce_bajista:
        motivos_salida.append("Cruce bajista EMA20 < EMA50")
    if dist_max_pct <= DIST_MAX_52S_PCT:
        motivos_salida.append(f"Cerca de maximo 52s (-{formato_ar(dist_max_pct, 1)}%)")

    alertas: List[Dict] = []
    base = {
        "ticker": activo["ticker"],
        "nombre": activo["nombre"],
        "mercado": activo["mercado"],
        "moneda": activo["moneda"],
        "en_cartera": activo["en_cartera"],
        "precio": precio_actual,
        "var_pct": var_pct,
        "rsi": rsi,
    }

    if motivos_entrada:
        alertas.append({**base, "tipo": "ENTRADA", "motivos": motivos_entrada})
    if motivos_salida:
        alertas.append({**base, "tipo": "SALIDA", "motivos": motivos_salida})

    return alertas


# ==============================================================================
# CONTROL DE COOLDOWN (ANTI-SPAM) Y ENVÍO PUSH VIA NTFY
# ==============================================================================

def cargar_estado(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def guardar_estado(path: Path, estado: Dict[str, str]) -> None:
    path.write_text(json.dumps(estado, indent=2, ensure_ascii=False), encoding="utf-8")


def en_cooldown(estado: Dict[str, str], clave: str, ahora: datetime, horas: float) -> bool:
    marca = estado.get(clave)
    if not marca:
        return False
    try:
        ultimo = datetime.fromisoformat(marca)
    except ValueError:
        return False
    return (ahora - ultimo) < timedelta(hours=horas)


def enviar_push_ntfy(
    titulo: str,
    mensaje: str,
    prioridad: str = "default",
    tags: str = "chart_with_upwards_trend",
) -> None:
    if not NTFY_TOPIC:
        raise RuntimeError(
            "Falta la variable de entorno NTFY_TOPIC. Configurá tu canal privado de ntfy."
        )
    url = f"{NTFY_SERVER}/{NTFY_TOPIC}"
    headers = {
        "Title": titulo.encode("utf-8"),
        "Priority": prioridad,
        "Tags": tags,
    }
    resp = requests.post(url, data=mensaje.encode("utf-8"), headers=headers, timeout=15)
    resp.raise_for_status()


def construir_notificacion(alerta: Dict) -> Tuple[str, str, str, str]:
    signo = "+" if alerta["var_pct"] >= 0 else ""
    etiqueta_cartera = " [EN CARTERA]" if alerta["en_cartera"] else ""
    tipo = alerta["tipo"]

    titulo = f"{tipo}: {alerta['nombre']} ({alerta['ticker']}){etiqueta_cartera}"
    rsi_txt = formato_ar(alerta["rsi"], 1) if alerta["rsi"] is not None else "N/D"
    motivos_txt = " | ".join(alerta["motivos"])

    mensaje = (
        f"Precio: {alerta['moneda']} {formato_ar(alerta['precio'])} "
        f"({signo}{formato_ar(alerta['var_pct'])}%)\n"
        f"RSI(14): {rsi_txt} | Mercado: {alerta['mercado']}\n"
        f"Motivo: {motivos_txt}"
    )

    if tipo == "SALIDA" and alerta["en_cartera"]:
        prioridad = "high"
        tags = "rotating_light,money_with_wings"
    elif tipo == "ENTRADA":
        prioridad = "high" if alerta["en_cartera"] else "default"
        tags = "chart_with_downwards_trend,bell"
    else:
        prioridad = "default"
        tags = "chart_with_upwards_trend,bell"

    return titulo, mensaje, prioridad, tags


# ==============================================================================
# DESCARGA DE DATOS Y EJECUCIÓN PRINCIPAL
# ==============================================================================

def descargar_historial(ticker: str) -> Optional[pd.DataFrame]:
    try:
        df = yf.Ticker(ticker).history(period="1y", interval="1d", auto_adjust=False)
        return df if not df.empty else None
    except Exception as exc:
        print(f"[WARN] No se pudo consultar {ticker}: {exc}", file=sys.stderr)
        return None


def ejecutar_monitoreo(dry_run: bool = False) -> int:
    ahora = datetime.now(timezone.utc)
    estado = cargar_estado(STATE_FILE)
    enviadas = 0

    for activo in ACTIVOS:
        df = descargar_historial(activo["ticker"])
        if df is None:
            continue

        for alerta in evaluar_activo(activo, df):
            clave = f"{alerta['ticker']}::{alerta['tipo']}"
            if en_cooldown(estado, clave, ahora, COOLDOWN_HORAS):
                print(f"[SKIP] {clave} en cooldown ({COOLDOWN_HORAS}h).")
                continue

            titulo, mensaje, prioridad, tags = construir_notificacion(alerta)
            print(f"[ALERTA] {titulo}\n{mensaje}\n")

            if not dry_run:
                enviar_push_ntfy(titulo, mensaje, prioridad=prioridad, tags=tags)
                estado[clave] = ahora.isoformat()
                enviadas += 1

    if not dry_run:
        guardar_estado(STATE_FILE, estado)

    print(f"Chequeo completado ({ahora.strftime('%Y-%m-%d %H:%M UTC')}). Alertas enviadas: {enviadas}.")
    return enviadas


def main() -> None:
    parser = argparse.ArgumentParser(description="Agente de alertas bursátiles con push via ntfy.")
    parser.add_argument("--dry-run", action="store_true", help="Evalúa los activos sin enviar push.")
    parser.add_argument("--test", action="store_true", help="Envía una notificación push de prueba.")
    args = parser.parse_args()

    if args.test:
        enviar_push_ntfy(
            titulo="Prueba exitosa: Agente de Alertas",
            mensaje="Tus notificaciones push con ntfy estan conectadas y listas para monitorear los 15 activos.",
            prioridad="default",
            tags="white_check_mark,rocket",
        )
        print("Notificación de prueba enviada correctamente.")
        return

    ejecutar_monitoreo(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
