"""Télécharge environ 3 ans d'historique de l'or dans MetaTrader 5, mois par mois.

Ne passe aucun ordre. Se lance seul (MetaTrader 5 ouvert, compte démo) et écrit
donnees3_M5.csv, donnees3_M15.csv, donnees3_M30.csv, donnees3_H1.csv dans ce dossier.
"""
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ANNEES = 3
ECHELLES = ("M5", "M15", "M30", "H1")


def debut_mois(an, mois):
    return datetime(an, mois, 1, tzinfo=timezone.utc)


def telecharger(mt5, symbole, echelle):
    """Remonte mois par mois depuis aujourd'hui et s'arrête après ANNEES ans, ou quand l'historique s'arrête."""
    tf = getattr(mt5, "TIMEFRAME_" + echelle)
    maintenant = datetime.now(timezone.utc)
    an, mois = maintenant.year, maintenant.month
    morceaux, vides = [], 0
    for _ in range(12 * ANNEES + 1):
        debut = debut_mois(an, mois)
        fin = debut_mois(an + (mois == 12), mois % 12 + 1)
        if mois == maintenant.month and an == maintenant.year:
            fin = maintenant
        barres = None
        for essai in range(4):                       # le terminal rapatrie parfois le mois en plusieurs fois
            barres = mt5.copy_rates_range(symbole, tf, debut, fin)
            if barres is not None and len(barres) > 0:
                break
            time.sleep(2)
        n = 0 if barres is None else len(barres)
        print(f"   {echelle} {debut:%m/%Y} : {n} bougies", flush=True)
        if n == 0:
            vides += 1
            if vides >= 3:
                print(f"   {echelle} : plus d'historique avant {debut:%m/%Y}.", flush=True)
                break
        else:
            vides = 0
            morceaux.append(pd.DataFrame(barres))
        an, mois = (an - 1, 12) if mois == 1 else (an, mois - 1)
    if not morceaux:
        raise SystemExit(f"Aucune donnée en {echelle} : {mt5.last_error()}")
    df = pd.concat(morceaux).drop_duplicates("time").sort_values("time").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["time"], unit="s")      # heure du serveur du courtier
    df["cout"] = df["spread"] * mt5.symbol_info(symbole).point
    return df.iloc[:-1]                                    # on enlève la dernière bougie, peut-être en cours


def main():
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise SystemExit(f"Connexion à MT5 impossible : {mt5.last_error()}")
    try:
        symbole = next((x.name for x in mt5.symbols_get() or [] if x.name.startswith("XAUUSD")), None)
        if symbole is None:
            raise SystemExit("Aucun symbole XAUUSD.")
        mt5.symbol_select(symbole, True)
        for ech in ECHELLES:
            print(f"{ech}...", flush=True)
            df = telecharger(mt5, symbole, ech)
            df.to_csv(Path(__file__).with_name(f"donnees3_{ech}.csv"), index=False)
            print(f"{ech} : {len(df)} bougies, du {df.date.iloc[0]:%d/%m/%Y} au {df.date.iloc[-1]:%d/%m/%Y}", flush=True)
    finally:
        mt5.shutdown()
    print("Terminé.")


if __name__ == "__main__":
    main()
