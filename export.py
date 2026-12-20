"""Write the per-shop matching table as xlsx, mirroring the TS Master layout.

Like the TS table: the matched product_id (column B) is the hardcoded engine
output (blue, manually overridable); everything derived from it - Astroshop
name/brand/WG/price, Diff, Diff% - stays live Excel formulas, so the sheet
recalculates when prices change. Lookups use INDEX/MATCH for compatibility
across Excel versions and LibreOffice.
"""
from __future__ import annotations
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from .schema import MatchResult, CanonicalRecord
from .catalog import Catalog

HEADERS = [
]
_BLUE = Font(name="Arial", size=10, color="0000FF")     # hardcoded input (matcher output)
_GREEN = Font(name="Arial", size=10, color="008000")    # cross-sheet formula link
_BLACK = Font(name="Arial", size=10)
_NEW_FONT = Font(name="Arial", size=10, bold=True, color="006100")   # "NEU" marker
_HEADER = Font(name="Arial", size=10, bold=True, color="FFFFFF")
_FILL = PatternFill("solid", fgColor="404040")
_REVIEW_FILL = PatternFill("solid", fgColor="FFF2CC")   # light amber for review rows
_NEW_FILL = PatternFill("solid", fgColor="C6EFCE")      # light green for new products


def _to_float(x):
    try:
        return float(str(x).replace(",", "."))
    except (ValueError, TypeError):
        return None


def export_matching_xlsx(shop: str, results: list[MatchResult],
                         records_by_id: dict[str, CanonicalRecord],
                         catalog: Catalog, out_path: str) -> str:
    wb = Workbook()
    ws = wb.active
    ws.title = "Matching"

    # header
    for c, h in enumerate(HEADERS, start=1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font = _HEADER
        cell.fill = _FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"

    for i, r in enumerate(results, start=2):
        rec = records_by_id.get(r.comp_id)
        # prefer the live crawl record's code (always the HAN/SKU); fall back to
        # the stored code, then to the internal tracking id.
        code = (rec.code if (rec and rec.code) else (r.comp_code or r.comp_id))
        ws.cell(row=i, column=1, value=code).font = _BLACK
        n = ws.cell(row=i, column=2, value=("NEU" if r.is_new else ""))    # Neu marker
        n.font = _NEW_FONT
        n.alignment = Alignment(horizontal="center")
        b = ws.cell(row=i, column=3, value=r.product_id or "")            # AS-SKU (input)
        b.font = _BLUE
        ws.cell(row=i, column=4, value=round(r.confidence, 3)).font = _BLACK
        ws.cell(row=i, column=5, value=r.method).font = _BLACK
        ws.cell(row=i, column=6, value=r.status).font = _BLACK
        ws.cell(row=i, column=7, value=r.comp_name).font = _BLACK
        # H,I,J,L -> INDEX/MATCH against Katalog on the product_id in column C
        for col, kcol in ((8, "B"), (9, "C"), (10, "D"), (12, "E")):
            f = (f'=IF($C{i}="","",IFERROR(INDEX(Katalog!${kcol}:${kcol},'
                 f'MATCH($C{i},Katalog!$A:$A,0)),""))')
            ws.cell(row=i, column=col, value=f).font = _GREEN
        kp = ws.cell(row=i, column=11, value=(r.comp_price if r.comp_price is not None else ""))
        kp.font = _BLACK
        kp.number_format = "#,##0.00"
        ws.cell(row=i, column=12).number_format = "#,##0.00"                # AS-Preis (lookup)
        d = ws.cell(row=i, column=13,
                    value=f'=IF(AND(ISNUMBER(K{i}),ISNUMBER(L{i})),K{i}-L{i},"")')   # Diff
        d.font = _BLACK
        d.number_format = "#,##0.00"
        p = ws.cell(row=i, column=14,
                    value=f'=IF(AND(ISNUMBER(M{i}),ISNUMBER(L{i}),L{i}<>0),M{i}/L{i},"")')  # Diff %
        p.font = _BLACK
        p.number_format = "0.0%"
        ws.cell(row=i, column=15,
                value=(round(r.score, 1) if r.score is not None else "")).font = _BLACK
        ws.cell(row=i, column=16, value=r.reason).font = _BLACK
        ws.cell(row=i, column=17, value=(rec.url if rec and rec.url else "")).font = _BLACK
        ws.cell(row=i, column=18, value="").font = _BLACK                  # Kommentar (manual)
        ws.cell(row=i, column=19,
                value=("x" if r.status in ("review", "no_match") else "")).font = _BLACK
        ws.cell(row=i, column=20, value="").font = _BLACK                  # Überprüfung OK? (manual)
        # row highlight: new (green) takes precedence over review (amber)
        fill = _NEW_FILL if r.is_new else (_REVIEW_FILL if r.status == "review" else None)
        if fill is not None:
            for c in range(1, len(HEADERS) + 1):
                ws.cell(row=i, column=c).fill = fill

    widths = [18, 6, 12, 9, 9, 11, 46, 46, 16, 8, 14, 12, 10, 9, 11, 40, 30, 22, 11, 16]
    for c, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(c)].width = w
    ws["C1"].comment = _comment("")

    # Katalog sheet = lookup target (active products)
    kws = wb.create_sheet("Katalog")
    for c, h in enumerate(["product_id", "name", "brand", "cog", "price"], start=1):
        kws.cell(row=1, column=c, value=h).font = Font(name="Arial", size=10, bold=True)
    for j, row in enumerate(catalog.df.itertuples(index=False), start=2):
        kws.cell(row=j, column=1, value=row.product_id)
        kws.cell(row=j, column=2, value=row.name)
        kws.cell(row=j, column=3, value=row.brand)
        kws.cell(row=j, column=4, value=row.cog)
        kws.cell(row=j, column=5, value=_to_float(row.price))

    return _safe_save(wb, out_path)


def _safe_save(wb, out_path: str) -> str:
    """Save the workbook; if the target is locked (open in Excel), write a
    timestamped copy instead of crashing after all the matching work is done.
    """
    import os
    import time
    try:
        wb.save(out_path)
        return out_path
    except PermissionError:
        base, ext = os.path.splitext(out_path)
        alt = f"{base}_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
        wb.save(alt)
        print(f"WARNUNG: {out_path} ist gesperrt (in Excel geoeffnet?). "
              f"Stattdessen geschrieben: {alt}", flush=True)
        return alt


def _comment(text: str):
    from openpyxl.comments import Comment
    return Comment(text, "product_matcher")
