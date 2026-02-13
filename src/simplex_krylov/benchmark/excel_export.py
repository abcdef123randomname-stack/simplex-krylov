"""Export benchmark results to a formatted Excel file."""

from __future__ import annotations

from pathlib import Path

from simplex_krylov.benchmark.runner import BenchmarkResult


def export_to_excel(
    results: list[BenchmarkResult],
    output_path: str | Path,
    accuracy_tol: float = 1e-6,
) -> None:
    """Write benchmark results to a well-formatted Excel workbook.

    Creates one sheet per problem, plus a summary sheet.

    Parameters
    ----------
    results : list[BenchmarkResult]
        One BenchmarkResult per LP problem.
    output_path : str or Path
        Output .xlsx file path.
    accuracy_tol : float
        Threshold used to colour-code pass/fail.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()

    # =====================================================================
    # Styles
    # =====================================================================
    header_font = Font(name="Calibri", bold=True, size=11, color="FFFFFF")
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)

    ref_fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")
    pass_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
    fail_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    warn_fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")

    pass_font = Font(name="Calibri", color="006100")
    fail_font = Font(name="Calibri", color="9C0006")
    warn_font = Font(name="Calibri", color="9C6500")
    ref_font = Font(name="Calibri", bold=True, color="1F4E79")

    data_align = Alignment(horizontal="center", vertical="center")
    num_align = Alignment(horizontal="right", vertical="center")

    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    sci_fmt = "0.00E+00"
    float_fmt = "0.000000"
    time_fmt = "0.0000"

    # =====================================================================
    # Summary sheet
    # =====================================================================
    ws_summary = wb.active
    ws_summary.title = "Summary"

    summary_headers = [
        "Problem",
        "m (constraints)",
        "n (variables)",
        "HiGHS Objective",
        "Method",
        "Parameters",
        "Status",
        "Objective",
        "|Obj Error|",
        "Max Infeasibility",
        "||x - x_HiGHS||",
        "Iterations",
        "Time (s)",
        "Accuracy",
    ]

    # Write summary headers
    for col_idx, hdr in enumerate(summary_headers, start=1):
        cell = ws_summary.cell(row=1, column=col_idx, value=hdr)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align
        cell.border = thin_border

    summary_row = 2

    for bench in results:
        highs = bench.highs_result
        highs_obj = highs.objective

        # HiGHS reference row
        _write_summary_row(
            ws_summary,
            summary_row,
            bench.problem_name,
            bench.num_constraints,
            bench.num_variables,
            highs_obj,
            "HiGHS (reference)",
            "scipy.linprog",
            highs.status,
            highs_obj,
            0.0 if highs_obj is not None else None,
            None,
            None,
            None,
            highs.wall_time,
            "REF",
            ref_fill,
            ref_font,
            thin_border,
            data_align,
            num_align,
            sci_fmt,
            float_fmt,
            time_fmt,
        )
        summary_row += 1

        # Method rows
        for mr in bench.method_results:
            if mr.accuracy_pass:
                verdict = "PASS"
                row_fill = pass_fill
                row_font = pass_font
            elif mr.status == "optimal" and mr.obj_error_vs_highs is not None:
                verdict = "FAIL"
                row_fill = fail_fill
                row_font = fail_font
            elif mr.status == "unbounded" and highs.status == "unbounded":
                verdict = "PASS"
                row_fill = pass_fill
                row_font = pass_font
            else:
                verdict = "WARN"
                row_fill = warn_fill
                row_font = warn_font

            _write_summary_row(
                ws_summary,
                summary_row,
                bench.problem_name,
                bench.num_constraints,
                bench.num_variables,
                highs_obj,
                mr.method_name,
                mr.parameters,
                mr.status,
                mr.objective,
                mr.obj_error_vs_highs,
                mr.max_infeasibility,
                mr.solution_diff_norm,
                mr.iterations,
                mr.wall_time,
                verdict,
                row_fill,
                row_font,
                thin_border,
                data_align,
                num_align,
                sci_fmt,
                float_fmt,
                time_fmt,
            )
            summary_row += 1

        # Blank separator row between problems
        summary_row += 1

    # Auto-fit column widths (approximate)
    col_widths = [18, 14, 12, 16, 20, 28, 12, 16, 14, 18, 16, 12, 10, 10]
    for i, w in enumerate(col_widths, start=1):
        ws_summary.column_dimensions[get_column_letter(i)].width = w

    # Freeze the header row
    ws_summary.freeze_panes = "A2"

    # =====================================================================
    # Per-problem detail sheets
    # =====================================================================
    for bench in results:
        sheet_name = bench.problem_name[:31]  # Excel sheet name limit
        ws = wb.create_sheet(title=sheet_name)

        # Problem info header
        ws.cell(row=1, column=1, value="Problem:").font = Font(bold=True)
        ws.cell(row=1, column=2, value=bench.problem_name)
        ws.cell(row=2, column=1, value="Constraints:").font = Font(bold=True)
        ws.cell(row=2, column=2, value=bench.num_constraints)
        ws.cell(row=3, column=1, value="Variables:").font = Font(bold=True)
        ws.cell(row=3, column=2, value=bench.num_variables)

        highs = bench.highs_result
        ws.cell(row=4, column=1, value="HiGHS Status:").font = Font(bold=True)
        ws.cell(row=4, column=2, value=highs.status)
        ws.cell(row=5, column=1, value="HiGHS Objective:").font = Font(bold=True)
        ws.cell(row=5, column=2, value=highs.objective)
        ws.cell(row=6, column=1, value="Accuracy Tolerance:").font = Font(bold=True)
        ws.cell(row=6, column=2, value=accuracy_tol).number_format = sci_fmt

        # Detail table starting at row 8
        detail_headers = [
            "Method",
            "Parameters",
            "Status",
            "Objective",
            "|Obj Error| vs HiGHS",
            "Max Infeasibility",
            "||x - x_HiGHS||₂",
            "Iterations",
            "Time (s)",
            "Accuracy",
        ]
        for col_idx, hdr in enumerate(detail_headers, start=1):
            cell = ws.cell(row=8, column=col_idx, value=hdr)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_align
            cell.border = thin_border

        row = 9
        for mr in bench.method_results:
            ws.cell(row=row, column=1, value=mr.method_name).border = thin_border
            ws.cell(row=row, column=2, value=mr.parameters).border = thin_border
            ws.cell(row=row, column=3, value=mr.status).border = thin_border

            c = ws.cell(row=row, column=4, value=mr.objective)
            c.number_format = float_fmt
            c.border = thin_border

            c = ws.cell(row=row, column=5, value=mr.obj_error_vs_highs)
            c.number_format = sci_fmt
            c.border = thin_border

            c = ws.cell(row=row, column=6, value=mr.max_infeasibility)
            c.number_format = sci_fmt
            c.border = thin_border

            c = ws.cell(row=row, column=7, value=mr.solution_diff_norm)
            c.number_format = sci_fmt
            c.border = thin_border

            c = ws.cell(row=row, column=8, value=mr.iterations)
            c.border = thin_border

            c = ws.cell(row=row, column=9, value=mr.wall_time)
            c.number_format = time_fmt
            c.border = thin_border

            # Verdict cell
            verdict = "PASS" if mr.accuracy_pass else "FAIL"
            c = ws.cell(row=row, column=10, value=verdict)
            c.border = thin_border
            c.alignment = data_align
            if mr.accuracy_pass:
                c.fill = pass_fill
                c.font = pass_font
            else:
                c.fill = fail_fill
                c.font = fail_font

            row += 1

        # Column widths
        detail_widths = [20, 30, 12, 16, 18, 18, 18, 12, 10, 10]
        for i, w in enumerate(detail_widths, start=1):
            ws.column_dimensions[get_column_letter(i)].width = w

        ws.freeze_panes = "A9"

    # =====================================================================
    # Save
    # =====================================================================
    wb.save(str(output_path))


def _write_summary_row(
    ws,
    row: int,
    problem: str,
    m: int,
    n: int,
    highs_obj,
    method: str,
    params: str,
    status: str,
    objective,
    obj_error,
    max_infeas,
    sol_diff,
    iterations,
    wall_time: float,
    verdict: str,
    row_fill,
    row_font,
    border,
    data_align,
    num_align,
    sci_fmt: str,
    float_fmt: str,
    time_fmt: str,
) -> None:
    """Write one row in the summary sheet."""
    ws.cell(row=row, column=1, value=problem).border = border
    ws.cell(row=row, column=2, value=m).border = border
    ws.cell(row=row, column=3, value=n).border = border

    c = ws.cell(row=row, column=4, value=highs_obj)
    c.number_format = float_fmt
    c.border = border

    ws.cell(row=row, column=5, value=method).border = border
    ws.cell(row=row, column=6, value=params).border = border
    ws.cell(row=row, column=7, value=status).border = border

    c = ws.cell(row=row, column=8, value=objective)
    c.number_format = float_fmt
    c.border = border

    c = ws.cell(row=row, column=9, value=obj_error)
    c.number_format = sci_fmt
    c.border = border

    c = ws.cell(row=row, column=10, value=max_infeas)
    c.number_format = sci_fmt
    c.border = border

    c = ws.cell(row=row, column=11, value=sol_diff)
    c.number_format = sci_fmt
    c.border = border

    c = ws.cell(row=row, column=12, value=iterations)
    c.border = border

    c = ws.cell(row=row, column=13, value=wall_time)
    c.number_format = time_fmt
    c.border = border

    # Verdict cell with conditional formatting
    c = ws.cell(row=row, column=14, value=verdict)
    c.fill = row_fill
    c.font = row_font
    c.alignment = data_align
    c.border = border
