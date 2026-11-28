"""Generate synthetic engineering PDF datasheet (3 pages, 2 tables each)."""
from fpdf import FPDF
from fpdf.enums import XPos, YPos

class EngineeringPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.cell(0, 6, "CDU-1 Crude Preheat Train - Engineering Datasheet", align="C")
        self.ln(2)
        self.set_draw_color(0, 0, 0)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 5, f"Page {self.page_no()} | CONFIDENTIAL - SYNTHETIC DATA", align="C")


def add_table(pdf, headers, col_widths, rows, title):
    """Draw a simple grid table with a title row."""
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(0, 6, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    # Header row
    pdf.set_fill_color(220, 220, 220)
    pdf.set_font("Helvetica", "B", 8)
    for h, w in zip(headers, col_widths):
        pdf.cell(w, 7, h, border=1, fill=True)
    pdf.ln()

    # Data rows
    pdf.set_font("Helvetica", "", 8)
    for row in rows:
        for val, w in zip(row, col_widths):
            pdf.cell(w, 6, str(val), border=1)
        pdf.ln()
    pdf.ln(4)


def build():
    pdf = EngineeringPDF()
    pdf.set_margins(10, 15, 10)
    pdf.set_auto_page_break(True, margin=15)

    # ── PAGE 1: Equipment Register ─────────────────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Page 1 - Equipment Register", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    eq_headers = ["Equipment ID", "Class", "FLOC", "Design Temp (degC)", "Design Press (barg)", "Fluid"]
    eq_widths  = [28, 32, 32, 28, 32, 28]
    eq_rows = [
        ["E-101A", "HEAT_EXCHANGER",    "CDU-1-PH-001", "280", "25.0", "crude_oil"],
        ["E-101B", "HEAT_EXCHANGER",    "CDU-1-PH-002", "280", "25.0", "crude_oil"],
        ["P-201A", "CENTRIFUGAL_PUMP",  "CDU-1-PH-010", "120", "18.0", "crude_oil"],
        ["P-201B", "CENTRIFUGAL_PUMP",  "CDU-1-PH-011", "120", "18.0", "crude_oil"],
        ["FCV-301","CONTROL_VALVE",     "CDU-1-PH-020", "150", "20.0", "crude_oil"],
        ["V-401",  "PRESSURE_VESSEL",   "CDU-1-PH-030", "100", "10.0", "crude_oil"],
        ["PSV-401","SAFETY_VALVE",      "CDU-1-PH-031", "100", "12.0", "crude_oil"],
        ["LV-501", "CONTROL_VALVE",     "CDU-1-PH-040", "100", "10.0", "crude_oil"],
    ]
    add_table(pdf, eq_headers, eq_widths, eq_rows, "Table 1.1 - Equipment List (CDU-1 Preheat)")

    crit_headers = ["Equipment ID", "Criticality", "Train", "Standby", "Notes"]
    crit_widths  = [28, 24, 20, 20, 88]
    crit_rows = [
        ["E-101A",  "A",    "A", "E-101B",  "Primary heat exchanger - crude preheat duty"],
        ["E-101B",  "N/A",  "B", "E-101A",  "Standby heat exchanger - criticality not assigned"],
        ["P-201A",  "A",    "A", "P-201B",  "Crude charge pump - primary"],
        ["P-201B",  "A",    "B", "P-201A",  "Crude charge pump - standby"],
        ["FCV-301", "B",    "-", "-",        "Flow control - crude to E-101 battery"],
        ["V-401",   "A",    "-", "-",        "Surge drum - upstream of charge pumps"],
        ["PSV-401", "A",    "-", "-",        "Relief device on V-401"],
        ["LV-501",  "B",    "-", "-",        "Surge drum level control outlet"],
    ]
    add_table(pdf, crit_headers, crit_widths, crit_rows, "Table 1.2 - Criticality and Train Assignment")

    # ── PAGE 2: Instrument Loop Table ──────────────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Page 2 - Instrument Loop Register", ln=True)
    pdf.ln(2)

    loop_headers = ["Instrument ID", "Loop ID", "Equipment ID", "Variable", "Range Min", "Range Max", "Unit"]
    loop_widths  = [28, 20, 28, 24, 22, 22, 16]
    loop_rows = [
        ["TE-401A", "401", "E-101A",  "temperature", "0",   "280", "degC"],
        ["TE-401B", "401", "E-101B",  "temperature", "0",   "280", "degC"],
        ["TE-402A", "402", "E-101A",  "temperature", "0",   "280", "degC"],
        ["TE-402B", "402", "E-101B",  "temperature", "0",   "280", "degC"],
        ["TE-403A", "403", "E-101A",  "temperature", "0",   "280", "degC"],
        ["PI-201A", "201", "P-201A",  "pressure",    "0",   "18",  "barg"],
        ["PI-201B", "201", "P-201B",  "pressure",    "0",   "18",  "barg"],
        ["FI-301",  "301", "FCV-301", "flow",        "0",   "500", "m3/h"],
        ["LI-501",  "501", "V-401",   "level",       "0",   "100", "%"],
        ["AMP-201A","201", "P-201A",  "current",     "0",   "120", "A"],
        ["AMP-201B","201", "P-201B",  "current",     "0",   "120", "A"],
    ]
    add_table(pdf, loop_headers, loop_widths, loop_rows, "Table 2.1 - Instrument Loop Register")

    tag_headers = ["Instrument ID", "PI Tag Pattern", "Tag Suffix", "Measured Variable", "Typical Unit"]
    tag_widths  = [28, 48, 24, 36, 24]
    tag_rows = [
        ["TE-401A", "101_TI_401A",   "PV", "temperature", "degC"],
        ["TE-401B", "101_TI_401B",   "PV", "temperature", "degC"],
        ["TE-402A", "101_TI_402A",   "PV", "temperature", "degC"],
        ["TE-402B", "101_TI_402B",   "PV", "temperature", "degC"],
        ["TE-403A", "101_TI_403A",   "PV", "temperature", "degC"],
        ["PI-201A", "101_PI_201A",   "PV", "pressure",    "barg"],
        ["PI-201B", "101_PI_201B",   "PV", "pressure",    "barg"],
        ["FI-301",  "101_FI_301",    "PV", "flow",        "m3/h"],
        ["LI-501",  "101_LI_501",    "PV", "level",       "%"],
        ["AMP-201A","P201A_AMP",     "PV", "current",     "A"],
        ["AMP-201B","P201B_AMP",     "PV", "current",     "A"],
    ]
    add_table(pdf, tag_headers, tag_widths, tag_rows, "Table 2.2 - PI Tag Pattern to Instrument Mapping")

    # ── PAGE 3: Equipment-to-Instrument Association ────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Page 3 - Equipment-to-Instrument Association", ln=True)
    pdf.ln(2)

    assoc_headers = ["Equipment ID", "Train", "Instrument IDs on Equipment", "Loop IDs"]
    assoc_widths  = [28, 16, 100, 36]
    assoc_rows = [
        ["E-101A",  "A", "TE-401A, TE-402A, TE-403A",          "401, 402, 403"],
        ["E-101B",  "B", "TE-401B, TE-402B",                    "401, 402"],
        ["P-201A",  "A", "PI-201A, AMP-201A",                   "201"],
        ["P-201B",  "B", "PI-201B, AMP-201B",                   "201"],
        ["FCV-301", "-", "FI-301, FCV301_POS_FB",               "301"],
        ["V-401",   "-", "LI-501",                              "501"],
        ["PSV-401", "-", "PSV401_STATE",                        "-"],
        ["LV-501",  "-", "LV501_POS_FB",                        "-"],
    ]
    add_table(pdf, assoc_headers, assoc_widths, assoc_rows, "Table 3.1 - Equipment-to-Instrument Association")

    note_headers = ["Note", "Detail"]
    note_widths  = [30, 150]
    note_rows = [
        ["Train A/B",    "E-101A and E-101B share loop numbers 401 and 402. Train suffix in tag name (A/B) disambiguates."],
        ["P-201 loops",  "P-201A and P-201B share loop 201 for pressure and current. Suffix A/B required for correct mapping."],
        ["FCV-301",      "Single train - no A/B suffix. FI-301 and FCV301_POS_FB both map unambiguously."],
        ["Standby note", "P-201B and E-101B are standby units. Their tags may show near-zero telemetry during normal ops."],
    ]
    add_table(pdf, note_headers, note_widths, note_rows, "Table 3.2 - Engineering Notes")

    pdf.output("data/equipment_datasheets.pdf")
    print("Generated: data/equipment_datasheets.pdf")


if __name__ == "__main__":
    build()