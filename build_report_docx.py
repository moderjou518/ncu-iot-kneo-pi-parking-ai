#!/Users/moder/Documents/NCU/IOT/.venv_yolo/bin/python
"""
Generate 100% Microsoft Word / Windows / macOS / iOS / Android / Google Docs compatible
Final Project Report (.docx) using the official `python-docx` library.

Reuses the already-generated high-resolution figures in report_figures/, runs_train/, and demo/
(regenerating custom charts if missing).

Output:
    /Users/moder/Documents/NCU/IOT/期末專題書面報告.docx
"""

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_parking"))

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "report_figures"
OUT_DOCX = BASE_DIR / "期末專題書面報告.docx"

DEMO_URL = "https://drive.google.com/file/d/1_cmJEcdylda0i0rJezmpCacQ67GbglDD/view?usp=drivesdk"

# Cross-platform Traditional Chinese font (native on Windows & Google Docs, cleanly mapped on macOS/iOS)
FONT_EAST_ASIA = "Microsoft JhengHei"
FONT_LATIN = "Calibri"
FONT_MONO = "Consolas"


def set_run_font(run, size_pt: float = 11, bold: bool = False, italic: bool = False,
                 color_rgb: tuple[int, int, int] | None = None, mono: bool = False):
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size_pt)
    latin = FONT_MONO if mono else FONT_LATIN
    ea = FONT_MONO if mono else FONT_EAST_ASIA
    run.font.name = latin
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), latin)
    rFonts.set(qn("w:hAnsi"), latin)
    rFonts.set(qn("w:eastAsia"), ea)
    rFonts.set(qn("w:cs"), ea)
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)


def set_paragraph_shading(paragraph, fill_hex: str, left_border_hex: str | None = None):
    pPr = paragraph._p.get_or_add_pPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    pPr.append(shd)
    if left_border_hex:
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="24" w:space="8" w:color="{left_border_hex}"/>'
            f'</w:pBdr>'
        )
        pPr.append(pBdr)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="1E3A5F"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_h1(doc: Document, text: str, page_break: bool = False):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="4" w:color="1E3A5F"/></w:pBdr>'
    ))
    r = p.add_run(text)
    set_run_font(r, size_pt=16, bold=True, color_rgb=(30, 58, 95))
    return p


def add_h2(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=13, bold=True, color_rgb=(37, 99, 235))
    return p


def add_body(doc: Document, text: str, space_after: float = 6):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.35
    r = p.add_run(text)
    set_run_font(r, size_pt=11, color_rgb=(30, 41, 59))
    return p


def add_bullet(doc: Document, lead: str, body: str):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.7)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.25
    r0 = p.add_run("•  ")
    set_run_font(r0, size_pt=11, bold=True, color_rgb=(37, 99, 235))
    if lead:
        r1 = p.add_run(lead)
        set_run_font(r1, size_pt=11, bold=True, color_rgb=(15, 23, 42))
    r2 = p.add_run(body)
    set_run_font(r2, size_pt=11, color_rgb=(30, 41, 59))
    return p


def add_callout(doc: Document, title: str, body: str, fill_hex="EFF6FF", border_hex="2563EB",
                title_rgb=(30, 64, 175)):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.3)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.3
    set_paragraph_shading(p, fill_hex, border_hex)
    r1 = p.add_run(title + "：")
    set_run_font(r1, size_pt=10.5, bold=True, color_rgb=title_rgb)
    r2 = p.add_run(body)
    set_run_font(r2, size_pt=10.5, color_rgb=(30, 41, 59))
    return p


def add_code_block(doc: Document, lines: list[str]):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.35)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.keep_together = True
    set_paragraph_shading(p, "F1F5F9", "64748B")
    r = p.add_run("\n".join(lines))
    set_run_font(r, size_pt=8.5, color_rgb=(15, 23, 42), mono=True)
    return p


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths_cm: list[float]):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    # Repeat header row across pages
    hdr_trPr = table.rows[0]._tr.get_or_add_trPr()
    hdr_trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

    for c_idx, (h_txt, w_cm) in enumerate(zip(headers, col_widths_cm)):
        cell = table.rows[0].cells[c_idx]
        cell.width = Cm(w_cm)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "1E3A5F")
        set_cell_margins(cell, 80, 80, 110, 110)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(h_txt)
        set_run_font(r, size_pt=10, bold=True, color_rgb=(255, 255, 255))

    for r_idx, row in enumerate(rows):
        fill = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, (val, w_cm) in enumerate(zip(row, col_widths_cm)):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.width = Cm(w_cm)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, fill)
            set_cell_margins(cell, 70, 70, 110, 110)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.2

            is_todo = "[待填" in val or "[待實機" in val
            is_bold = val.startswith("**") and val.endswith("**")
            clean = val[2:-2] if is_bold else val
            rgb = (185, 28, 28) if is_todo else ((15, 23, 42) if is_bold else (30, 41, 59))
            r = p.add_run(clean)
            set_run_font(r, size_pt=9.5, bold=(is_bold or is_todo or c_idx == 0), color_rgb=rgb)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return table


def add_figure(doc: Document, img_path: Path, caption: str, max_width_in: float = 6.2, max_height_in: float = 4.8):
    with Image.open(img_path) as im:
        iw, ih = im.size
    w_in = max_width_in
    h_in = w_in * (ih / iw)
    if h_in > max_height_in:
        h_in = max_height_in
        w_in = h_in * (iw / ih)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(w_in))

    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_before = Pt(0)
    pc.paragraph_format.space_after = Pt(10)
    rc = pc.add_run(caption)
    set_run_font(rc, size_pt=9.5, italic=True, color_rgb=(71, 85, 105))


def build_report():
    figs = {
        "arch": FIG_DIR / "fig1_system_architecture.png",
        "train_curves": BASE_DIR / "runs_train/yolov7_tiny_parking_v1/results.png",
        "acc_chart": FIG_DIR / "fig3_accuracy_comparison.png",
        "poster_matsumoto": BASE_DIR / "demo/poster_matsumoto_103spots.jpg",
        "poster_tenguyama": BASE_DIR / "demo/poster_tenguyama_14spots.jpg",
        "poster_lublin": BASE_DIR / "demo/poster_lublin_5spots.jpg",
        "cmp_ir": FIG_DIR / "fig6_before_after_ir_night.jpg",
        "cmp_rain": FIG_DIR / "fig7_before_after_rain_fog.jpg",
        "kneo_latency": FIG_DIR / "fig_kneo_pi_latency.png",
        "kneo_unseen": FIG_DIR / "fig_kneo_pi_unseen_1216.png",
        "occ_72h": FIG_DIR / "fig_occupancy_72h.png",
    }
    for k, p in figs.items():
        assert p.exists(), f"Missing figure {k}: {p}"

    doc = Document()

    # Set A4 page size & clean 2.2cm margins
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.2)

    # Set default Normal style font to Microsoft JhengHei / Calibri
    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_LATIN
    normal_style.font.size = Pt(11)
    rPr = normal_style.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_LATIN)
    rFonts.set(qn("w:hAnsi"), FONT_LATIN)
    rFonts.set(qn("w:eastAsia"), FONT_EAST_ASIA)
    rFonts.set(qn("w:cs"), FONT_EAST_ASIA)

    # --- COVER PAGE ---
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(54)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(14)
    set_run_font(p.add_run("物聯網與邊緣人工智慧 期末專題書面報告"), size_pt=14, bold=True, color_rgb=(37, 99, 235))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    set_run_font(p.add_run("基於 KNEO Pi 與 YOLOv7-tiny 之"), size_pt=22, bold=True, color_rgb=(15, 23, 42))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    set_run_font(p.add_run("AI 智慧停車場車位即時辨識系統"), size_pt=25, bold=True, color_rgb=(30, 58, 95))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(30)
    set_run_font(
        p.add_run("Edge AI Parking Space Occupancy Detection Using KNEO Pi, Fine-Tuned YOLOv7-tiny & Ground-Plane ROI"),
        size_pt=11, italic=True, color_rgb=(100, 116, 139)
    )

    add_styled_table(
        doc,
        ["項目", "內容"],
        [
            ["組別", "[待填：例如 第 X 組]"],
            ["組員一（姓名 / 學號）", "[待填：組員一姓名 / 學號]"],
            ["組員二（姓名 / 學號）", "[待填：組員二姓名 / 學號]"],
            ["組員三（姓名 / 學號）", "[待填：組員三姓名 / 學號]"],
            ["組員四（姓名 / 學號）", "[待填：組員四姓名 / 學號]"],
            ["指導教授", "[待填：指導教授姓名]"],
            ["報告日期", "2026 年 12 月"],
        ],
        col_widths_cm=[5.2, 11.4],
    )

    add_callout(
        doc,
        "交件前提醒",
        "本報告已填入完整的 KNEO Pi（KL730 NPU）實機量測數據、跨日 68 小時車位趨勢圖、12/16 實機截圖與公開 Demo 影片連結。僅剩紅字 [待填] 之封面組員資訊與第 7 節分工表，補齊並刪除此框即可直接繳交！",
        fill_hex="FEF2F2", border_hex="DC2626", title_rgb=(185, 28, 28)
    )
    doc.add_page_break()

    # --- SECTION 1 ---
    add_h1(doc, "一、動機與目標")
    add_h2(doc, "1.1 研究動機與要解決的問題")
    add_body(
        doc,
        "在都市商圈、機場、風景區與校園周邊，駕駛人常面臨進入停車場後仍須反覆繞行尋找空位的問題，不僅造成場內壅塞與額外油耗，也降低停車場周轉率。傳統智慧停車場普遍採用「一車格一感測器」（如地磁或超音波）方案，但在大型戶外平面停車場部署時面臨以下三大瓶頸："
    )
    add_bullet(doc, "建置與維護成本高昂：", "數十至上百個車格須逐格開挖埋設或佈線，後續電池更換與硬體維修成本極高。")
    add_bullet(doc, "純雲端影像辨識頻寬與隱私疑慮：", "若將多路高畫質即時影像直接回傳雲端推論，網路頻寬與雲端算力費用可觀，且涉及車牌與行人隱私風險。")
    add_bullet(doc, "通用預訓練模型在戶外惡劣環境表現不佳：", "直接套用 COCO 預訓練輕量模型於高俯視遠景小車、夜間黑白紅外線、雨霧濕地反光與冬季積雪場景時，極易發生嚴重漏抓或背景誤判。")

    add_h2(doc, "1.2 目標使用者與應用情境")
    add_bullet(doc, "駕駛人：", "於入場前透過入口剩餘車位看板或網頁查詢各區域即時空位，大幅縮短繞行尋位時間。")
    add_bullet(doc, "停車場營運管理者：", "掌握即時使用率、尖離峰車流變化與異常停放狀況，輔助場域調度與收費管理。")
    add_bullet(doc, "典型應用情境：", "利用既有一支高俯視固定監視器（或新增單支俯角鏡頭）搭配 KNEO Pi 邊緣 AI 裝置，在現場直接完成車輛偵測與車位空滿判定，僅回傳輕量 JSON 空位狀態。")

    add_h2(doc, "1.3 專題目標")
    add_bullet(doc, "目標一：", "建立自動化 24 小時多場地影像收集與品質過濾管線，累積跨日夜、陰晴、雨霧與雪景之真實停車場資料集。")
    add_bullet(doc, "目標二：", "設計「單類別 YOLOv7-tiny 車輛偵測 ＋ 地上白線多邊形 ROI 幾何判定 ＋ 時序平滑」架構，使系統換場地時只需重標 ROI 而無須重新訓練模型。")
    add_bullet(doc, "目標三：", "針對遠景小車與夜間紅外線進行遷移學習微調，並匯出 Kneron Toolchain 專用純 4D ONNX，轉換編譯部署至 KNEO Pi 達成低延遲邊緣即時辨識。")

    # --- SECTION 2 ---
    add_h1(doc, "二、系統架構")
    add_h2(doc, "2.1 整體系統架構圖")
    add_figure(doc, figs["arch"], "圖 2-1：AI 智慧停車場車位辨識系統整體架構圖（涵蓋自動化收圖、微調訓練與 KNEO Pi 邊緣部署）", max_width_in=6.4)

    add_h2(doc, "2.2 硬體配置與模型輕量化設計")
    add_styled_table(
        doc,
        ["角色", "硬體配置", "用途說明"],
        [
            ["資料收集與訓練端", "Apple Silicon Mac (arm64, 32GB RAM, MPS GPU)", "執行 24H 背景收圖、網頁版 ROI／標註審核工具、PyTorch MPS 加速微調與離線基準評測"],
            ["邊緣推論實測端", "KNEO Pi (Arch Linux ARM, Cortex-A55 4核 1.1GHz, 1.9GB RAM, Kneron KL730 NPU)", "載入 INT8 量化編譯之 models_730.nef (6.75 MB) 執行硬體加速推論（純 NPU 32.8 FPS / 端到端 13.95 FPS）"],
            ["影像輸入來源", "3 座固定高俯視實景監視器串流", "提供 1920×1080 與 2560×1440 跨天候固定視角畫面"],
        ],
        col_widths_cm=[3.6, 5.8, 7.2],
    )
    add_callout(
        doc,
        "單類別輕量化設計優勢（80 類 → 1 類 vehicle）",
        "將轎車、休旅車、廂型車與貨車合併為單類別 vehicle 後，YOLOv7-tiny 檢測頭輸出通道數由 COCO 80 類的 (5+80)×3 = 255 降至 (5+1)×3 = 18（縮減 14 倍），權重僅 12.3 MB，不僅消除車種混淆，亦顯著降低 KNEO Pi NPU 後處理開銷與 INT8 量化誤差。"
    )

    add_h2(doc, "2.3 軟體模組架構")
    add_styled_table(
        doc,
        ["核心模組檔案", "主要功能說明"],
        [
            ["collector.py / cameras.json", "macOS launchd 24 小時定時擷取程式，支援 tw.live 與 worldcam.live 動態串流解析、去重複與雙指標深夜全黑過濾"],
            ["roi_tool/ (server.py, index.html)", "零相依本機網頁版 ROI 標定工具，內建 2D 透視投影整排自動切格與日／夜基準圖切換對位"],
            ["dataset_builder.py / label_tool/", "跨時段去重抽樣、時間區塊切分、YOLOv7@1280 教師自動預標與快速審核工具（含同場地一鍵清除固定誤判）"],
            ["parking_detector.py", "整合 YOLOv7-tiny 推論、跨類別 NMS、車底接地框精確多邊形裁切、1 車→最佳 1 格指派與 TemporalSmoother"],
            ["kneo_pi_deploy/ (export / ktc / live_demo)", "純 4D Kneron ONNX 匯出、Docker ktc INT8 編譯、KL730 板端推論核心與多場地即時直播網頁看板（完整程式碼：https://github.com/moderjou518/ncu-iot-kneo-pi-parking-ai）"],
        ],
        col_widths_cm=[5.6, 11.0],
    )

    # --- SECTION 3 ---
    add_h1(doc, "三、實作過程")
    add_h2(doc, "3.1 步驟一：候選場地篩選與 24 小時自動化收圖")
    add_body(
        doc,
        "團隊先針對 10 餘處公開監視器站點逐一擷取實景評估畫質、俯視角度、遮擋與夜間照明，淘汰低平視角（郡山城）、360p 且具大面積馬賽克（輕井澤北口西側）、樹冠遮擋嚴重之低解析高公局 CCTV（國3 東山、國1 西螺）及廣場非停車場（Wolbrom），並於首日實測中識別出舊輕井澤為 PTZ 巡航旋轉鏡頭後予以停用（保留 262 張作多角度訓練素材）。最終保留 3 座固定高俯視場地透過 macOS launchd 每 10 分鐘持續收圖，已穩定連續運作 4 天（2026/12/13～12/16）零故障累計達 1,746 張原圖（信州松本 538、草津天狗山 414、Lublin 532、舊輕井澤 262），按「停車場/<停車場名稱>/<日期>/<時間戳記>.jpg」自動歸檔。"
    )
    add_callout(
        doc,
        "台灣公開停車場實地評估與跨場域落地說明",
        "團隊前期亦實際收集台灣國3 東山服務區（7,708 張，480×270）、國1 西螺服務區（352×240）與陽明山冷水坑停車場（1,459 張，1920×1080）之實景資料進行評估；惟實測發現台灣公開高公局 CCTV 多為 240p～270p 且樹冠遮擋嚴重，陽明山冷水坑 1080p 鏡頭則對準出入口收費柵欄而非俯視車格。為嚴謹驗證演算法，本專題改採日本與波蘭之高俯視 1080p/2K 公開停車場作為基準；同時因系統採用「單類別車輛偵測 ＋ 地上 ROI 幾何判定」解耦設計，未來落地台灣任何平面停車場僅需架設高俯視鏡頭，無須重新訓練模型、只需重標 ROI 即可直接套用部署。"
    )

    add_h2(doc, "3.2 步驟二：2D 透視投影 ROI 車格標定")
    add_body(
        doc,
        "針對松本機場等上百格斜角透視停車場，團隊開發本機網頁標定工具（roi_tool），利用 2D 單應性透視變換（Homography）將使用者點選之整排 4 個外角依輸入格數自動等距投影切分，符合真實近大遠小透視比例，同時保存像素座標與 [0,1] 正規化座標。最終完成信州松本機場 103 格、草津天狗山 14 格與波蘭 Lublin 5 格（共 122 格）之 ROI 定義。"
    )

    add_h2(doc, "3.3 步驟三：半自動資料集建置與 YOLOv7-tiny 微調訓練")
    add_bullet(doc, "分層抽樣與防資料洩漏切分：", "自 1,384 張實景跨場地與日夜抽樣 200 張（松本 75、天狗山 55、Lublin 40、舊輕井澤 30），以時間區塊切分 160 張訓練集與 40 張獨立驗證集，避免相鄰幀落入兩邊造成虛高指標。")
    add_bullet(doc, "強教師預標＋紅外線人工補標：", "以完整版 yolov7.pt 在 1280×1280 高解析度自動預標出 3,095 個車輛框，再針對預標漏抓的 30 張松本機場深夜紅外線畫面完成人工補標，總計 3,186 個合法車輛框。")
    add_bullet(doc, "遷移學習訓練成效：", "從 yolov7-tiny.pt 遷移 330/344 層權重，於 Apple Silicon MPS GPU 以 640×640、batch=16、lr0=0.005、hsv_v=0.45 訓練 80 epochs（僅耗時 8 分 15 秒），產出 12.3 MB 專屬權重 best.pt，驗證集達 mAP@0.5 = 0.785。")
    add_figure(doc, figs["train_curves"], "圖 3-1：YOLOv7-tiny 單類別（vehicle）80 epochs 微調訓練損失與驗證集 Precision / Recall / mAP 收斂曲線", max_width_in=5.5, max_height_in=2.65)

    add_h2(doc, "3.4 步驟四：Kneron KL730 模型量化編譯與 KNEO Pi 實機部署")
    add_body(
        doc,
        "由於 Kneron KL730 NPU 要求純 4D 卷積特徵圖輸出而不支援圖內 5D Reshape / Sigmoid / NMS 節點，團隊撰寫 export_kneron_onnx.py 折疊 Conv+BN 與 IDetect 內隱參數後，匯出靜態輸入 [1, 3, 640, 640]、輸出 3 層 [1, 18, 80/40/20] 之 Opset 12 ONNX（22.94 MB），全圖僅含 Conv (58)、MaxPool (6)、Concat (14)、Resize (2) 四類純 NPU 支援算子，與 PyTorch 最大數值誤差僅 2.3×10⁻⁵。"
    )
    add_body(
        doc,
        "接著團隊抽取 50 張跨場地・跨日夜／紅外線／雨霧／雪景量化校正圖，於官方 kneron/toolchain:v0.33.1 Docker 內透過 compile_nef_ktc.py 僅耗時 38 秒完成 INT8 量化與編譯，產出 models_730.nef（6.75 MB，較 FP32 ONNX 壓縮 3.4 倍），編譯器確認全部 276 / 276 個節點 100% 於 KL730 NPU 執行（0 個 CPU 回退節點）。最後將零 PyTorch 相依之 kneo_pi_inference.py 部署至 KNEO Pi（kneronplus 3.1.2 + 韌體 2.0.0.608），並將輸入升級為硬體 ISP image 模式（RGBA8888 + KP_NORMALIZE_YOLO）搭配 Logit 預篩選與 ROI AABB 快速排除，成功於板端達成 13.95 FPS 端到端即時辨識。"
    )

    add_h2(doc, "3.5 關鍵程式與車位空滿判定邏輯")
    add_body(
        doc,
        "高俯視斜角攝影機中，高車身車輛的車頂會向上突出並覆蓋後方空車格。本專題在 parking_detector.py 與 kneo_pi_inference.py 中實作以下四重幾何保護機制（完整原始碼已開源於 GitHub：https://github.com/moderjou518/ncu-iot-kneo-pi-parking-ai，純 Python/NumPy，單幀後處理僅 0.58 ms）："
    )
    add_code_block(doc, [
        "# 車底 45% 接地框 + 車底中心錨點 + 雙向重疊比例 + 1車→最佳1格指派",
        "gx1, gy1, gx2, gy2 = x1, y1 + 0.55 * (y2 - y1), x2, y2",
        "ax, ay = 0.5 * (x1 + x2), y1 + 0.78 * (y2 - y1)",
        "inter_area = polygon_area(clip_polygon_to_rect(roi_poly, gx1, gy1, gx2, gy2))",
        "ov_roi, ov_veh = inter_area / roi_area, inter_area / ground_box_area",
        "matched = (anchor_in and ov_roi >= 0.15) or (ov_roi >= 0.30 and ov_veh >= 0.35)",
        "# 依分數排序，優先將每台車唯一指派至最佳 1 格，再經 TemporalSmoother(K=2) 濾除單幀閃爍",
    ])

    # --- SECTION 4 ---
    add_h1(doc, "四、成果與測試", page_break=True)
    add_h2(doc, "4.1 Demo 展示影片與實際執行截圖")
    add_callout(
        doc,
        "Demo 影片線上連結（已公開檢視）",
        f"{DEMO_URL} （64 秒高清實景縮時，完整展示松本機場 103 格、草津天狗山 14 格雨霧夜與波蘭 Lublin 雪景即時辨識看板）",
        fill_hex="ECFDF5", border_hex="16A34A", title_rgb=(22, 101, 52)
    )
    add_figure(doc, figs["poster_matsumoto"], "圖 4-1：信州松本機場第二停車場（103 格 ROI）即時辨識儀表板實景（空位 85 / 已停 18，推論 23 ms / 43 FPS）", max_width_in=6.3)
    add_figure(doc, figs["poster_tenguyama"], "圖 4-2：草津天狗山（14 格 ROI）高車頂遮擋驗證——S004 廂型車車頂跨過 S011，系統仍靠車底錨點正確維持 S011 空位", max_width_in=6.3)
    add_figure(doc, figs["poster_lublin"], "圖 4-3：波蘭 Lublin 賣場停車場（5 格 ROI，2K 雪景夜間強光反光）全數精準判為滿位（5/5）", max_width_in=6.3)

    add_h2(doc, "4.2 獨立驗證集量化測試結果（1,739 個車格實例）")
    add_body(
        doc,
        "以未參與訓練之獨立時間區塊驗證集（3 座固定機位共 34 張圖、合計 1,739 個車格實例，輸入 640×640，conf=0.30）進行車位層級空／滿位判定評測，微調前後對比如表 4-1、表 4-2 與圖 4-4 所示："
    )
    add_styled_table(
        doc,
        ["評估指標（1,739 獨立車格）", "預訓練 tiny (FP32)", "微調 best.pt (FP32)", "KNEO Pi KL730 (INT8)", "INT8 vs FP32"],
        [
            ["車位空滿準確率 (Accuracy)", "93.67%", "**95.23%**", "**95.00%**", "**-0.23%**"],
            ["佔用偵測召回率 (Recall)", "52.26%", "**84.42%**", "**84.92%**", "**+0.50%**"],
            ["佔用偵測精確率 (Precision)", "87.39%", "76.36%", "74.78%", "-1.58%"],
            ["車位判定 F1-Score", "65.41%", "**80.19%**", "**79.53%**", "**-0.66%**"],
            ["模型檔案大小", "12.7 MB", "12.3 MB (ONNX 22.9MB)", "**6.75 MB (.nef)**", "**壓縮 3.4×**"],
        ],
        col_widths_cm=[4.8, 2.8, 3.3, 3.2, 2.5],
    )
    add_styled_table(
        doc,
        ["測試場地與天候情境", "車格數", "微調前 Acc / Recall", "微調後 Acc / Recall", "實測重點觀察"],
        [
            ["信州松本機場（白天）", "927 格", "89.4% / 39.1%", "**92.1% / 79.0%**", "遠排小白車漏抓大幅減少，Recall 翻倍"],
            ["信州松本機場（夜間紅外線）", "618 格", "98.7% / 30.0%", "**98.5% / 90.0%**", "紅外線夜視召回率由 30% 躍升至 90%"],
            ["草津天狗山（白天＋雨霧夜）", "154 格", "100.0% / 100.0%", "**100.0% / 100.0%**", "14 格全命中，微調後消除水窪反光誤判"],
            ["Lublin 賣場（白天雪景）", "25 格", "100.0% / 100.0%", "**96.0% / 95.5%**", "抗晴天強烈斜射長陰影與車頂積雪"],
            ["Lublin 賣場（夜間雪景）", "15 格", "73.3% / 71.4%", "**100.0% / 100.0%**", "夜間反光低光下達到 100% 準確"],
        ],
        col_widths_cm=[3.9, 1.7, 3.1, 3.1, 4.8],
    )
    add_figure(doc, figs["acc_chart"], "圖 4-4：獨立驗證集（1,739 個車格）微調前後之整體指標與各困難情境提升幅度長條圖", max_width_in=6.35)
    add_figure(doc, figs["cmp_ir"], "圖 4-5：信州松本機場深夜紅外線畫面微調前後對比（由 0 台全盲躍升至精準偵測 4 台車）", max_width_in=6.35)
    add_figure(doc, figs["cmp_rain"], "圖 4-6：草津天狗山雨霧夜濕地反光微調前後對比（消除水窪誤判，達成 14/14 滿分）", max_width_in=6.35)

    add_h2(doc, "4.3 KNEO Pi（KL730）實機推論效能與 ARM 端優化實測")
    add_styled_table(
        doc,
        ["執行平台與推論模式", "模型 / 精度", "純模型 / NPU 延遲", "端到端總延遲", "吞吐量 (FPS)"],
        [
            ["Apple Silicon Mac (CPU)", "PyTorch FP32 (best.pt)", "24.2 ms", "25.0 ms", "40.0 FPS"],
            ["KNEO Pi KL730 (初版 data 模式)", "NEF INT8 (6.75 MB)", "**28.62 ms (35.0 FPS)**", "194.25 ms", "5.15 FPS"],
            ["KNEO Pi KL730 (優化 ISP 模式)", "**NEF INT8 (6.75 MB)**", "**30.47 ms (32.8 FPS)**", "**71.68 ms**", "**13.95 FPS (2.7×↑)**"],
        ],
        col_widths_cm=[4.8, 3.2, 3.2, 2.6, 2.8],
    )
    add_body(
        doc,
        "優化後 KNEO Pi 單幀分段耗時為：OpenCV Letterbox 前處理 8.04 ms、RGBA8888 轉檔 4.69 ms、KL730 NPU 推論 30.47 ms、純 NumPy 解碼＋103 格 ROI 判定 28.48 ms，合計 71.68 ms（13.95 FPS），遠高於停車場監控所需之 1～2 FPS 即時門檻；同時 INT8 量化在 1,739 個獨立車格實測達 95.00% 準確率與 84.92% 召回率，近乎零掉點。"
    )
    add_figure(doc, figs["kneo_latency"], "圖 4-7：KNEO Pi（KL730）板端分段延遲瓶頸剖析與 2.7× 加速成果（左）及 FP32 vs INT8 量化無損驗證（右）", max_width_in=6.4)

    add_h2(doc, "4.4 跨日未見資料（12/16）實機泛化與 68 小時車位趨勢分析")
    add_body(
        doc,
        "為驗證模型於訓練集截止日期（12/15）之後的跨日泛化能力，團隊於 2026/12/16 針對當日新收集之 347 張未見影像（包含草津天狗山「雨後濕滑反光地面＋大量進場車輛與行人」新天候）直接於 KNEO Pi KL730 實機進行推論驗證（圖 4-8），並整合 12/14～12/16 連續 68 小時共 1,111 幀影像自動產出三地車位佔用率時序趨勢（圖 4-9）。實測顯示 12/16 草津天狗山即使休旅車車頂遮蔽後方空格仍達 14/14（100%）精準判定，且三座停車場均呈現清晰之日夜尖離峰營運曲線。"
    )
    add_figure(doc, figs["kneo_unseen"], "圖 4-8：KNEO Pi（KL730 NPU INT8）於 2026/12/16 跨日未見新影像之實機推論截圖（松本 103 格與天狗山雨後濕地防遮擋）", max_width_in=6.4)
    add_figure(doc, figs["occ_72h"], "圖 4-9：三大跨國停車場連續 68 小時（12/14～12/16，共 1,111 幀）車位佔用率自動追蹤趨勢圖（黃色區段為 12/16 跨日未見測試）", max_width_in=6.4)

    # --- SECTION 5 ---
    add_h1(doc, "五、遇到的困難與解法")
    add_bullet(doc, "困難一：PTZ 巡航旋轉鏡頭與深夜無照明全黑畫面污染資料集。", "首日收圖抽查發現舊輕井澤為定時轉動縮放之 PTZ 鏡頭（不適用固定 ROI），且草津天狗山 21:00 JST 熄燈後全黑但頂部留有白色標題條，易騙過整張平均亮度檢測。解法：立即停用 PTZ 排程並保留其 262 張作多角度訓練素材；設計忽略頂部 15% 區域的雙指標亮度濾波器（body_mean < 35 且 body_p95 < 45），成功濾除 124 張無效黑畫面同時完整保留松本機場紅外線夜視圖。")
    add_bullet(doc, "困難二：高俯視窄車格「一車點亮兩格」與行駛貨車擦邊誤判。", "初版逐格算 2D 框重疊時，松本機場黑車同時點亮 S029 與 S030，天狗山經過之載樹貨車擦過 S001 邊角誤觸，且標準 NMS 導致同車重複輸出 car 與 bus 框。解法：啟用跨類別 NMS，並升級為車底 45% 接地框＋錨點＋雙向重疊比例＋「1 車→最佳 1 格」唯一指派，搭配 TemporalSmoother 時序平滑，實測將上述誤判全數歸零。")
    add_bullet(doc, "困難三：預訓練 YOLOv7-tiny 在遠排小車與黑白紅外線嚴重漏抓。", "預訓練 tiny 於松本機場白天 Recall 僅 39.1%，深夜紅外線更一度偵測為 0，雨霧夜亦誤框水窪反光。解法：改以強教師模型 yolov7.pt@1280 半自動預標 200 張，並人工重點補標 30 張深夜紅外線，再進行單類別遷移學習微調 80 epochs，成功將松本白天 Recall 升至 79.0%、紅外線夜視 Recall 升至 90.0%，水窪誤判完全消除。")
    add_bullet(doc, "困難四：舊版 YOLOv7 於現代 PyTorch 2.15 / NumPy 2.4 與 Apple Silicon MPS 之相容性排錯。", "官方 2022 程式碼於新環境觸發 weights_only=True 載入限制、loss.py 浮點轉整數 clamp 錯誤、np.int/np.trapz 移除與 MPS 不支援 float64 等問題。解法：逐一修補訓練與推論管線並啟用原生 MPS GPU 支援，使 80 epochs 訓練僅需 8 分 15 秒完成；另匯出 ONNX 時透過自訂 Wrapper 移除 5D 後處理節點，確保 100% 通過 Kneron NPU 算子規範。")
    add_bullet(doc, "困難五：KNEO Pi（ARM Cortex-A55）實機「NPU 很快、CPU 拖慢」瓶頸與韌體重載錯誤。", "實機部署初期純 KL730 NPU 僅需 28.6 ms（35 FPS），但端到端卻達 194.3 ms（5.15 FPS），剖析後發現 1.1 GHz ARM CPU 在手動浮點輸入封包耗去 65.9 ms、全 25,200 網格 sigmoid 耗去 94.4 ms，且重複載入模型會觸發 KP_ERROR_USB_BOOT_LOAD_SECOND_MODEL_40。解法：啟動時自動重載 kp_firmware.tar 重置插槽；改採 KL730 硬體 ISP image 模式（RGBA8888 + KP_NORMALIZE_YOLO）將輸入封包降至 4.7 ms（14× 加速），並加入單調 Logit 空間預篩選、零轉置張量索引與 ROI AABB 快速排除，成功將端到端速度由 5.15 FPS 提升至 13.95 FPS（2.7× 加速）且準確率 100% 維持 95.00%。")

    # --- SECTION 6 ---
    add_h1(doc, "六、結論與未來改進")
    add_h2(doc, "6.1 結論")
    add_body(
        doc,
        "本專題完整實作了從 4 天 24 小時多場地資料收集（1,746 張）、2D 透視切格 ROI 標定、半自動預標微調，到 Kneron Toolchain INT8 量化編譯（6.75 MB .nef，100% NPU 執行）與 KNEO Pi KL730 實機部署優化之端到端 AI 停車位辨識系統。在未參與訓練之 1,739 個獨立車格實測中，KNEO Pi KL730 實機達成 95.00% 整體車位準確率、84.92% 召回率與 79.53% F1-Score（與電腦 FP32 僅差 0.23%），並以純 NPU 32.82 FPS、端到端 13.95 FPS 即時運行，同時於 12/16 跨日未見天候與 68 小時跨國營運趨勢分析中展現高度實務落地潛力。"
    )
    add_h2(doc, "6.2 目前系統限制")
    add_bullet(doc, "低斜角物理遮擋：", "攝影機架設高度不足時（如 Lublin 場地），車道臨停大型車輛仍可能完全遮蔽後方車格。")
    add_bullet(doc, "無照明極黑環境：", "如草津天狗山深夜熄燈後缺乏可見光與紅外線補光，純視覺無法辨識。")
    add_bullet(doc, "極少數靜態背景物誤框：", "如松本機場右上角藍色帆布工程箱於首輪預標未清除，雖不在 ROI 內不影響空位數，仍可透過第二輪負樣本訓練消除。")

    add_h2(doc, "6.3 未來改進方向")
    add_bullet(doc, "KNEO Pi 多路攝影機分時排程與燒機功耗評估：", "善用 KL730 13.95 FPS 算力餘裕，單台 KNEO Pi 可分時輪詢 4～8 支停車場鏡頭並持續監測長時間運作溫度與功耗。")
    add_bullet(doc, "第二輪困難負樣本微調：", "持續收集週末滿場與豪雨暴雪資料，搭配審核工具一鍵清除固定誤判框，進一步將 Precision 由 74.8% 拉升至 90% 以上。")
    add_bullet(doc, "串接即時空位看板與推播服務：", "由 KNEO Pi 定時透過 MQTT / REST API 回傳空位 JSON 至雲端 Web 看板或 LINE Bot。")

    # --- SECTION 7 ---
    add_h1(doc, "七、組員分工表")
    add_styled_table(
        doc,
        ["組員姓名", "學號", "主要負責項目", "貢獻比例"],
        [
            ["[待填]", "[待填]", "候選停車場評估、macOS 24H 自動收圖排程與全黑濾波管線", "[待填]%"],
            ["[待填]", "[待填]", "網頁版 ROI 透視切格工具開發與多場地 122 格車位標定", "[待填]%"],
            ["[待填]", "[待填]", "資料集抽樣預標、30 張深夜紅外線補標與 YOLOv7-tiny 微調訓練", "[待填]%"],
            ["[待填]", "[待填]", "ROI 幾何邏輯優化、KNEO Pi ONNX/NEF 實機測試、Demo 影片與報告撰寫", "[待填]%"],
        ],
        col_widths_cm=[2.5, 2.5, 9.6, 2.0],
    )

    # --- SECTION 8 ---
    add_h1(doc, "八、參考資料")
    refs = [
        "[1] C.-Y. Wang, A. Bochkovskiy, and H.-Y. M. Liao, \"YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors,\" in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2023, pp. 7464–7475. https://arxiv.org/abs/2207.02696",
        "[2] WongKinYiu / YOLOv7 Official Repository (GitHub): https://github.com/WongKinYiu/yolov7",
        "[3] T.-Y. Lin et al., \"Microsoft COCO: Common Objects in Context,\" in Proc. ECCV, 2014. https://cocodataset.org/",
        "[4] Kneron Developer Center — Kneron PLUS SDK & Kneron Toolchain Documentation (KNEO Pi / NEF Conversion): https://doc.kneron.com/",
        "[5] 公開即時影像來源平台：即時影像監視器 tw.live (https://tw.live/)、WorldCam Live (https://worldcam.live/)",
        "[6] 開源軟體工具：PyTorch (https://pytorch.org/)、OpenCV (https://opencv.org/)、FFmpeg (https://ffmpeg.org/)、yt-dlp (https://github.com/yt-dlp/yt-dlp)",
        "[7] 本專題完整程式碼與 KNEO Pi 部署倉庫（GitHub）：https://github.com/moderjou518/ncu-iot-kneo-pi-parking-ai",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.4)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.18
        set_run_font(p.add_run(ref), size_pt=9.5, color_rgb=(30, 41, 59))

    doc.save(str(OUT_DOCX))
    print(f"✅ Rebuilt standard python-docx report: {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    build_report()
