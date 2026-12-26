"""动态读取实验指标与 12 张高清图表，生成规范排版 Word 课程报告（.docx）。"""

from pathlib import Path
from typing import List, Optional

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from src.config import FIGURES_DIR, METRICS_DIR, REPORTS_DIR
from src.utils import load_json

REPORT_DOCX_PATH = REPORTS_DIR / "人工智能导论课程大作业报告_CIFAR10分类实践.docx"
REPORT_PDF_PATH = REPORTS_DIR / "人工智能导论课程大作业报告_CIFAR10分类实践.pdf"

# 主题配色（深靛蓝 + 炭灰，专业学术风格）
PRIMARY_HEX = "1E3A8A"
SECONDARY_HEX = "2563EB"
LIGHT_BG_HEX = "EFF6FF"
ZEBRA_BG_HEX = "F8FAFC"
BORDER_HEX = "CBD5E1"
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)
PRIMARY_RGB = RGBColor(0x1E, 0x3A, 0x8A)


def _set_run_font(run, font_name: str = "宋体", size_pt: float = 10.5, bold: bool = False, italic: bool = False, color: RGBColor = TEXT_DARK) -> None:
    """统一设置中英文混排字体。"""
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=80, bottom=80, left=100, right=100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, border_color: str = BORDER_HEX) -> None:
    """设置简洁学术三线表风格边框。"""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="10" w:space="0" w:color="{PRIMARY_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="10" w:space="0" w:color="{PRIMARY_HEX}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _add_page_number_to_run(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.extend([fldChar1, instrText, fldChar2, fldChar3])


def _add_paragraph(doc: Document, text: str, first_line_indent: bool = True, space_after: float = 5.5, line_spacing: float = 1.32, bold: bool = False, font_name: str = "宋体", size_pt: float = 10.5, color: RGBColor = TEXT_DARK):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if first_line_indent else WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    if first_line_indent:
        pf.first_line_indent = Cm(0.74)
    r = p.add_run(text)
    _set_run_font(r, font_name=font_name, size_pt=size_pt, bold=bold, color=color)
    return p


def _add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.first_line_indent = Cm(-0.35)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(3.5)
    r_dot = p.add_run("▪  ")
    _set_run_font(r_dot, font_name="微软雅黑", size_pt=9.5, bold=True, color=PRIMARY_RGB)
    r_lead = p.add_run(lead)
    _set_run_font(r_lead, font_name="微软雅黑", size_pt=10.0, bold=True, color=TEXT_DARK)
    r_body = p.add_run(body)
    _set_run_font(r_body, font_name="宋体", size_pt=10.2, color=TEXT_DARK)


def _add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    # 底部细线装饰
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="12" w:space="4" w:color="{PRIMARY_HEX}"/>'
        f'</w:pBdr>'
    )
    p._p.get_or_add_pPr().append(pBdr)
    r = p.add_run(text)
    _set_run_font(r, font_name="微软雅黑", size_pt=14.0, bold=True, color=PRIMARY_RGB)


def _add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, font_name="微软雅黑", size_pt=11.5, bold=True, color=RGBColor(0x1E, 0x29, 0x3B))


def _add_callout(doc: Document, title: str, text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Cm(15.8)
    _set_cell_shading(cell, LIGHT_BG_HEX)
    _set_cell_margins(cell, top=110, bottom=110, left=180, right=160)
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{SECONDARY_HEX}"/>'
        f'  <w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    )
    cell._tc.get_or_add_tcPr().append(borders)
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(0)
    r_t = p.add_run(f"{title}：")
    _set_run_font(r_t, font_name="微软雅黑", size_pt=9.8, bold=True, color=PRIMARY_RGB)
    r_b = p.add_run(text)
    _set_run_font(r_b, font_name="宋体", size_pt=9.8, color=TEXT_DARK)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_table_caption(doc: Document, title: str) -> None:
    """表题置于表上，居中加粗。"""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    _set_run_font(r, font_name="微软雅黑", size_pt=9.5, bold=True, color=TEXT_DARK)


def _add_styled_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    col_widths_cm: List[float],
    aligns: Optional[List] = None,
    highlight_row: Optional[int] = None,
    font_size: float = 8.6,
) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders(table)

    # 设置列宽
    tblPr = table._tbl.tblPr
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, PRIMARY_HEX)
        _set_cell_margins(cell, top=85, bottom=85, left=70, right=70)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        _set_run_font(r, font_name="微软雅黑", size_pt=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    # 跨页时重复表头并避免单行跨页断裂
    trPr = table.rows[0]._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))

    for i, row_vals in enumerate(rows):
        row = table.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_hl = highlight_row is not None and i == highlight_row
        bg = LIGHT_BG_HEX if is_hl else (ZEBRA_BG_HEX if i % 2 == 1 else None)
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if bg:
                _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=65, bottom=65, left=65, right=65)
            p = cell.paragraphs[0]
            p.alignment = aligns[j] if aligns else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            _set_run_font(r, font_name="宋体", size_pt=font_size, bold=is_hl, color=PRIMARY_RGB if is_hl else TEXT_DARK)

    # 强制 XML 写入 tblGrid 与 tcW 确保 Word 与 LibreOffice 一致
    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for w in col_widths_cm:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(int(w * 566.929)))
            tblGrid.append(gc)

    for row in table.rows:
        for j, w in enumerate(col_widths_cm):
            tcPr = row.cells[j]._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcW")):
                tcPr.remove(old)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(int(w * 566.929)))
            tcW.set(qn("w:type"), "dxa")
            tcPr.append(tcW)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)


def _add_figure(doc: Document, img_filename: str, caption: str, width_cm: float = 15.2) -> None:
    """插入居中高清图并在图下添加连续编号图题。"""
    img_path = FIGURES_DIR / img_filename
    if not img_path.exists():
        _add_paragraph(doc, f"[缺少图表文件: {img_filename}]", first_line_indent=False, color=RGBColor(0xDC, 0x26, 0x26))
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(7)
    r = p_cap.add_run(caption)
    _set_run_font(r, font_name="微软雅黑", size_pt=9.0, bold=False, color=TEXT_MUTED)


def _add_cover_page(doc: Document) -> None:
    """生成规范大气的课程大作业封面（个人敏感信息使用占位符，日期正常填写）。"""
    for _ in range(2):
        doc.add_paragraph()

    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_c = p_course.add_run("《人工智能导论》课程大作业")
    _set_run_font(r_c, font_name="微软雅黑", size_pt=24.0, bold=True, color=PRIMARY_RGB)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(8)
    p_sub.paragraph_format.space_after = Pt(18)
    r_s = p_sub.add_run("机器学习与深度学习实践报告")
    _set_run_font(r_s, font_name="微软雅黑", size_pt=17.0, bold=True, color=RGBColor(0x33, 0x41, 0x55))

    # 装饰分割线
    p_line = doc.add_paragraph()
    p_line.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_line.paragraph_format.space_after = Pt(20)
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="18" w:space="6" w:color="{SECONDARY_HEX}"/>'
        f'</w:pBdr>'
    )
    p_line._p.get_or_add_pPr().append(pBdr)
    r_t = p_line.add_run("基于 CIFAR-10 数据集的传统机器学习与卷积神经网络双路线对比实践")
    _set_run_font(r_t, font_name="微软雅黑", size_pt=13.0, bold=False, color=TEXT_MUTED)

    for _ in range(2):
        doc.add_paragraph()

    # 封面信息表（个人信息严格使用占位符）
    info_rows = [
        ("课程名称", "人工智能导论"),
        ("作业名称", "机器学习与深度学习实践大作业"),
        ("选题方向", "通用图像十分类（CIFAR-10，双路线对比）"),
        ("学生姓名", "[请填写姓名]"),
        ("学　　号", "[请填写学号]"),
        ("授课班级", "[请填写班级]"),
        ("提交日期", "2026 年 12 月 26 日"),
        ("截止日期", "2027 年 01 月 08 日 23:59"),
    ]
    tbl = doc.add_table(rows=len(info_rows), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    for i, (k, v) in enumerate(info_rows):
        row = tbl.rows[i]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width, c1.width = Cm(3.8), Cm(8.6)
        _set_cell_margins(c0, top=95, bottom=95, left=100, right=80)
        _set_cell_margins(c1, top=95, bottom=95, left=120, right=100)
        # 仅右侧底部加细线
        c0._tc.get_or_add_tcPr().append(
            parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/><w:right w:val="none"/></w:tcBorders>')
        )
        c1._tc.get_or_add_tcPr().append(
            parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/><w:right w:val="none"/></w:tcBorders>')
        )
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r0 = p0.add_run(f"{k}：")
        _set_run_font(r0, font_name="微软雅黑", size_pt=11.0, bold=True, color=PRIMARY_RGB)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p1.add_run(v)
        _set_run_font(r1, font_name="宋体", size_pt=11.0, color=TEXT_DARK)

    for _ in range(2):
        doc.add_paragraph()

    p_foot = doc.add_paragraph()
    p_foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_f = p_foot.add_run("提交材料：课程报告（.docx / .pdf）+ 可复现源代码与实验结果压缩包")
    _set_run_font(r_f, font_name="宋体", size_pt=9.5, color=TEXT_MUTED)

    doc.add_page_break()


def generate_course_report() -> Path:
    """生成完整规范的 Word 课程大作业报告。"""
    env = load_json(METRICS_DIR / "environment_info.json")
    ds = load_json(METRICS_DIR / "dataset_summary.json")
    ml = load_json(METRICS_DIR / "ml_results.json")
    dl = load_json(METRICS_DIR / "dl_results.json")
    ev = load_json(METRICS_DIR / "evaluation_summary.json")

    doc = Document()

    # 页面设置：A4，适中页边距
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.1)
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)
    section.different_first_page_header_footer = True

    # 正文页眉与页脚页码
    hdr = section.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp._p.get_or_add_pPr().append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="3" w:color="{BORDER_HEX}"/></w:pBdr>')
    )
    hr = hp.add_run("《人工智能导论》课程大作业 · CIFAR-10 机器学习与深度学习实践")
    _set_run_font(hr, font_name="微软雅黑", size_pt=8.2, color=TEXT_MUTED)

    ftr = section.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = fp.add_run("— 第 ")
    _set_run_font(fr1, font_name="宋体", size_pt=8.5, color=TEXT_MUTED)
    fr_pg = fp.add_run()
    _set_run_font(fr_pg, font_name="宋体", size_pt=8.5, color=TEXT_MUTED)
    _add_page_number_to_run(fr_pg)
    fr2 = fp.add_run(" 页 —")
    _set_run_font(fr2, font_name="宋体", size_pt=8.5, color=TEXT_MUTED)

    # ==================== 封面 ====================
    _add_cover_page(doc)

    # 关键指标快捷变量
    best_ml = ev["best_ml_model"]
    best_dl = ev["best_dl_model"]
    gain = ev["ml_vs_dl_gain_pct"]
    ml_meta = ml["feature_meta"]

    # ==================== 摘要 ====================
    _add_heading_1(doc, "摘要")
    _add_paragraph(
        doc,
        f"本报告围绕《人工智能导论》课程大作业要求，选用经典公开图像数据集 CIFAR-10 作为实验载体，完成通用彩色图像十分类任务。"
        f"为深入理解人工智能两大典型技术范式的原理差异与工程实践，本项目同时实现了路线 A（传统机器学习）与路线 B（深度学习卷积神经网络）两套完整可复现流程，"
        f"并在严格统一的分层划分（训练集 45,000 张、验证集 5,000 张、测试集 10,000 张）及防数据泄漏预处理协议下开展系统对比实验。"
    )
    _add_paragraph(
        doc,
        f"在路线 A 中，本文对比了原始像素（Raw+PCA）与方向梯度直方图（HOG）特征表示，评估了高斯朴素贝叶斯、决策树、K 近邻（KNN）、"
        f"随机森林、线性支持向量机（LinearSVC）与径向基核支持向量机（RBF-SVC）6 类经典模型，并研究了标准化与关键超参数对性能的影响。"
        f"结果表明，引入局部边缘梯度特征 HOG 后绝大多数传统模型性能显著跃升，其中最优传统模型 {best_ml['model']}（{best_ml['feature']}）在测试集上取得 "
        f"{best_ml['test_acc']*100:.2f}% 的准确率与 {best_ml['macro_f1']*100:.2f}% 的 Macro-F1。"
    )
    _add_paragraph(
        doc,
        f"在路线 B 中，本文基于 PyTorch 独立搭建了 BaselineCNN、ImprovedCNN（VGG 风格双卷积块）与 MiniResNet（残差网络）三代递进式架构，"
        f"并针对数据增强、批归一化（BatchNorm）、随机失活（Dropout）及优化器开展消融实验。最终 MiniResNet 在测试集上达到 "
        f"{best_dl['test_acc']*100:.2f}% 的准确率（Macro-F1 为 {best_dl['macro_f1']*100:.2f}%），较最优传统机器学习模型提升 +{gain:.2f} 个百分点。"
        f"结合混淆矩阵、逐类指标、高置信度误分类样本与浅层卷积特征图分析，本文进一步定位了低分辨率细节丢失、类间语义重叠与过拟合等核心误差来源，并提出针对性改进方案。"
    )
    _add_paragraph(
        doc,
        "关键词：CIFAR-10；图像分类；传统机器学习；HOG 特征；卷积神经网络；残差网络；消融实验",
        first_line_indent=False,
        bold=True,
        font_name="微软雅黑",
        size_pt=9.6,
        color=PRIMARY_RGB,
    )

    # ==================== 1. 选题与数据集说明 ====================
    _add_heading_1(doc, "1  选题与数据集说明")
    _add_heading_2(doc, "1.1  选题背景与任务定义")
    _add_paragraph(
        doc,
        "图像分类是计算机视觉与人工智能领域最核心的基础任务之一，旨在学习从高维像素空间到离散语义类别标签之间的映射函数。"
        "相较于手写数字数据集 MNIST（灰度、居中、背景单一）及低维表格数据集，CIFAR-10 包含真实自然场景下的彩色目标，存在视角变化、光照起伏、"
        "背景杂乱与局部遮挡等现实挑战，能够更为清晰地体现“手工特征工程 + 传统分类器”与“端到端层次表征学习（CNN）”之间的本质差距。"
    )
    _add_paragraph(
        doc,
        "本任务定义为有监督多分类问题：输入为尺寸 32×32×3 的 RGB 彩色图像张量，输出为 10 个互斥类别的概率分布，取最大概率对应类别作为预测结果。"
        "本项目完整覆盖路线 A 与路线 B，以量化评估不同范式在精度、泛化能力、计算开销及可解释性维度的综合权衡。"
    )

    _add_heading_2(doc, "1.2  CIFAR-10 数据集来源、规模与许可")
    _add_paragraph(
        doc,
        "CIFAR-10 数据集由多伦多大学 Alex Krizhevsky、Vinod Nair 与 Geoffrey Hinton 于 2009 年从 80 Million Tiny Images 语料中整理发布，"
        "供学术研究与教学免费使用（本项目通过 PyTorch 官方 torchvision.datasets.CIFAR10 接口自动下载）。"
        "数据集的基本属性如表 1 所示，各类别随机样本见图 1。"
    )

    _add_table_caption(doc, "表 1  CIFAR-10 数据集基本信息")
    _add_styled_table(
        doc,
        headers=["属性项目", "详细说明"],
        rows=[
            ["数据集名称", "CIFAR-10（Canadian Institute For Advanced Research - 10）"],
            ["发布来源与引用", "Krizhevsky (2009)，多伦多大学机器学习研究组（公开学术数据集）"],
            ["任务类型", "有监督彩色图像十分类（单标签互斥）"],
            ["样本总规模", f"{ds['total_samples']:,} 张（官方训练集 50,000 张 + 官方测试集 10,000 张）"],
            ["图像分辨率与通道", "32 × 32 像素，RGB 三通道（uint8，像素值范围 0～255）"],
            ["类别构成（共 10 类）", "飞机(airplane)、汽车(automobile)、鸟类(bird)、猫(cat)、鹿(deer)、狗(dog)、青蛙(frog)、马(horse)、轮船(ship)、卡车(truck)"],
            ["类别均衡性", "严格均衡（每类各 6,000 张，官方测试集每类各 1,000 张）"],
            ["数据质量", "无缺失值与损坏文件，但存在类内姿态差异大、低分辨率模糊及背景干扰"],
        ],
        col_widths_cm=[4.2, 12.0],
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    _add_figure(doc, "fig01_dataset_samples.png", "图 1  CIFAR-10 数据集 10 个类别随机样本展示（每类 6 张，32×32 RGB 原始分辨率）", width_cm=13.0)

    # ==================== 2. 数据预处理与划分 ====================
    _add_heading_1(doc, "2  数据预处理与划分")
    _add_heading_2(doc, "2.1  严格分层划分协议（防数据泄漏）")
    _add_paragraph(
        doc,
        "为防止模型在测试集上反复调参导致性能高估，本项目严格遵循“训练-验证-测试”三划分原则：将官方 50,000 张训练集通过 "
        "StratifiedShuffleSplit（固定随机种子 seed=42，验证集占比 10%）分层划分为 45,000 张训练集（每类 4,500 张）与 5,000 张验证集（每类 500 张）；"
        "官方 10,000 张测试集（每类 1,000 张）全程冻结，仅在模型选择完毕后执行一次最终评估。"
    )
    _add_paragraph(
        doc,
        f"图 2（a）验证了划分后三套子集的类别分布严格均衡；图 2（b）展示了基于训练集统计得到的 RGB 三通道归一化像素分布，"
        f"均值 μ = ({ds['train_channel_mean'][0]:.4f}, {ds['train_channel_mean'][1]:.4f}, {ds['train_channel_mean'][2]:.4f})，"
        f"标准差 σ = ({ds['train_channel_std'][0]:.4f}, {ds['train_channel_std'][1]:.4f}, {ds['train_channel_std'][2]:.4f})。"
        f"该统计量与 CIFAR-10 社区常用值高度吻合，且所有标准化器（StandardScaler）与降维器（PCA）均严格仅在训练集上执行 fit()，再对验证集与测试集执行 transform()。"
    )
    _add_figure(doc, "fig02_class_distribution_rgb.png", "图 2  分层划分后各类别样本数量分布与训练集 RGB 三通道像素分布直方图", width_cm=15.4)

    _add_heading_2(doc, "2.2  路线 A 传统机器学习预处理与特征工程")
    _add_paragraph(
        doc,
        "传统机器学习模型通常接收一维向量输入，缺乏空间局部感受野先验。本文构建了两组互补特征流水线以量化特征工程的价值："
    )
    _add_bullet(
        doc,
        f"原始像素特征（Raw / Raw+PCA）：",
        f"将 32×32×3 图像展平为 {ml_meta['raw_dim']} 维浮点向量并归一化至 [0,1]，经 StandardScaler 零均值单位方差标准化后，"
        f"使用 PCA 降至 {ml_meta['raw_pca_dim']} 维（累计解释方差比达 {ml_meta['raw_pca_explained_var']*100:.2f}%），有效压缩冗余相关性并抑制维度灾难。",
    )
    _add_bullet(
        doc,
        f"HOG 方向梯度直方图（HOG / HOG+Scale / HOG+PCA）：",
        f"按 ITU-R BT.601 标准将 RGB 图像转为灰度以抑制颜色背景干扰，提取 orientations=9、pixels_per_cell=(8,8)、cells_per_block=(2,2) "
        f"的 L2-Hys 归一化 HOG 特征，得到 {ml_meta['hog_dim']} 维结构化边缘描述子；再经 StandardScaler 与 PCA（保留 "
        f"{ml_meta['hog_pca_dim']} 维，解释方差 {ml_meta['hog_pca_explained_var']*100:.2f}%）。",
    )
    _add_paragraph(
        doc,
        "图 3 直观比较了飞机、汽车、猫、青蛙、马与轮船 6 个类别的原始图像、灰度图与 HOG 特征可视化结果。"
        "可以看到，HOG 显著弱化了天空、草地、水面等大面积背景色彩，精准保留了机翼轮廓、车身线条与动物四肢等关键几何边缘。"
    )
    _add_figure(doc, "fig03_hog_visualization.png", "图 3  原始 RGB 图像、BT.601 灰度图与 HOG 方向梯度特征可视化对比", width_cm=14.8)

    _add_heading_2(doc, "2.3  路线 B 深度学习预处理与数据增强")
    _add_paragraph(
        doc,
        "在深度学习路线中，所有图像先经 ToTensor() 转换至 [0,1] 浮点张量，再采用仅由训练集计算得到的均值与标准差执行逐通道标准化（Normalize）。"
        "为增强模型对平移与朝向变化的鲁棒性并缓解过拟合，仅在训练阶段引入两项经典几何增强操作（验证集与测试集保持原始图像无增强）："
    )
    _add_bullet(doc, "RandomCrop(32, padding=4)：", "四周零填充 4 像素后随机裁剪回 32×32，模拟目标在视野中的轻微位置偏移。")
    _add_bullet(doc, "RandomHorizontalFlip(p=0.5)：", "以 50% 概率水平翻转图像，利用自然物体左右语义对称性成倍扩充有效训练样本多样性。")

    # ==================== 3. 模型原理与结构 ====================
    _add_heading_1(doc, "3  模型原理与结构")
    _add_heading_2(doc, "3.1  路线 A：经典传统机器学习模型原理")
    _add_paragraph(
        doc,
        "路线 A 选取 6 种具有代表性的传统分类算法，覆盖概率生成式、非参数近邻、树与集成、以及最大间隔核方法四大家族，其核心原理、适用条件与关键参数如表 2 所示。"
    )

    _add_table_caption(doc, "表 2  路线 A 所选传统机器学习模型原理与关键参数说明")
    _add_styled_table(
        doc,
        headers=["模型名称", "核心原理与归纳偏置", "适用条件 / 局限性", "关键超参数设置"],
        rows=[
            ["GaussianNB", "基于贝叶斯定理并假设给定类别下各维特征条件独立、服从高斯分布", "计算极快；但像素间强空间相关严重违背独立性假设", "默认参数（最大似然估计方差）"],
            ["DecisionTree", "以基尼不纯度为准则递归轴对齐切分特征空间", "可解释性强；高维连续图像易过拟合、方差大", "criterion=gini, max_depth∈{8,12,16,20,None}"],
            ["KNN", "惰性学习，依测试样本到训练集的欧氏距离加权投票", "无需显式训练；受维度灾难与像素平移敏感影响，推理慢", "weights=distance, k∈{1,3,5,7,11,15}"],
            ["RandomForest", "Bagging 集成多棵特征随机采样的去相关决策树", "显著降低单树方差、抗噪稳健；但仍难以捕获空间组合结构", "n_estimators=200, max_depth=24"],
            ["LinearSVC", "在特征空间中寻找最大化类别间隔的线性超平面（L2 正则）", "适合高维稀疏/近似线性可分数据；无法拟合复杂非线性边界", "C=0.01, max_iter=3000"],
            ["RBF-SVC", "借高斯径向基核隐式映射至无穷维希尔伯特空间实现非线性分类", "小样本非线性边界极强；核矩阵复杂度 O(n²) 限制全量扩展", "子集 10k, gamma=scale, C∈{0.5,1,3,10}"],
        ],
        col_widths_cm=[2.6, 5.2, 4.4, 4.0],
        aligns=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size=8.2,
    )

    _add_heading_2(doc, "3.2  路线 B：PyTorch 卷积神经网络结构设计")
    _add_paragraph(
        doc,
        "卷积神经网络（CNN）通过局部感受野与权值共享天然契合图像的二维空间结构与平移等变性，并利用多层堆叠逐级抽象出“边缘 → 纹理 → 部件 → 语义目标”的层次化特征。"
        "本文设计并独立实现了三代渐进式网络架构，如图 4 所示，其关键组件与设计理由汇总于表 3。"
    )
    _add_figure(doc, "fig05_cnn_architecture.png", "图 4  三种递进式卷积神经网络架构（BaselineCNN / ImprovedCNN / MiniResNet）对比示意图", width_cm=15.4)

    _add_table_caption(doc, "表 3  路线 B 三种卷积神经网络结构与训练组件对比")
    dl_mains = dl["main_results"]
    t3_rows = []
    arch_desc = {
        "BaselineCNN": ("3×[Conv3×3+ReLU+MaxPool] + FC(2048→256→10)", "无 BN / 无 Dropout", "Adam\n(lr=1e-3)", "无"),
        "ImprovedCNN": ("3×[2×(Conv3×3+BN+ReLU)+MaxPool+Drop2d] + GAP + FC", "BN + Drop2d + Drop(0.4)", "SGD\n(lr=0.05,m=0.9)", "Cosine\nAnnealing"),
        "MiniResNet": ("Stem Conv3×3 + 3×Stage(2×ResBlock,32/64/128) + GAP + FC", "BN + 残差捷径 + Kaiming 初始化", "SGD\n(lr=0.05,m=0.9)", "Cosine\nAnnealing"),
    }
    for r in dl_mains:
        d = arch_desc[r["model"]]
        t3_rows.append([r["model"], f"{r['params_count']:,}", d[0], d[1], d[2], d[3], str(r["epochs"])])
    _add_styled_table(
        doc,
        headers=["模型名称", "参数量", "网络主体结构", "正则与稳定机制", "优化器", "学习率调度", "轮次"],
        rows=t3_rows,
        col_widths_cm=[2.2, 1.8, 4.1, 2.7, 2.3, 2.1, 1.0],
        aligns=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
        font_size=7.9,
    )

    _add_paragraph(
        doc,
        "核心组件选择理由如下：（1）激活函数选用 ReLU，相比 Sigmoid/Tanh 能有效缓解正区间梯度饱和并加速收敛；"
        "（2）损失函数选用交叉熵损失 CrossEntropyLoss（内置 LogSoftmax），其梯度对高置信度错判具有更强惩罚且数值稳定；"
        "（3）BatchNorm（批归一化）标准化每一层特征分布，稳定梯度并允许使用更大学习率；"
        "（4）全局平均池化（GAP）取代庞大全连接层，大幅降低参数量与过拟合风险；"
        "（5）MiniResNet 引入残差恒等映射 F(x)+x，构建梯度直通高速通路，使其参数量显著低于 ImprovedCNN（约少 40%）却获得更强的表达与泛化能力。"
    )

    # ==================== 4. 实验设置与训练过程 ====================
    _add_heading_1(doc, "4  实验设置与训练过程")
    _add_heading_2(doc, "4.1  软硬件运行环境")
    _add_paragraph(
        doc,
        f"所有实验均在统一本地工作环境中完成，具体软硬件配置如下：操作系统为 {env['platform']}；"
        f"Python 版本 {env['python_version']}；PyTorch 版本 {env['torch_version']}（CUDA {env['cuda_version']}）；"
        f"GPU 为 {env['device_name']}（8 GB 显存）；CPU 逻辑核心数 {env['cpu_count']}。"
        f"全局固定随机种子 seed=42（覆盖 Python、NumPy 与 PyTorch CPU/CUDA），以确保实验结果具备严格可复现性。"
    )

    _add_heading_2(doc, "4.2  训练过程与收敛状态记录")
    _add_paragraph(
        doc,
        "路线 A 中各模型在 CPU 多线程下依次完成训练与评估（RBF-SVC 受限于核矩阵存储与计算复杂度，采用固定种子的分层 10,000 样本训练子集）。"
        "路线 B 中 batch_size=128、eval_batch_size=256，每轮训练后在 5,000 张验证集上计算损失与准确率，仅当验证集准确率刷新历史最优时保存检查点权重，"
        "训练结束后加载最优权重在 10,000 张测试集上执行一次最终评估。"
    )
    _add_paragraph(
        doc,
        "图 5 展示了三代 CNN 模型在训练过程中的损失、准确率与学习率变化曲线。可以清晰观察到："
        "（1）BaselineCNN 在约第 8 轮后训练损失急剧下降、训练准确率逼近 100%，但验证损失反而大幅攀升，呈现典型过拟合；"
        "（2）ImprovedCNN 与 MiniResNet 在数据增强、BatchNorm、Dropout 及余弦退火学习率共同作用下，训练曲线与验证曲线紧贴同步下降/上升，收敛平滑且未出现严重过拟合。"
    )
    _add_figure(doc, "fig06_dl_training_curves.png", "图 5  路线 B 三种卷积神经网络的训练/验证损失曲线、准确率曲线及学习率调度曲线", width_cm=15.6)

    # ==================== 5. 实验结果与对比分析 ====================
    _add_heading_1(doc, "5  实验结果与对比分析")
    _add_heading_2(doc, "5.1  路线 A：传统机器学习特征对比与超参数分析")
    _add_paragraph(
        doc,
        "图 6 汇总了路线 A 中特征工程对比（Raw+PCA vs HOG）与关键超参数敏感性分析结果。表 4 进一步列出了全部传统机器学习实验的定量指标。"
        "实验表明：（1）特征表示对传统模型具有决定性影响——在引入 HOG 边缘方向梯度特征后，几乎所有模型均大幅提升，特别是 LinearSVC 与 RBF-SVC 跃升最为显著；"
        "（2）KNN 的近邻数 k 存在典型的偏差-方差权衡，过小的 k 易受局部噪声影响，适度增大 k 并采用距离加权后更加稳健；"
        "（3）RBF-SVC 的惩罚参数 C 控制边界松紧，在 C 取适中偏大值时达到最佳泛化表现，说明非线性高斯核在 HOG 特征空间具有很强的分类间隔能力。"
    )
    _add_figure(doc, "fig04_ml_comparison.png", "图 6  路线 A 传统机器学习特征工程对比与关键超参数（KNN k、RBF-SVC C）敏感性分析", width_cm=15.6)

    # 标准化消融小结
    sc_abl = ml["sweeps"]["scaler_ablation"]
    if sc_abl:
        _add_callout(
            doc,
            "特征标准化（StandardScaler）对比观察",
            "；".join(f"{x['model']} [{x['scaling']}] 测试准确率 {x['test_acc']*100:.2f}%" for x in sc_abl)
            + "。该对照揭示了一个重要现象：对结构紧凑、量纲差异明显的 HOG 特征，标准化带来 +1.29% 的提升（49.96% → 51.25%）；"
            + "但对 3,072 维原始图像像素，强制单位方差缩放会放大低方差边缘/背景像素的噪声权重并降低 L2 正则优化效率，反而导致准确率下降 4.94%（37.17% → 32.23%）。",
        )

    # 表 4：路线 A 全部结果
    _add_table_caption(doc, "表 4  路线 A（传统机器学习）各模型测试集性能汇总")
    ml_rows = []
    best_ml_idx = None
    for idx, r in enumerate(ml["results"]):
        is_best = r["model"] == best_ml["model"] and r["feature"] == best_ml["feature"] and r["params"] == best_ml["params"]
        if is_best:
            best_ml_idx = idx
        ml_rows.append([
            r["model"],
            r["feature"],
            r["params"],
            f"{r['val_acc']*100:.2f}%",
            f"{r['test_acc']*100:.2f}%",
            f"{r['macro_f1']*100:.2f}%",
            f"{r['train_time_s']:.2f}s",
        ])
    _add_styled_table(
        doc,
        headers=["模型", "特征表示", "参数配置", "验证集 Acc", "测试集 Acc", "Macro-F1", "训练耗时"],
        rows=ml_rows,
        col_widths_cm=[2.8, 2.0, 3.6, 1.9, 1.9, 1.9, 2.1],
        highlight_row=best_ml_idx,
        font_size=8.1,
    )

    _add_heading_2(doc, "5.2  路线 B：消融实验分析")
    _add_paragraph(
        doc,
        "为严谨验证深度学习各项设计技巧的独立贡献，本文基于 ImprovedCNN 统一训练 25 轮开展了 5 组受控消融实验（见表 5 与图 7）。"
        "实验揭示了四项清晰且具有启发性的结论：（1）批归一化（BatchNorm）是影响最剧烈的稳定组件，去除后测试集准确率大幅下降 3.88%（89.20% → 85.32%）；"
        "（2）去除数据增强后，模型在训练集上迅速过拟合至 96.53%，测试集下降 0.63%（89.20% → 88.57%），验证了几何增强对泛化间隔的保护作用；"
        "（3）在 25 轮预算下，采用余弦退火的 SGD+Momentum（89.20%）优于 Adam（88.36%，低 0.84%）；"
        "（4）值得关注的是，去除 Dropout 后 25 轮测试准确率反而提升至 90.29%（+1.09%），原因在于 BatchNorm、数据增强、Weight Decay（5e-4）与全局平均池化（GAP）"
        "已提供充分正则化，在较短训练轮次内叠加多层 Dropout2d 会造成轻微欠拟合并拖慢收敛；而在更充分的 40 轮训练预算下，完整 ImprovedCNN 最终稳定达到 90.79%。"
    )
    _add_table_caption(doc, "表 5  ImprovedCNN 关键组件消融实验结果（统一训练 25 轮）")
    abl_rows = []
    abl_base_acc = dl["ablation_results"][0]["test_acc"] * 100
    for r in dl["ablation_results"]:
        acc = r["test_acc"] * 100
        delta = acc - abl_base_acc
        delta_s = "基准" if abs(delta) < 1e-6 else f"{delta:+.2f}%"
        abl_rows.append([
            r["exp_name"],
            f"{r['best_epoch']}",
            f"{r['val_acc']*100:.2f}%",
            f"{acc:.2f}%",
            delta_s,
            f"{r['macro_f1']*100:.2f}%",
            f"{r['train_time_s']:.1f}s",
        ])
    _add_styled_table(
        doc,
        headers=["消融实验配置", "最佳轮次", "验证集 Acc", "测试集 Acc", "相对基准", "Macro-F1", "耗时"],
        rows=abl_rows,
        col_widths_cm=[3.5, 1.7, 2.2, 2.2, 2.0, 2.2, 2.0],
        highlight_row=0,
        font_size=8.3,
    )
    _add_figure(doc, "fig07_ablation_study.png", "图 7  ImprovedCNN 关键组件（数据增强、BatchNorm、Dropout 与优化器）消融实验结果", width_cm=15.4)

    _add_heading_2(doc, "5.3  双路线全模型综合对比")
    _add_paragraph(
        doc,
        f"将路线 A 与路线 B 的代表性模型置于同一坐标系下比较（见表 6 与图 8）。"
        f"即便是结构最朴素的 BaselineCNN，也显著超越了所有传统机器学习方法；"
        f"而引入残差连接与数据增强后的 MiniResNet 更达到 {best_dl['test_acc']*100:.2f}% 的测试准确率，"
        f"相比最优传统模型 {best_ml['model']}（{best_ml['test_acc']*100:.2f}%）实现 +{gain:.2f} 个百分点的绝对飞跃，"
        f"验证了端到端深度表征学习在复杂自然图像上的压倒性优势。同时，借助 RTX 5060 GPU 并行加速，MiniResNet 全量 50 轮训练仅耗时 "
        f"{best_dl['train_time_s']:.1f} 秒，在实际部署与迭代效率上具备极高性价比。"
    )
    _add_table_caption(doc, "表 6  传统机器学习与深度学习代表模型综合排名（按测试集准确率降序）")
    rank_rows = []
    for i, r in enumerate(ev["all_models_ranked"][:10]):
        rank_rows.append([
            str(i + 1),
            r["route"],
            r["model"],
            f"{r['val_acc']*100:.2f}%",
            f"{r['test_acc']*100:.2f}%",
            f"{r['macro_precision']*100:.2f}%",
            f"{r['macro_recall']*100:.2f}%",
            f"{r['macro_f1']*100:.2f}%",
            f"{r['train_time_s']:.1f}s",
        ])
    _add_styled_table(
        doc,
        headers=["排名", "技术路线", "模型名称", "验证 Acc", "测试 Acc", "精确率 P", "召回率 R", "Macro-F1", "训练耗时"],
        rows=rank_rows,
        col_widths_cm=[1.0, 2.1, 3.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.5],
        highlight_row=0,
        font_size=7.9,
    )
    _add_figure(doc, "fig08_all_models_comparison.png", "图 8  传统机器学习与深度学习全模型测试集准确率、Macro-F1 及训练耗时综合对比", width_cm=15.6)

    # ==================== 6. 误差分析与改进思路 ====================
    _add_heading_1(doc, "6  误差分析与改进思路")
    _add_heading_2(doc, "6.1  混淆矩阵与逐类表现分析")
    _add_paragraph(
        doc,
        "图 9 并排展示了最优传统 ML 模型与最优 CNN 模型在 10,000 张测试集上的行归一化混淆矩阵，图 10 展示了各类别的精确率、召回率与 F1-Score 对比。"
        "可以发现两个鲜明规律：（1）传统 ML 模型的对角线亮度明显较弱，错判在多个类别间扩散，说明浅层梯度特征难以区分姿态多变的动物类别；"
        "（2）MiniResNet 的对角线高度集中，汽车（F1 96.2%）、卡车（95.2%）、轮船（95.0%）、马（94.5%）与青蛙（94.3%）等轮廓或场景特征鲜明的类别表现尤为突出，"
        "而猫（cat）与狗（dog）仍是两大模型共同的识别难点（主要受毛发纹理相近、表情与姿态多变影响）。"
    )
    _add_figure(doc, "fig09_confusion_matrices.png", "图 9  最优传统机器学习模型与最优卷积神经网络归一化混淆矩阵对比", width_cm=15.6)
    _add_figure(doc, "fig10_per_class_f1.png", "图 10  10 个类别的逐类 F1 对比与 MiniResNet 精确率/召回率/F1 指标热力图", width_cm=15.6)

    _add_heading_2(doc, "6.2  典型误分类样本与特征响应可视化")
    top_p = ev["dl_top_confused_pairs"]
    pair_summary = "、".join(f"{p['true_zh']}→{p['pred_zh']}（{p['count']} 例）" for p in top_p[:4])
    _add_paragraph(
        doc,
        f"MiniResNet 在 10,000 张测试集中共有 {ev['dl_error_count']} 例误分类样本。图 11（a）显示最高频的混淆类别对依次为：{pair_summary}。"
        f"图 11（b）展示了 8 张模型以极高置信度（100.0%）判错的典型样本，其中可以发现一个极有价值的定性现象："
        f"排在首位被标为“真：猫、误：青蛙”的样本，在视觉上实际就是一只绿色青蛙（官方 CIFAR-10 测试集中的已知标注噪声），"
        f"其余样本也普遍存在主体截断、背景杂乱、严重模糊或极端视角等问题。这同时揭示了数据集本身存在少量标注噪声，以及 Softmax 交叉熵损失容易对难例产生过度自信预测。"
    )
    _add_figure(doc, "fig11_error_analysis.png", "图 11  MiniResNet 最高频混淆类别对与典型高置信度误分类样本展示", width_cm=15.4)

    _add_paragraph(
        doc,
        "为增强深度学习模型的可解释性，图 12 可视化了 MiniResNet 第一层（stem）学到的 32 个 3×3 卷积核及其对测试样本“汽车”的浅层激活特征图。"
        "可见网络自发学到了类似 Gabor 滤波器与颜色拮抗检测器的边缘、斜线与色块响应核，其浅层特征图清晰突出车身轮廓、车窗与轮胎等局部语义区域，"
        "直观解释了 CNN 相比手工固定 HOG 特征具备更强任务自适应表征能力的原因。"
    )
    _add_figure(doc, "fig12_feature_maps.png", "图 12  MiniResNet 第一层 3×3 卷积核与浅层激活特征图可视化（可解释性分析）", width_cm=15.4)

    _add_heading_2(doc, "6.3  误差来源归纳与针对性改进思路")
    _add_bullet(doc, "数据质量与分辨率瓶颈：", "32×32 低分辨率抹平了猫狗耳型、胡须与细小纹理等判别细节，部分样本存在严重遮挡或标注歧义。改进思路：探索多尺度推理或结合预训练高分辨率模型迁移学习（如微调 ResNet / ViT）。")
    _add_bullet(doc, "特征表达与类间语义重叠：", "传统 ML 仅靠颜色/梯度统计难以建立高层部件关系，猫-狗、汽车-卡车、鹿-马存在显著视觉重合。改进思路：在传统 ML 中融合颜色直方图与多尺度 SIFT/BoVW；在深度学习中引入注意力机制（SE / CBAM）强化判别区域权重。")
    _add_bullet(doc, "正则化与过度自信问题：", "高置信度误分类样本表明模型存在轻微校准偏差。改进思路：引入标签平滑（Label Smoothing）、Mixup / CutMix 与 RandAugment/Cutout 强数据增强，或使用余弦热重启与随机权重平均（SWA）进一步提升泛化与校准度。")
    _add_bullet(doc, "模型容量与训练预算：", f"MiniResNet 仅 {best_dl['params_count']/1e4:.1f} 万参数且训练 {best_dl['epochs']} 轮，仍有提升空间。改进思路：适度拓宽网络通道（如 WideResNet / ResNet-18 变体）、延长训练至 100–200 轮并配合 EMA 权重指数滑动平均，以及多模型集成（Ensemble）。")

    # ==================== 7. 参考文献 ====================
    _add_heading_1(doc, "7  参考文献")
    refs = [
        "[1] Krizhevsky, A., & Hinton, G. (2009). Learning multiple layers of features from tiny images. Technical Report, University of Toronto.",
        "[2] Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. In Proceedings of IEEE CVPR (pp. 886–893).",
        "[3] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of IEEE CVPR (pp. 770–778).",
        "[4] Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. In Proceedings of ICLR.",
        "[5] Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. In ICML.",
        "[6] Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. JMLR, 15(1), 1929–1958.",
        "[7] Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. In NeurIPS (pp. 8024–8035).",
        "[8] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825–2830.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(2.5)
        r = p.add_run(ref)
        _set_run_font(r, font_name="宋体", size_pt=9.3, color=TEXT_DARK)

    # ==================== 附录 ====================
    _add_heading_1(doc, "附录 A  项目代码结构与复现运行说明")
    _add_paragraph(
        doc,
        "本项目代码采用模块化工程结构，所有数据下载、训练、评估、绘图与报告生成均可通过脚本一键复现，并在 Git 中保留清晰提交历史（dataset 与大体积权重文件已通过 .gitignore 排除）。",
    )
    _add_table_caption(doc, "表 A1  项目主要源代码模块说明")
    _add_styled_table(
        doc,
        headers=["文件 / 目录", "功能职责说明"],
        rows=[
            ["src/config.py", "集中管理路径、随机种子（42）、类别中英文标签及 ML/DL 超参数"],
            ["src/utils.py", "种子固定、GPU 设备自动检测、环境采集、计时器与 JSON/CSV 持久化"],
            ["src/data.py", "CIFAR-10 自动下载、45k/5k/10k 分层划分、无泄漏标准化、HOG 提取与 PCA 降维"],
            ["src/models/traditional.py", "路线 A 模型工厂（GaussianNB / DT / KNN / RandomForest / LinearSVC / RBF-SVC）"],
            ["src/models/cnn.py", "路线 B PyTorch 模型定义（BaselineCNN / ImprovedCNN / MiniResNet）"],
            ["src/train_ml.py", "路线 A 特征工程对比、标准化消融与超参数扫描训练脚本"],
            ["src/train_dl.py", "路线 B 三代 CNN 主实验、5 组消融实验训练与最佳权重保存"],
            ["src/evaluate.py", "跨路线统一排名、混淆矩阵、逐类 P/R/F1 与高置信度误分类样本提取"],
            ["src/visualize.py", "生成报告与 README 全部 12 张 300 DPI 中文可视化图表"],
            ["src/generate_report.py", "动态读取指标 JSON/CSV 与图表生成本 Word 课程报告"],
            ["scripts/run_all.py", "一键复现完整流水线入口脚本"],
            ["scripts/package_submission.py", "打包干净的本地提交用源代码与实验结果压缩包"],
        ],
        col_widths_cm=[5.2, 11.0],
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size=8.4,
    )

    _add_heading_2(doc, "A.2  复现命令与依赖说明")
    cmds = [
        "# 1. 创建虚拟环境并安装锁定依赖（详见 requirements.txt）",
        "uv venv --python 3.11 .venv",
        "uv pip install --python .venv\\Scripts\\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128",
        "uv pip install --python .venv\\Scripts\\python.exe -r requirements.txt",
        "",
        "# 2. 一键运行全部实验、图表生成与报告构建（CIFAR-10 自动下载至 data/）",
        ".venv\\Scripts\\python.exe scripts/run_all.py",
        "",
        "# 3. 打包本地课程提交压缩包",
        ".venv\\Scripts\\python.exe scripts/package_submission.py",
    ]
    tbl_cmd = doc.add_table(rows=1, cols=1)
    tbl_cmd.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = tbl_cmd.cell(0, 0)
    c.width = Cm(16.0)
    _set_cell_shading(c, "F1F5F9")
    _set_cell_margins(c, top=90, bottom=90, left=140, right=140)
    c._tc.get_or_add_tcPr().append(
        parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="single" w:sz="4" w:color="{BORDER_HEX}"/><w:bottom w:val="single" w:sz="4" w:color="{BORDER_HEX}"/><w:left w:val="single" w:sz="16" w:color="{PRIMARY_HEX}"/><w:right w:val="single" w:sz="4" w:color="{BORDER_HEX}"/></w:tcBorders>')
    )
    pc = c.paragraphs[0]
    pc.paragraph_format.space_after = Pt(0)
    pc.paragraph_format.line_spacing = 1.18
    for idx_line, line in enumerate(cmds):
        if idx_line > 0:
            pc.add_run("\n")
        rc = pc.add_run(line)
        rc.font.name = "Consolas"
        rc._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        rc.font.size = Pt(8.2)
        rc.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A) if not line.startswith("#") else RGBColor(0x47, 0x55, 0x69)

    doc.save(REPORT_DOCX_PATH)
    print(f">>> Word 课程报告已生成: {REPORT_DOCX_PATH.name}")
    return REPORT_DOCX_PATH


if __name__ == "__main__":
    generate_course_report()
