"""Check actual PDF text and drawn glyphs in two independent renderers."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import pdf_export as local
import pymupdf as fitz
import pypdfium2 as pdfium
import unicodedata
for sample in ['Ľúbim slovenčinu. Ďakujem za váš čas!', 'ČčĎďĹĺĽľŇňŔŕŤť', 'È già l’ora del caffè.']:
    output=local.render_pdf(sample,[('body',unicodedata.normalize('NFD',sample))])
    doc=fitz.open(stream=output,filetype='pdf')
    page=doc[0]
    print('CHECK extracted synthetic sample',ascii(page.get_text()),flush=True)
    assert page.get_text().count(sample)==2,'MuPDF text extraction'
    chars=[c for t in page.get_texttrace() for c in t['chars'] if c[0] in set(map(ord,sample))]
    print('CHECK missing symbols',[(c[0],c[1]) for c in chars if c[1]==0])
    assert chars and all(c[1]!=0 for c in chars),'Missing font glyph'
    pdf=pdfium.PdfDocument(output)
    p=pdf[0];text=p.get_textpage()
    print('CHECK PDFium synthetic sample',ascii(text.get_text_bounded()),flush=True)
    assert text.get_text_bounded().count(sample)==2,'PDFium text extraction'
    bmp=p.render(scale=3).to_numpy()
    for index in range(text.count_chars()):
        glyph=text.get_text_range(index,1)
        if glyph in local._SK:
            a,b,c,d=text.get_charbox(index)
            block=bmp[max(0,int((p.get_height()-d)*3)):int((p.get_height()-b)*3),int(a*3):int(c*3)]
            assert block.size and block.min()<180,'Empty glyph'
    pdf.close()
print("PASS both PDF renderers, text extraction, Slovak letters, Italian accents and decomposed Unicode")