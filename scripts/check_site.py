"""Check local site links and notebook syntax without fetching external pages."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, unquote
import ast
import json

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'docs'

class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids = set()
        self.refs = []
        self.errors = []
        self.h1s = 0
        self.has_title = False
        self.has_viewport = False
        self.feed(text)
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            if a['id'] in self.ids:
                self.errors.append('duplicate id: ' + a['id'])
            self.ids.add(a['id'])
        if tag == 'h1': self.h1s += 1
        if tag == 'title': self.has_title = True
        if tag == 'meta' and a.get('name') == 'viewport': self.has_viewport = True
        for name in ('src', 'href'):
            if a.get(name): self.refs.append(a[name])
        if tag == 'img' and 'alt' not in a: self.errors.append('image is missing alt')

def main():
    errors = []
    htmls = list(SITE.rglob('*.html'))
    assert htmls, 'Missing website HTML'
    assert (SITE / '.nojekyll').exists(), 'Missing .nojekyll'
    parsed = {path.resolve(): Page(path.read_text()) for path in htmls}
    for path, page in parsed.items():
        label = path.relative_to(ROOT)
        errors.extend(f'{label}: {e}' for e in page.errors)
        if page.h1s != 1: errors.append(f'{label}: expected one h1, found {page.h1s}')
        if not page.has_title or not page.has_viewport: errors.append(f'{label}: missing title/viewport')
        for ref in page.refs:
            parts = urlsplit(ref)
            if parts.scheme or parts.netloc: continue
            if parts.path.startswith('/'):
                errors.append(f'{label}: root-relative URL breaks project Pages: {ref}')
                continue
            target = (path.parent / unquote(parts.path)).resolve() if parts.path else path
            if not target.is_relative_to(SITE.resolve()):
                errors.append(f'{label}: link escapes published docs directory: {ref}')
                continue
            if target.is_dir(): target = target / 'index.html'
            if not target.exists(): errors.append(f'{label}: missing local target: {ref}')
            elif parts.fragment and target.suffix == '.html':
                target_page = parsed.get(target) or Page(target.read_text())
                if unquote(parts.fragment) not in target_page.ids:
                    errors.append(f'{label}: missing anchor: {ref}')
    for path in ROOT.glob('*.ipynb'):
        notebook = json.loads(path.read_text())
        for i, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']), filename=f'{path.name}:cell{i}')
                assert not cell.get('outputs'), 'Committed notebook contains execution output'
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'Checked {len(htmls)} HTML pages, local assets/anchors, and notebook code cells.')

if __name__ == '__main__':
    main()
