"""Inspect and operate a live page using short-lived element handles.

The model sees numbered controls, never a browser protocol session. All JavaScript
here is fixed application code. Text from a page or caller is always passed as data.
"""

import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .public_web import public_url

# Modal pages such as a portfolio's CV viewer have their own scroll position.
# Observe the same surface the caller sees, excluding the page behind it.
PANEL = """(() => {
  const dialogs = document.querySelectorAll('dialog[open],[aria-modal=true],[role=dialog],[role=alertdialog]')
  for(const el of [...dialogs].reverse()) {
    const r=el.getBoundingClientRect()
    if (!r.height || !r.width || el.closest('[inert],[aria-hidden=true]')) continue
    const x=(Math.max(r.left,0)+Math.min(r.right,innerWidth))/2
    const y=(Math.max(r.top,0)+Math.min(r.bottom,innerHeight))/2
    if (el.contains(document.elementFromPoint(x,y))) return el
  }
  return null
})()"""

CONTENT = """() => {
  const panel = __PANEL__
  const main = document.querySelector('main,[role=main]')?.innerText || ''
  return (panel?.innerText || (main.length>200 ? main : document.body?.innerText || '')).slice(0,90000)
}""".replace("__PANEL__", PANEL)

SCROLL = """action => {
  const panel = __PANEL__
  const center = document.elementFromPoint(innerWidth*.5,innerHeight*.5)
  const candidates = [center,document.activeElement,panel]
  let surface
  for (let el of candidates) {
    if (!el || (panel && !panel.contains(el))) continue
    while (el && el!==document.body && el!==document.documentElement) {
      if (el.clientHeight>70 && el.scrollHeight>el.clientHeight+4 &&
          /auto|scroll|overlay/.test(getComputedStyle(el).overflowY)) {
        surface=el
        break
      }
      if (el===panel) break
      el=el.parentElement
    }
    if(surface) break
  }
  surface ||= panel || document.scrollingElement
  const shift = (action==='up' ? -.7 : .7)*surface.clientHeight
  const top = action==='top' ? 0 : action==='bottom' ? surface.scrollHeight : surface.scrollTop+shift
  surface.scrollTo({top,behavior:'instant'})
}""".replace("__PANEL__", PANEL)

# Keep the DOM nodes in the browser. IDs expire after the next observation, so
# late model responses cannot click a replacement that inherited a CSS selector.
CONTROLS = r"""point => {
  const panel = __PANEL__
  const query = 'a[href],button,input:not([type=hidden]),textarea,select,summary,option[role=option],'+
    '[role=button],[role=link],[role=tab],[role=option],[role=menuitem],[role=checkbox],'+
    '[role=switch],[role=combobox],[role=radio],[role=treeitem],[role=slider],[role=searchbox],'+
    '[contenteditable=true],[onclick],[tabindex="0"]'
  const candidates = []
  if (point) {
    let node = document.elementFromPoint(...point)
    while (node?.shadowRoot) {
      const child = node.shadowRoot.elementFromPoint(...point)
      if (!child || child === node) break
      node = child
    }
    const label = node?.closest('label')
    const target = node?.closest(query) || label?.control || node
    if (target) candidates.push(target)
  } else {
    const scan = root => {
      for (const el of root.querySelectorAll('*')) {
        if (candidates.length >= 2400) break
        if (el.matches(query)) candidates.push(el)
        if (el.shadowRoot) scan(el.shadowRoot)
      }
    }
    scan(panel || document)
  }
  const result = []
  for (const el of candidates) {
    const box = el.getBoundingClientRect()
    if (box.height < 2 || box.width < 2 || box.right+scrollX<=0 ||
        el.disabled || el.getAttribute('aria-disabled') === 'true' ||
        el.closest('[inert], [aria-hidden=true]')) continue
    const style = getComputedStyle(el)
    if (style.visibility === 'hidden' || style.display === 'none' || style.opacity === '0') continue
    const tag = el.tagName.toLowerCase()
    const input = tag === 'input' || tag === 'textarea' || el.isContentEditable
    const type = (el.type || '').toLowerCase()
    const label = el.labels?.[0]?.innerText ||
      document.getElementById(el.getAttribute('aria-labelledby'))?.innerText
    const name = (el.getAttribute('aria-label') || label || el.placeholder ||
      (input ? (['submit','button'].includes(type) ? el.value : '') : el.innerText) ||
      el.title || el.querySelector('img[alt]')?.alt || el.name || el.id || el.getAttribute('href') ||
      '').trim().replace(/\s+/g,' ').slice(0,125)
    const role = tag === 'select' ? 'select' : el.getAttribute('role') ||
      (tag === 'a' ? 'link' : tag === 'input' ? type : el.isContentEditable ? 'textbox' : tag)
    const editable = input && !['radio','checkbox','submit','button','file','reset','image'].includes(type)
    const secret = input && (['password','file','hidden'].includes(type) ||
      /password|passcode|one-time|card.number|cc-|security.code|api.key|access.token|secret.key|cvv|cvc|recovery.code/i.test(
        [el.name,el.autocomplete,name,el.id].join(' ')))
    const form = el.form
    const href = el.closest('a[href]')?.href
    result.push({el, name, role, editable, secret, href:typeof href==='string' ? href : '',
      download:el.closest('a[download]') !== null,
      target:el.closest('a[target]')?.target || '',
      visible:box.bottom>0 && box.top<innerHeight && box.right>0 && box.left<innerWidth,
      focused:el === document.activeElement,
      selected:el.getAttribute('aria-selected')==='true'||el.checked===true,
      search:role==='searchbox' || type==='search' || form?.getAttribute('role')==='search' ||
        /search|find|query|^q$/i.test((el.name || '') + ' ' + name) || el.name==='q',
      options:tag==='select' ? [...el.options].slice(0,100).map(o=>o.label.slice(0,70)) : []})
  }
  const article = panel || document.querySelector('main,[role=main]') || document
  result.headings = point ? [] : [...article.querySelectorAll('h1,h2,h3,h4,[role=heading]')]
    .filter(e=>{const r=e.getBoundingClientRect();return r.width && r.height && r.right>0})
    .slice(0,80).map(e=>e.innerText.trim().replace(/\s*¶$/,'').slice(0,110))
  return result
}""".replace("__PANEL__", PANEL)

VISIBLE = r"""() => {
  const text = []
  const walker = document.createTreeWalker(__PANEL__ || document.body || document, NodeFilter.SHOW_TEXT)
  const range = document.createRange()
  for(let n, i=0, length=0; (n=walker.nextNode()) && i<12000 && length<3600; i++) {
    if (!n.textContent.trim() || n.parentElement?.closest('script,style,textarea,select,[contenteditable=true]')) continue
    range.selectNodeContents(n)
    const r = range.getBoundingClientRect()
    if (r.width>1 && r.height>1 && r.bottom>0 && r.top<innerHeight && r.right>0 && r.left<innerWidth) {
      const s = n.textContent.trim().slice(0,600)
      length += s.length
      text.push(s)
    }
  }
  return text.join(' ').replace(/\s+/g,' ').slice(0,3200)
}""".replace("__PANEL__", PANEL)

# Use a DOM range to avoid changing the web page's structure or installing JS.
FIND = r"""term => {
  const needle=term.toLocaleLowerCase()
  const panel = __PANEL__
  const content = panel || document.querySelector('main,[role=main]') || document.body
  const exact = [...content.querySelectorAll('h1,h2,h3,h4,h5,h6,[role=heading]')].find(
      el => el.innerText?.trim().replace(/\s*¶$/,'').toLocaleLowerCase()===needle)
  for (const root of new Set([exact, content, panel || document.body])) {
    if(!root) continue
    const walker=document.createTreeWalker(root,NodeFilter.SHOW_TEXT)
    const range=document.createRange()
    for(let n,i=0;(n=walker.nextNode()) && i<18000;i++){
      const start=n.textContent.toLocaleLowerCase().indexOf(needle)
      if(start<0 || n.parentElement.closest('script,style,textarea,select,[inert],[aria-hidden=true]')) continue
      range.setStart(n,start)
      range.setEnd(n,start+needle.length)
      const r=range.getBoundingClientRect()
      if(!r.height || !r.width || r.right<=0 || getComputedStyle(n.parentElement).visibility==='hidden') continue
      n.parentElement.scrollIntoView({block:"center",behavior:"instant"})
      const selection=window.getSelection()
      selection.removeAllRanges()
      selection.addRange(range)
      return true
    }
  }
  return false
}""".replace("__PANEL__", PANEL)

SAFE_KEYS = {
    s.lower(): s
    for s in (
        "Enter",
        "Escape",
        "Space",
        "Tab",
        "Backspace",
        "Delete",
        "ArrowLeft",
        "ArrowRight",
        "ArrowDown",
        "ArrowUp",
        "Home",
        "End",
        "PageUp",
        "PageDown",
        "Shift+Tab",
    )
}
SAFE_KEYS.update({"return": "Enter", "esc": "Escape", "down": "ArrowDown", "up": "ArrowUp"})
COMMIT = re.compile(
    r"\b(?:buy|purchase|order now|place order|pay|checkout|check out|donate|withdraw|transfer|"
    r"delete|destroy|erase|confirm(?:ation)?|cancel subscription|subscribe|register|sign up|"
    r"send|publish|post comment|upload|book now|submit|accept offer|create account|save changes)\b",
    re.I,
)
PRIVATE_TEXT = re.compile(
    r"\b(?:sk|ghp|gho|github_pat)[_-][\w-]{8,}|(?:password|passcode|api[_ -]?key|token|secret)\s*[:=]|"
    r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)",
    re.I,
)


class ActionError(Exception):
    """Only messages written by the application can be shown to the caller."""


def normalize(value):
    return " ".join(re.findall(r"[\w]+", value.casefold()))


@dataclass
class Control:
    id: int
    role: str
    name: str
    href: str = ""
    target: str = ""
    editable: bool = False
    visible: bool = False
    focused: bool = False
    search: bool = False
    selected: bool = False
    secret: bool = False
    download: bool = False
    options: list = field(default_factory=list)

    def summary(self):
        info = dict(id=self.id, role=self.role, name=self.name)
        if self.href and (url := public_url(self.href)):
            info["to"] = urlsplit(url).path[:100]
        if self.options:
            info["choices"] = self.options[:25]
        for key in ("editable", "visible", "focused", "selected", "search"):
            if getattr(self, key):
                info[key] = True
        return info

    @property
    def allowed(self):
        return not (self.secret or self.download or (self.href and not public_url(self.href)))


class Controls:
    """A single observation of the controls, tied to this document and URL."""

    def __init__(self, page, point=None):
        self.page, self.point = page, point
        self.handle = None
        self.items = []
        self.headings = []

    async def __aenter__(self):
        self.url = self.page.url
        self.handle = await self.page.evaluate_handle(CONTROLS, self.point)
        data, self.headings = await self.handle.evaluate(
            "rows => [rows.map(({el,...rest})=>rest),rows.headings]"
        )
        self.items = [Control(i + 1, **item) for i, item in enumerate(data)]
        return self

    async def __aexit__(self, *_):
        if self.handle:
            await self.handle.dispose()

    def get(self, key):
        if type(key) is not int or not 1 <= key <= len(self.items):
            raise ActionError("That control isn’t on this page.")
        target = self.items[key - 1]
        if target.secret or target.download:
            raise ActionError("Use your own browser for private fields, uploads or downloads.")
        if not target.allowed:
            raise ActionError("That link doesn’t lead to a public web page.")
        return target

    def shortlist(self, question, limit=85):
        words = set(normalize(question).split())

        def rank(item):
            overlap = len(set(normalize(item.name).split()) & words)
            return 8 * overlap + 6 * item.focused + 3 * item.visible + 2 * item.editable + item.search

        useful = [i for i in self.items if i.allowed and (i.name or i.editable or i.options)]
        best = sorted(useful, key=rank, reverse=True)[:limit]
        return [item.summary() for item in sorted(best, key=lambda item: item.id)]

    async def element(self, control):
        if self.url != self.page.url:
            raise ActionError("The page changed. I’ll check its controls again.")
        handle = await self.handle.evaluate_handle("(rows, index) => rows[index].el", control.id - 1)
        el = handle.as_element()
        if el is None or not await el.evaluate("node => node.isConnected"):
            await handle.dispose()
            raise ActionError("That control changed. I’ll check the page again.")
        return el

    def named(self, label, *, editable=False, role=None):
        """Only take a shortcut when there is a unique, strong match."""
        name = normalize(label)
        pool = [
            item
            for item in self.items
            if item.allowed and (not editable or item.editable) and (role is None or item.role == role)
        ]
        if label.isdigit() and not editable and role == "link":
            pos = int(label) - 1
            if 0 <= pos < len(pool):
                return pool[pos]
        if not name:
            candidates = [i for i in pool if i.focused] or (
                [i for i in pool if i.search] if editable else []
            )
            if not candidates and editable:
                candidates = pool
        else:
            candidates = [i for i in pool if normalize(i.name) == name]
            if not candidates and editable and name in ("search", "search box", "search bar"):
                candidates = [i for i in pool if i.search]
            if not candidates and len(name) >= 4:
                candidates = [i for i in pool if name in normalize(i.name)]
        visible = [i for i in candidates if i.visible]
        if len(visible) == 1:
            return visible[0]
        if len(candidates) == 1:
            return candidates[0]

    async def apply(self, op, key, value, reviewer, *, point=None):
        target = self.get(key)
        if op == "fill" or op == "search":
            if not target.editable:
                raise ActionError("That control is not a text field.")
        if op == "select" and target.role != "select":
            raise ActionError("Choose an option from a list on this page.")
        el = await self.element(target)
        try:
            # Recheck the live field, including changes during model inference.
            if await el.evaluate("""e => e.matches('input[type=password], input[type=file], input[type=hidden]')
              || e.matches('[autocomplete^="cc-"],[autocomplete="one-time-code"]')"""):
                raise ActionError("Use your own browser for private fields or files.")
            if op in ("click", "hover"):
                if op == "click" and COMMIT.search(target.name):
                    await reviewer(target.name)
                if target.href:
                    destination = await el.evaluate("e => e.closest('a[href]')?.href")
                    if not public_url(destination) or destination != target.href:
                        raise ActionError("That link changed. Please try again.")
                    if target.target:
                        await el.evaluate("e => e.closest('a[href]').target = '_self'")
                if point:
                    box = await el.bounding_box()
                    if not box or not (
                        0 <= point[0] - box["x"] < box["width"] and 0 <= point[1] - box["y"] < box["height"]
                    ):
                        raise ActionError("That item moved. Try selecting it again.")
                    await el.click(
                        position={"x": point[0] - box["x"], "y": point[1] - box["y"]},
                        no_wait_after=True,
                        timeout=2800,
                    )
                elif op == "click":
                    await el.click(timeout=2800, no_wait_after=True)
                else:
                    await el.hover(timeout=2400)
            elif op in ("fill", "search"):
                if PRIVATE_TEXT.search(value):
                    raise ActionError("Keep private details out of the agent’s tab.")
                await el.fill(value, timeout=3000)
                if op == "search":
                    await el.press("Enter", timeout=2600, no_wait_after=True)
            elif op == "select":
                match = next((o for o in target.options if normalize(o) == normalize(value)), None)
                if not match:
                    raise ActionError("That option is not available.")
                await el.select_option(label=match, timeout=2600)
            else:
                raise ActionError("That action isn’t available.")
            return target.name or target.role
        finally:
            await el.dispose()
