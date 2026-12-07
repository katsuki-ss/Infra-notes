// Load only the selected day's articles. Their titles also link to the standalone pages.
async function loadEntry(article) {
  const pane = article.querySelector('[data-reading-pane]');
  if (pane.dataset.state) return;
  const url = article.querySelector('h2 a').href;
  pane.dataset.state = 'loading';
  pane.setAttribute('aria-busy', 'true');
  pane.textContent = '正在读取正文…';
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error('Could not load article');
    const page = new DOMParser().parseFromString(await response.text(), 'text/html');
    const body = page.querySelector('[data-entry-body]');
    if (!body) throw new Error('Missing article body');
    // Keep links, footnotes and images relative to their original article.
    for (const node of body.querySelectorAll('[href], [src]')) {
      for (const attr of ['href', 'src']) {
        if (node.hasAttribute(attr)) node.setAttribute(attr, new URL(node.getAttribute(attr), response.url).href);
      }
    }
    // Standalone articles may use identical heading IDs.
    for (const node of body.querySelectorAll('[id]')) node.removeAttribute('id');
    pane.replaceChildren(...body.childNodes);
    pane.dataset.state = 'ready';
  } catch {
    pane.textContent = '正文加载失败，可以点上方的文章标题继续阅读。';
    delete pane.dataset.state;
  } finally {
    pane.removeAttribute('aria-busy');
  }
}

function showSelectedDay() {
  const section = document.getElementById(location.hash.slice(1));
  if (section?.hasAttribute('data-day')) {
    section.querySelectorAll('.day-entry').forEach(loadEntry);
  }
}

window.addEventListener('hashchange', showSelectedDay);
showSelectedDay();
