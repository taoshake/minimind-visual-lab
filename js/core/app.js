// 启动章节目录、散列路由、学习足迹与页面切换时的资源清理。
(() => {
  'use strict';
  const MM = globalThis.MM;
  const { el, icon } = MM.ui;
  const groups = ['入门', '模型结构', '推理', '训练', '进阶训练'];
  const labels = {
    home: '学习地图', overview: '全景图与参数', tokenizer: '分词器', embedding: '词嵌入',
    rmsnorm: '归一化', rope: '旋转位置编码', attention: '注意力与缓存', ffn: '前馈网络',
    moe: '混合专家', forward: '完整前向传播', sampling: '生成与采样', trainlab: '训练实验室',
    pipeline: '训练流水线', glossary: '术语与形状速查'
  };
  const $ = id => document.getElementById(id);
  const key = 'minimind.visual-lab.visited.v1';
  let saved = [];
  try { saved = JSON.parse(localStorage.getItem(key) || '[]'); } catch { /* 本次会话仍可记录进度。 */ }
  const visited = new Set(Array.isArray(saved) ? saved.filter(id => MM.chapters.some(c => c.id === id)) : []);
  MM.state.visited = visited;
  let current;

  function closeMenu() {
    document.body.classList.remove('show-menu');
    $('menu-button').setAttribute('aria-expanded', 'false');
  }

  function navigation() {
    const nav = $('chapter-nav');
    const scroll = nav.scrollTop;
    const fragment = document.createDocumentFragment();
    for (const group of groups) {
      const section = el('div', 'nav-group');
      const chapters = MM.chapters.filter(chapter => chapter.group === group);
      if (!chapters.length) continue;
      section.append(el('h2', '', group));
      for (const chapter of chapters) {
        const a = el('a', 'nav-link');
        a.href = '#/' + chapter.id;
        a.title = chapter.title;
        a.append(icon(chapter.id, 17), el('span', '', labels[chapter.id] || chapter.title));
        if (current?.id === chapter.id) a.setAttribute('aria-current', 'page');
        if (visited.has(chapter.id)) {
          const tick = el('span', 'visited-mark');
          tick.append(icon('check', 13));
          tick.setAttribute('aria-label', '已访问');
          a.append(tick);
        }
        section.append(a);
      }
      fragment.append(section);
    }
    nav.replaceChildren(fragment);
    nav.scrollTop = scroll;
    $('progress-count').replaceChildren(el('b', '', visited.size), ' / ' + MM.chapters.length);
    Object.assign($('progress-bar'), { max: MM.chapters.length, value: visited.size });
  }

  function route() {
    closeMenu();
    let id = location.hash.slice(2) || 'home';
    let chapter = MM.chapters.find(c => c.id === id);
    if (!chapter) {
      chapter = MM.chapters.find(c => c.id === 'home');
      id = chapter.id;
      location.replace('#/home');
    }
    if (current?.id === id) return;
    const main = $('main-content');
    const isSwitch = Boolean(current);
    current?.destroy?.();
    main.querySelectorAll('.mm-chart').forEach(chart => chart.destroy?.());
    current = chapter;
    MM.state.chapter = id;
    visited.add(id);
    try { localStorage.setItem(key, JSON.stringify([...visited])); }
    catch { $('progress-note').textContent = '访问记录仅在本次打开时保存'; }
    navigation();
    const crumbs = $('breadcrumbs');
    const rootLink = el('a', '', '学习实验室');
    rootLink.href = '#/home';
    crumbs.replaceChildren(icon('compass', 16), rootLink, icon('chevron', 11),
      el('span', '', chapter.group), icon('chevron', 11), el('b', '', labels[id] || chapter.title));
    document.title = (labels[id] || chapter.title) + ' · MiniMind 可视化学习实验室';
    main.replaceChildren();
    if (id !== 'home') {
      const heading = el('header', 'chapter-heading');
      const category = el('p', 'chapter-group');
      category.append(icon(chapter.id, 16), chapter.group);
      heading.append(category, el('h1', '', chapter.title), el('p', 'chapter-subtitle', chapter.subtitle));
      main.append(heading);
    }
    // 章节拥有自己的子树，重复渲染实验时不会清掉外层标题。
    const content = el('div', 'chapter-content');
    main.append(content);
    chapter.render(content);
    window.scrollTo(0, 0);
    if (isSwitch) main.focus({ preventScroll: true });
  }

  MM.chapters.sort((a, b) => a.order - b.order);
  MM.registerChapter = chapter => {
    if (MM.chapters.some(c => c.id === chapter.id)) throw new Error('重复的章节编号 ' + chapter.id);
    MM.chapters.push(chapter);
    MM.chapters.sort((a, b) => a.order - b.order);
    navigation();
  };
  const dialog = $('guide-dialog');
  $('guide-button').prepend(icon('glossary', 16));
  $('close-guide').append(icon('close', 18));
  $('guide-button').addEventListener('click', () => dialog.showModal());
  $('close-guide').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', e => { if (e.target === dialog) {
    const r = dialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
  } });
  $('menu-button').append(icon('menu', 19));
  $('menu-button').addEventListener('click', () => {
    const opened = document.body.classList.toggle('show-menu');
    $('menu-button').setAttribute('aria-expanded', String(opened));
  });
  $('chapter-nav').addEventListener('click', e => { if (e.target.closest('a')) closeMenu(); });
  document.querySelector('.skip-link').addEventListener('click', e => { e.preventDefault(); $('main-content').focus(); });
  window.addEventListener('keydown', e => { if (e.key === 'Escape') closeMenu(); });
  window.addEventListener('hashchange', route);
  route();
})();
