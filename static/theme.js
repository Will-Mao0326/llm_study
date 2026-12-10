// Theme switcher — runs immediately to avoid FOUC
(function() {
  var saved = localStorage.getItem('theme') || 'light';
  document.documentElement.setAttribute('data-theme', saved);
})();

// Inject toggle after DOM ready
document.addEventListener('DOMContentLoaded', function() {
  var nav = document.querySelector('.nav');

  var el;
  if (nav) {
    // Merge into the top nav bar as the right-most text tab
    el = document.createElement('a');
    el.className = 'in-nav';
    el.href = 'javascript:void(0)';
  } else {
    // Fallback: fixed text label in the top-right corner
    el = document.createElement('button');
    if (document.querySelector('.ctrls')) {
      document.body.classList.add('has-ctrls');
    }
  }
  el.id = 'theme-toggle';
  el.setAttribute('aria-label', '切换白天/夜间模式');
  el.textContent = getLabel();
  el.onclick = toggle;

  (nav || document.body).appendChild(el);

  function toggle() {
    var current = document.documentElement.getAttribute('data-theme');
    var next = current === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('theme', next);
    el.textContent = getLabel();
  }

  function getLabel() {
    var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    return isDark ? '☀️ 日间' : '🌙 夜间';
  }
});
