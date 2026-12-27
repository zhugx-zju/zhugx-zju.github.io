(function () {
  var STORAGE_KEY = 'doc-lang-pref';

  function normalizeLang(val) {
    if (!val) return null;
    val = String(val).toLowerCase();
    if (val === 'zh' || val === 'zh-cn' || val === 'cn') return 'zh';
    if (val === 'en' || val === 'en-us') return 'en';
    return null;
  }

  function getInitialLang() {
    var params = new URLSearchParams(window.location.search);
    var fromUrl = normalizeLang(params.get('lang'));
    if (fromUrl) return fromUrl;
    try {
      var saved = normalizeLang(window.localStorage.getItem(STORAGE_KEY));
      if (saved) return saved;
    } catch (e) {}
    return normalizeLang(document.body.getAttribute('data-default-lang')) || 'en';
  }

  function applyLang(lang, persist) {
    document.body.setAttribute('data-lang', lang);
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    var titleAttr = lang === 'zh' ? 'data-title-zh' : 'data-title-en';
    var nextTitle = document.body.getAttribute(titleAttr);
    if (nextTitle) document.title = nextTitle;

    var buttons = document.querySelectorAll('[data-set-lang]');
    for (var i = 0; i < buttons.length; i++) {
      var btn = buttons[i];
      var active = btn.getAttribute('data-set-lang') === lang;
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }

    if (persist) {
      try {
        window.localStorage.setItem(STORAGE_KEY, lang);
      } catch (e) {}
    }
  }

  applyLang(getInitialLang(), false);

  document.addEventListener('click', function (e) {
    var btn = e.target.closest ? e.target.closest('[data-set-lang]') : null;
    if (!btn) return;
    var lang = normalizeLang(btn.getAttribute('data-set-lang'));
    if (lang) applyLang(lang, true);
  });
})();
