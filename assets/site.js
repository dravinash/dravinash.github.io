{
  const root = document.documentElement;
  const darkQuery = window.matchMedia('(prefers-color-scheme: dark)');
  const current = () => root.dataset.theme || (darkQuery.matches ? 'dark' : 'light');

  const label = (btn) => {
    const next = current() === 'dark' ? 'light' : 'dark';
    btn.setAttribute('aria-label', 'Switch to ' + next + ' mode');
    btn.title = 'Switch to ' + next + ' mode';
  };

  for (const btn of document.querySelectorAll('.theme-toggle')) {
    label(btn);
    btn.addEventListener('click', () => {
      const next = current() === 'dark' ? 'light' : 'dark';
      root.dataset.theme = next;
      try { localStorage.setItem('theme', next); } catch (e) {}
      label(btn);
    });
  }

  // Video switcher on post pages: buttons carry data-src, data-poster, data-track.
  const video = document.querySelector('.player video');
  if (video) {
    const tabs = document.querySelectorAll('.player .tab');
    for (const tab of tabs) {
      tab.addEventListener('click', () => {
        for (const t of tabs) t.setAttribute('aria-pressed', String(t === tab));
        video.pause();
        video.poster = tab.dataset.poster;
        video.src = tab.dataset.src;
        const track = video.querySelector('track');
        if (track) track.src = tab.dataset.track;
        video.load();
      });
    }
  }

  // Song switcher on poetry pages: same data-src pattern, for an <audio> element.
  const audio = document.querySelector('.song audio');
  if (audio) {
    const tabs = document.querySelectorAll('.song .tab');
    for (const tab of tabs) {
      tab.addEventListener('click', () => {
        for (const t of tabs) t.setAttribute('aria-pressed', String(t === tab));
        const playing = !audio.paused;
        audio.src = tab.dataset.src;
        audio.load();
        if (playing) audio.play().catch(() => {});
      });
    }
  }

  const year = document.getElementById('year');
  if (year) year.textContent = String(new Date().getFullYear());
}
