/* SPDX-License-Identifier: Apache-2.0 */
(function () {
    const GAP = 6;
    const EDGE = 8;
    const box = document.createElement('div');
    box.className = 'tooltip';
    box.id = 'omlx-tooltip';
    box.setAttribute('role', 'tooltip');
    let owner = null;

    function place() {
        const target = owner.getBoundingClientRect();
        const { width, height } = box.getBoundingClientRect();
        const center = target.left + target.width / 2 - width / 2;
        const below = target.bottom + GAP;
        box.style.left = `${Math.max(EDGE, Math.min(center, window.innerWidth - width - EDGE))}px`;
        box.style.top = `${below + height + EDGE <= window.innerHeight ? below : target.top - GAP - height}px`;
    }

    function hide() {
        owner?.removeAttribute('aria-describedby');
        owner = null;
        box.remove();
    }

    function show(el) {
        if (owner === el && box.textContent === el.dataset.tip) return;
        hide();
        if (!el.dataset.tip) return;
        owner = el;
        box.textContent = el.dataset.tip;
        (el.closest('dialog') || document.body).append(box);
        el.setAttribute('aria-describedby', box.id);
        place();
    }

    const tipOf = event => event.target.closest?.('[data-tip]');
    const isTouch = event => event.pointerType === 'touch';

    document.addEventListener('pointerover', event => {
        if (isTouch(event)) return;
        const el = tipOf(event);
        if (el) show(el);
        else if (owner && !owner.matches(':focus-visible')) hide();
    });
    document.addEventListener('focusin', event => {
        const el = tipOf(event);
        if (el?.matches(':focus-visible')) show(el);
    });
    document.addEventListener('focusout', event => { if (tipOf(event) === owner) hide(); });
    document.addEventListener('pointerup', event => {
        if (!isTouch(event)) return;
        const el = tipOf(event);
        if (!el || owner === el || el.closest('button, a')) hide();
        else show(el);
    });
    document.addEventListener('keydown', event => { if (event.key === 'Escape') hide(); });
    document.addEventListener('scroll', event => { if (event.target.contains(owner)) hide(); }, { capture: true, passive: true });
})();
