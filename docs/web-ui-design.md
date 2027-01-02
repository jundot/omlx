# Web UI style book

One job, one component. One property, one short scale. This book covers every page of `apps/omlx-web/omlx_web`: login, dashboard, chat. `tests/test_admin_accessibility.py` fails when a template leaves a scale. After a change, rebuild with `make web`; a CSS-only change can use `cd apps/omlx-web && python build_css.py`.

## Scales

| Property | Steps | Notes |
|---|---|---|
| Type | 10/16, 12/16, 14/20, 16/24, 18/28, 24/32, 32/40 px | `text-caption` `text-xs` `text-sm` `text-base` `text-lg` `text-2xl` `text-display`. `text-display` is only for the Serving Stats figures, from `lg`. Line heights sit on a 4px grid, so no `leading-*`. 16px is for markdown headings and touch input |
| Weight | 400, 500, 600 | Body, controls and labels, headings |
| Tracking | 0, `tight` from 18px, `wider` on uppercase | |
| Text color | `neutral-900`, `neutral-600`, `neutral-500` | Primary, secondary, tertiary. Chat uses `text-fg`, `-secondary`, `-tertiary` |
| Radius | 4, 8, 12, 16, full | Tooltip and code, control, panel and menu, card and dialog, button and badge |
| Gap | 2, 4, 6, 8, 12, 16, 24, 32 px | 6 only between a small icon and its text |
| Control height | 28, 36 px | Buttons, fields and tab rows line up in one row |
| Icon | 12, 14, 16, 20 px | Badge, small control, control, tile. A logo that fills its box differently gets an `optical` factor in `_applications.html`, so all of them draw about 25px wide |
| Opacity | 50 | Disabled. Nothing else is faded |
| Shadow | `sm`, `lg`, `2xl` | Raised, menu, dialog |
| Motion | 150ms, 300ms for a meter | Color, opacity and transform only. Content never animates in, so a saved chat or a tab appears at once |

## Components

Defined in `apps/omlx-web/src/input.css` under `@layer components`, so a layout utility on the element always wins. Do not restate their padding, size, radius or color. Add a new component name to `blocklist` in `tailwind.config.js`: Tailwind reads `!name` in a script as an important class.

| Job | Class |
|---|---|
| Do something | `btn`, with `btn--primary`, `btn--secondary` or `btn--danger`; `btn--sm` inside a card, a table or a toolbar. One primary button per card |
| Do something, icon only | `icon-btn`, `icon-btn--sm` beside text, `icon-btn--xs` in the request rows of Active Models, `icon-btn--danger`; `icon-btn--quiet` for an action that repeats on every row, `icon-btn--float` over scrolling content |
| Pick one of a few | `segmented`, `segmented--sm`; `segmented__item`, `segmented__item--active`. The same control draws the sub-tabs, and `segmented--menus` is its pill form for the navbar |
| Turn on or off | `<button role="switch" class="switch" :aria-checked="...">`. State comes from `aria-checked`; `switch--danger` opens a security risk |
| Pick from many, or type | `field`, `field--sm` on `input`, `select`, `textarea` |
| Mark a wrong value | `aria-invalid` on the `field`, with the reason in red below it |
| Set an amount | `<input type="range" class="slider">` |
| Pick one per list | `radio` with `aria-checked` |
| Open a list of actions | `menu`, `menu__item`, `menu__item--active`, `menu__item--danger`; `menu--hover` on a menu that opens on hover, so the pointer can cross the gap to it |
| Group content | `card`, `card__head`, `eyebrow` |
| Go somewhere | `text-link` |
| Load or unload a model | `ui.model_status`, drawn with `model-status` in every state |
| Name a state | `badge` with `bg-<tone>-50 text-<tone>-700 border-<tone>-200` |
| Show progress | `meter`, `meter__fill`. Neutral unless the color states a problem. The cache gauges are amber |
| Wait | `spinner`, `spinner--sm`, `spinner--lg` |
| Explain | `data-tip` on the element, or `{{ ui.hint(t('key')) }}` after a label |
| Show on hover | `reveal` inside `group`. Always visible where there is no hover |

## Behavior

- Explanations go behind `ui.hint`. The surface keeps labels, values, warnings, errors and empty states. A finger cannot open a tooltip inside a button, so text that only a button explains stays visible.
- Only the navbar and the section list stay in place while a page scrolls. The sub-tabs scroll away, and switching to another screen starts it at the top.
- A control that shows text is named by that text. `aria-label` is only for controls with an icon alone.
- A state class such as `btn--primary` comes after the resting variant in `input.css`, so it wins when both are present. The base hover rules sit in `:where()`, so a state color such as `text-green-700` stays while the pointer is on the button.
- Only running text wraps. Buttons, tabs, labels, badges and table heads stay on one line (an app name under its tile may take two); a tab row slides when it does not fit, and `ui.segmented` keeps the selected tab in view.
- Every control answers hover and `:focus-visible`. Small controls get a 44px target on touch.
- Color means state: green running or done, blue working, amber attention, red failed or destructive. Parameters and capabilities are neutral.
- The screen says what is true now. A waiting task shows no speed and no time left.
- Numbers use `formatServingCount` (counts), `number` in `usage.js` (Usage History, `12.9K`), `formatTokenCount` (tokens, `K` and `M`), `formatTokenSpeed` (`2,874.3 tok/s`), `formatSizeBytes` (`31.2 GB`) and `formatDurationShort` (`1m 4s`).

## Colors

The palette and the light semantic colors are defined in `apps/omlx-web/omlx_web/static/css/theme.css`, which `base.html` loads before `tailwind.css`. The neutral utility channels follow the theme on every page, and the semantic tokens draw the same neutral gray. `dashboard.css` holds dashboard layout only.

- Palette entries are named `--palette-<family>-<step>` and hold `R G B` channels, so both `rgb(var(--palette-blue-500))` and `rgb(var(--palette-blue-500) / 0.2)` work.
- Semantic tokens name a role and point at the palette: `--bg-primary`, `--bg-secondary`, `--bg-tertiary`, `--text-primary` ... `--text-muted`, `--border-faint`, `--border-normal`, `--code-bg`, `--link-color`, `--btn-primary*`, `--switch-on`, `--text-danger`, `--bg-danger-hover`, `--overlay`, `--timeline-accent`, `--focus-ring-color`, and `--text-success` (an alias of `--success-text`). `--bg-danger-hover` and `--overlay` are role tokens but are not editable in Theme Settings.
- The status roles are `--success`, `--warning`, `--danger` and `--info`, each with `-soft`, `-line` and `-text` values. `status.css` maps the green, amber, red and blue utilities to a per-step channel (`--<role>-bg-<step>`, `--<role>-fg-<step>`, `--<role>-bd-<step>`); a step without a channel keeps the palette value. When a role is overridden, `custom_theme.js` recomputes the ladder and derives the badge shades and the memory-meter stops.
- `[data-theme="dark"]` in `theme.css` gives the dark values of the semantic tokens and switches `color-scheme`. The chat page uses the semantic utilities `bg-surface`, `bg-surface-alt`, `bg-surface-muted`, `text-fg`, `text-fg-secondary`, `text-fg-tertiary`, `text-fg-muted`, `border-line`, `border-line-strong`, `bg-accent`, `text-accent-fg` and `hover:bg-danger-bg`; `bg-code` is used in the dashboard settings.
- Only these neutral utilities resolve through the `*-scale-*` channels: `bg-white`, `bg-neutral-50/100/200`, `border-neutral-100/200/300` (and the matching `divide-*`), the `from-`, `via-` and `to-neutral-50/100` gradient stops, and `text-neutral-300` through `text-neutral-900`. `bg-neutral-300` and above are fixed palette values. `tailwind.config.js` maps the 16 Tailwind hue families plus `white` and `black`; `slate`, `zinc`, `stone`, `yellow`, `lime` and `fuchsia` are not mapped and keep Tailwind's defaults.
- Families outside Tailwind's palette: `night-*` (dark mode surfaces and text), `signal-red-*` (the readability red), `mid-gray` (empty cells in the usage strip), and the non-standard `zinc-450` step used by the dark channels.

Where to use what:

| Place | Use |
|---|---|
| Dashboard and login templates | Tailwind color utilities (`text-neutral-500`, `bg-amber-50`) |
| Chat templates | Semantic utilities (`bg-surface`, `text-fg-secondary`, `border-line`, `bg-accent`) |
| Stylesheets | Semantic tokens, or palette entries for one-off marks |
| Styles built in JS | `rgb(var(--palette-x) / alpha)` |

Do not write hex or `rgb()` literals outside `theme.css`. The exceptions: the Enhanced Readability block in `base.html`, whose selectors match inline style text; the native select chevron data URI in `theme.css`, which cannot read a variable and must be edited in both theme blocks; the switch knob in the Preview canvas (`#ffffff`, white by design); the `#000000` token-resolution fallback; the example JSON in the Theme Settings placeholder; and the `#fff` and `#000` mixing endpoints in the badge and step ladder that `custom_theme.js` generates from a status color.

Dialog scrims use `--overlay` through `.modal-scrim`. Chat code blocks use `static/css/hljs-theme.css`; give code the `-text` and `text-*` tokens, because the plain status roles are fills and drop to 2:1 on `--code-bg` in light mode.

### Danger text

A warning block uses the first two steps below, so it reads as one level of emphasis instead of three shades of red:

| Step | Use |
|---|---|
| `text-red-700` | Text on `bg-red-50`: 5.9:1, where 600 drops to 4.41:1 |
| `text-red-600` | Its supporting text, and inline error strings. 4.83:1 on white, so it clears the 4.5:1 text floor at 12px |
| `text-red-500` | Accents only: hover, borders, rings, icons. As text at 12–14px it is 3.76:1 on white, under the 4.5:1 floor |

These steps are the danger role: `status.css` resolves `text-red-500/600/700` through `--danger-fg-*`, so a custom danger color moves them together.

## Custom theme

`ui.custom_theme` stores per-theme token overrides (`{"light": {"bg-primary": "#..."}, "dark": {...}}`), and `static/js/custom_theme.js` paints them before first paint. Two lists own the contract: `GROUPS` holds the 22 tokens the editor exposes, and `DERIVED` holds the 12 badge shades computed from the four status roles; `CHANNELS` binds the neutral utility channels to their token. `--text-success` follows `--success-text` and is not edited directly.

`CONTRAST_RULES` uses 4.5:1 for `text-primary`, `text-secondary`, `link-color`, `btn-primary-text` and the four `<role>-text` values; 3:1 for `text-tertiary`, `text-danger`, `focus-ring-color`, `switch-on` and `timeline-accent`; muted text and borders have no floor, because the stock theme draws them below 3:1. The editor disables Apply while a rule fails, names the failing pairs and outlines the fields to change.

Column chrome never reads the draft, so editing a surface token does not flip a column. Clicking a part of the Preview focuses its input, so every part must be registered in `theme_preview.js` `hit()`.

The server checks only the shape: `#rrggbb` (six digits), a token name matching `[a-z][a-z0-9-]{0,47}`, and at most 64 entries per mode. Contrast is the editor's job.

The editor's light and dark columns follow the theme in use (chrome only); each swatch and hex field still shows that mode's own value, so a dark session no longer has a white column in the middle of the page.

### How the dark draft is generated

**Generate dark from light** fills the dark column from the light one in OKLCH (`darkFromLight` in `custom_theme.js`). It only edits the draft, so Apply still runs the contrast check. The constants are calibrated so the stock light palette lands close to the stock dark one.

1. Neutrals invert their lightness (`1 - L`) through `NEUTRAL_CURVE`, keep their hue and cap chroma at 0.012. The switch ON track stops at L 0.72 because its knob stays white.
2. Status fills keep their color unless darker than L 0.62; links, the accent and danger text are lifted to at least L 0.71.
3. A color outside sRGB loses chroma until it fits.
4. A foreground below its contrast floor steps its lightness away from its backgrounds until it passes.

The Preview header's Save as image button writes both modes, every editable token's English name and exact hex, and the same token→hex map as JSON in an `omlx-theme` `tEXt` chunk. The table lists the 22 `GROUPS` tokens; the JSON contains only those tokens, not the derived values or the labels. The image is English-only so it can be handed to an agent or shared outside the dashboard. `theme_preview.js` draws the preview card for both: the Preview canvases in the UI language, the image with its fixed English labels, so the two never drift apart.

### Adding a token

1. `theme.css`: light in `:root`, dark in `[data-theme="dark"]`.
2. `tailwind.config.js` if it needs a utility; rebuild with `make web`.
3. `GROUPS`, or `DERIVED` / `CHANNELS` when it is derived or drives a neutral channel.
4. `CONTRAST_RULES` when it carries text or controls; `ACCENT_MIN_L` when it is an accent.
5. `i18n/en.json`: `settings.theme.token.<id>` and, for a new group, `settings.theme.group.<id>`; the other locales follow.
6. `theme_preview.js`: `TOKEN_LABELS`, the drawing and its `hit()` box.
