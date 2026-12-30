# CollabChat design system

The tokens live in `frontend/src/index.css`, and the shared controls in `frontend/src/components/ui.tsx`. Use those rather than new colors or one-off controls. `tokens.css` only points there.

## Character
A quiet macOS tool in the manner of LM Studio: neutral graphite, thin lines, system fonts, dense but readable. The user's text and the model's text are the loudest things on the screen.

## Color
Color carries meaning, never decoration.

| Token | Dark | Light | Use |
|---|---|---|---|
| `bg` / `sidebar` / `card` / `hover` | `#1c1c1e` / `#161618` / `#242427` / `#2f2f33` | `#ffffff` / `#f3f3f5` / `#f8f8fa` / `#e9e9ed` | Surfaces |
| `line` / `line-strong` | `#323237` / `#48484f` | `#dedee3` / `#bdbdc6` | Dividers / control borders |
| `fg` / `dim` | `#ededf0` / `#a0a0a9` | `#1d1d1f` / `#62626b` | Text / secondary text |
| `accent` | `#3b7ff5` | `#1f68e6` | The one main action, selection, focus |
| `ok` | `#3fbf6f` | `#1c7f41` | Running, fits, done |
| `warn` / `bad` | `#e0a33a` / `#f0635c` | `#9a6200` / `#c9302c` | Needs attention / failed or destructive |

## Type and size
- System font at 13 px; chat text 14 px; page titles 18 px semibold; notes 11 to 12 px. Monospace only for code, addresses and logs.
- Controls are 28 px high with a 6 px radius. Cards have an 8 px radius and no shadow. Only dialogs cast a shadow.

## Behavior
- At most one blue button per view.
- Say what happens and what it costs before starting a VM. Confirm before anything that deletes or stops.
- Long work shows its step, and a percentage when one is known. Errors give the cause and the next step.
- Words are plain English in sentence case. Every icon button has a label for screen readers and a tooltip.
- Everything works with the keyboard. Motion is short and follows "reduce motion".
