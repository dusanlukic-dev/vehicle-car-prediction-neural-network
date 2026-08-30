"""
Generisanje dijagrama arhitekture neuronske mreze CarPriceNN.

Skripta NE dira notebook `predikcija_cene_automobila.ipynb` — sve dimenzije su
prepisane iz definicije klase `CarPriceNN` i iz ispisa `print(model)` u notebook-u:

    CarPriceNN(
      (make_embedding): Embedding(25, 8)
      (model_embedding): Embedding(105, 16)
      (fc): Sequential(
        (0): Linear(in_features=61, out_features=64, bias=True)
        (1): ReLU()
        (2): Dropout(p=0.2, inplace=False)
        (3): Linear(in_features=64, out_features=32, bias=True)
        (4): ReLU()
        (5): Dropout(p=0.2, inplace=False)
        (6): Linear(in_features=32, out_features=1, bias=True)
      )
    )

Pokretanje:
    python arhitektura_mreze.py
Rezultat:
    arhitektura_mreze.png
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

# --- tacne dimenzije iz notebook-a ---
MAKE_CARDINALITY = 25       # n_make  = df['make_encoded'].nunique()
MODEL_CARDINALITY = 105     # n_models = df['model_encoded'].nunique()
MAKE_EMB_DIM = 8            # make_emb_dim
MODEL_EMB_DIM = 16          # model_emb_dim
N_NUMERIC = 37              # X_num_train.shape[1]
INPUT_DIM = MAKE_EMB_DIM + MODEL_EMB_DIM + N_NUMERIC   # = 61
HIDDEN1 = 64
HIDDEN2 = 32
OUTPUT_DIM = 1
DROPOUT = 0.2

MAX_DOTS = 11               # koliko krugova stvarno crtamo po sloju (ostalo je "...")

C_INPUT = '#2c6fbb'
C_HIDDEN = '#c0392b'
C_OUTPUT = '#1e8449'
C_EMB_MAKE = '#7d3c98'
C_EMB_MODEL = '#b7950b'
C_EDGE = '#b9c2cc'


def layer_ys(count, y_center=0.0, span=6.2):
    """Y koordinate krugova jednog sloja (sa prekidom u sredini ako je sloj velik)."""
    n_drawn = min(count, MAX_DOTS)
    if n_drawn == 1:
        return [y_center], False
    step = span / (n_drawn - 1)
    ys = [y_center + span / 2 - i * step for i in range(n_drawn)]
    return ys, count > MAX_DOTS


def draw_layer(ax, x, count, color, span=6.2, radius=0.17):
    ys, truncated = layer_ys(count, span=span)
    if truncated:
        mid = len(ys) // 2
        ax.text(x, ys[mid], '⋮', ha='center', va='center', fontsize=17, color=color)
        drawn = [y for i, y in enumerate(ys) if i != mid]
    else:
        drawn = ys
    for y in drawn:
        ax.add_patch(Circle((x, y), radius, facecolor='white', edgecolor=color,
                            linewidth=1.6, zorder=3))
    return drawn


def connect(ax, xs_from, ys_from, xs_to, ys_to, alpha=0.35, lw=0.5):
    for y1 in ys_from:
        for y2 in ys_to:
            ax.plot([xs_from, xs_to], [y1, y2], color=C_EDGE, lw=lw,
                    alpha=alpha, zorder=1)


def box(ax, x, y, w, h, text, color, fontsize=9.5, text_color='#1b2733'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle='round,pad=0.12,rounding_size=0.18',
                                facecolor=color, edgecolor='none', alpha=0.16, zorder=2))
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=text_color, zorder=4, linespacing=1.5)


def arrow(ax, x1, y1, x2, y2, color='#5a6673'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=13, color=color, lw=1.3, zorder=2))


fig, ax = plt.subplots(figsize=(15.5, 9.2))
ax.set_xlim(-0.6, 15.4)
ax.set_ylim(-5.4, 5.6)
ax.axis('off')

# ---------------------------------------------------------------- ulazi (sirovi)
box(ax, 1.05, 2.55, 2.0, 1.05,
    f"make\n(indeks 0–{MAKE_CARDINALITY - 1})", C_EMB_MAKE)
box(ax, 1.05, 0.75, 2.0, 1.05,
    f"model\n(indeks 0–{MODEL_CARDINALITY - 1})", C_EMB_MODEL)
box(ax, 1.05, -2.15, 2.4, 2.35,
    "numeričke / binarne\n/ one-hot kolone\n"
    f"({N_NUMERIC} kolona,\nRobustScaler)", C_INPUT)

# ---------------------------------------------------------------- embedding slojevi
box(ax, 4.0, 2.55, 2.5, 1.05,
    f"nn.Embedding({MAKE_CARDINALITY}, {MAKE_EMB_DIM})\n→ {MAKE_EMB_DIM} dimenzija", C_EMB_MAKE)
box(ax, 4.0, 0.75, 2.5, 1.05,
    f"nn.Embedding({MODEL_CARDINALITY}, {MODEL_EMB_DIM})\n→ {MODEL_EMB_DIM} dimenzija", C_EMB_MODEL)

arrow(ax, 2.1, 2.55, 2.72, 2.55, C_EMB_MAKE)
arrow(ax, 2.1, 0.75, 2.72, 0.75, C_EMB_MODEL)

# ---------------------------------------------------------------- ulazni sloj (concat)
x_in = 7.2
ax.text(x_in, 4.55, 'ULAZNI SLOJ', ha='center', fontsize=11, fontweight='bold',
        color='#1b2733')
ax.text(x_in, 4.05, f'torch.cat → {INPUT_DIM} neurona', ha='center', fontsize=10,
        color=C_INPUT, fontweight='bold')
ys_in = draw_layer(ax, x_in, INPUT_DIM, C_INPUT, span=7.6)

arrow(ax, 5.3, 2.55, 6.75, 2.35, C_EMB_MAKE)
arrow(ax, 5.3, 0.75, 6.75, 0.65, C_EMB_MODEL)
arrow(ax, 2.3, -2.15, 6.75, -1.9, C_INPUT)

ax.text(x_in, -4.35,
        f'{MAKE_EMB_DIM} (make emb.)  +  {MODEL_EMB_DIM} (model emb.)  '
        f'+  {N_NUMERIC} (num./bin.)  =  {INPUT_DIM}',
        ha='center', fontsize=9.5, color='#5a6673')

# ---------------------------------------------------------------- skriveni slojevi
x_h1, x_h2, x_out = 10.0, 12.4, 14.6

ax.text(x_h1, 4.55, 'SKRIVENI SLOJ 1', ha='center', fontsize=11, fontweight='bold',
        color='#1b2733')
ax.text(x_h1, 4.05, f'Linear({INPUT_DIM} → {HIDDEN1})', ha='center', fontsize=10,
        color=C_HIDDEN, fontweight='bold')
ys_h1 = draw_layer(ax, x_h1, HIDDEN1, C_HIDDEN, span=6.4)
ax.text(x_h1, -4.0, f'ReLU\nDropout(p={DROPOUT})', ha='center', fontsize=9,
        color='#5a6673', linespacing=1.5)

ax.text(x_h2, 4.55, 'SKRIVENI SLOJ 2', ha='center', fontsize=11, fontweight='bold',
        color='#1b2733')
ax.text(x_h2, 4.05, f'Linear({HIDDEN1} → {HIDDEN2})', ha='center', fontsize=10,
        color=C_HIDDEN, fontweight='bold')
ys_h2 = draw_layer(ax, x_h2, HIDDEN2, C_HIDDEN, span=5.0)
ax.text(x_h2, -4.0, f'ReLU\nDropout(p={DROPOUT})', ha='center', fontsize=9,
        color='#5a6673', linespacing=1.5)

# ---------------------------------------------------------------- izlazni sloj
ax.text(x_out, 4.55, 'IZLAZ', ha='center', fontsize=11, fontweight='bold',
        color='#1b2733')
ax.text(x_out, 4.05, f'Linear({HIDDEN2} → {OUTPUT_DIM})', ha='center', fontsize=10,
        color=C_OUTPUT, fontweight='bold')
ys_out = draw_layer(ax, x_out, OUTPUT_DIM, C_OUTPUT, radius=0.21)
ax.text(x_out, -0.85, 'predviđena\ncena ($)', ha='center', fontsize=9.5,
        color=C_OUTPUT, linespacing=1.5)
ax.text(x_out, -4.0, 'bez aktivacije\n(regresija)', ha='center', fontsize=9,
        color='#5a6673', linespacing=1.5)

connect(ax, x_in, ys_in, x_h1, ys_h1, alpha=0.22, lw=0.4)
connect(ax, x_h1, ys_h1, x_h2, ys_h2, alpha=0.22, lw=0.4)
connect(ax, x_h2, ys_h2, x_out, ys_out, alpha=0.55, lw=0.6)

# ---------------------------------------------------------------- naslov i footer
n_params = (MAKE_CARDINALITY * MAKE_EMB_DIM + MODEL_CARDINALITY * MODEL_EMB_DIM
            + (INPUT_DIM * HIDDEN1 + HIDDEN1)
            + (HIDDEN1 * HIDDEN2 + HIDDEN2)
            + (HIDDEN2 * OUTPUT_DIM + OUTPUT_DIM))

fig.suptitle('CarPriceNN — arhitektura mreže za predikciju cene automobila',
             fontsize=15, fontweight='bold', color='#111a22', y=0.975)
ax.text(7.4, -5.15,
        f'Loss: nn.MSELoss()   |   Optimizator: Adam(lr=0.001)   |   '
        f'batch_size = 1024   |   ukupno parametara: {n_params:,}'.replace(',', '.'),
        ha='center', fontsize=9.5, color='#5a6673')
ax.text(7.4, 5.35,
        'Prikazan je podskup neurona po sloju (⋮ = preskočeni neuroni); '
        'iznad svakog sloja je TAČAN broj iz koda',
        ha='center', fontsize=8.5, color='#8a949e', style='italic')

plt.tight_layout(rect=(0, 0, 1, 0.955))
plt.savefig('arhitektura_mreze.png', dpi=170, bbox_inches='tight', facecolor='white')
print('Sacuvano: arhitektura_mreze.png')
print(f'Ulazni sloj: {MAKE_EMB_DIM} + {MODEL_EMB_DIM} + {N_NUMERIC} = {INPUT_DIM} neurona')
print(f'Ukupno parametara: {n_params:,}')
