import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
import numpy as np

# Create figure with cute cartoon style
fig, ax = plt.subplots(1, 1, figsize=(14, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis('off')

# Colors - cute pastel colors
color_weak = '#FFB6C1'  # Light pink
color_strong = '#87CEEB'  # Sky blue
color_context = '#98FB98'  # Pale green
color_temporal = '#FFD700'  # Gold
color_arrow = '#9370DB'  # Medium purple

# Title
ax.text(5, 11.5, 'Temporal vs Contextual Contrasting', 
        ha='center', va='center', fontsize=20, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFE4E1', edgecolor='#FF69B4', linewidth=2))

# ========== Left Side: Temporal Contrasting ==========
ax.text(2.5, 10, '⏱️ Temporal Contrasting', 
        ha='center', va='center', fontsize=16, fontweight='bold', color='#8B4513')

# View A (Weak Aug) - Time Steps
ax.text(1, 9, 'View A (Weak)', ha='center', fontsize=12, fontweight='bold')
time_steps_a = np.linspace(0.5, 2.5, 5)
for i, t in enumerate(time_steps_a):
    circle = Circle((t, 8.5), 0.15, color=color_weak, ec='black', linewidth=1.5, zorder=3)
    ax.add_patch(circle)
    ax.text(t, 8.5, f't{i+1}', ha='center', va='center', fontsize=8, fontweight='bold')

# Arrow from View A to Context
arrow1 = FancyArrowPatch((2.5, 8.5), (3.5, 7.5),
                        arrowstyle='->', mutation_scale=20, 
                        color=color_arrow, linewidth=2.5, zorder=2)
ax.add_patch(arrow1)
ax.text(3, 8.1, 'Transformer\nExtract Context', ha='center', fontsize=9, 
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# Context Vector c_t
context_box = FancyBboxPatch((3.2, 7.2), 0.6, 0.6,
                            boxstyle='round,pad=0.1', 
                            facecolor=color_context, edgecolor='black', linewidth=2)
ax.add_patch(context_box)
ax.text(3.5, 7.5, 'c_t', ha='center', va='center', fontsize=12, fontweight='bold')

# Arrow from Context to Prediction
arrow2 = FancyArrowPatch((3.8, 7.5), (4.8, 6.5),
                        arrowstyle='->', mutation_scale=20,
                        color=color_arrow, linewidth=2.5, zorder=2)
ax.add_patch(arrow2)
ax.text(4.3, 7.1, 'Predict', ha='center', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# View B (Strong Aug) - Future Time Steps
ax.text(6, 9, 'View B (Strong)', ha='center', fontsize=12, fontweight='bold')
future_steps = np.linspace(5.5, 7.5, 3)
for i, t in enumerate(future_steps):
    circle = Circle((t, 6.5), 0.15, color=color_strong, ec='black', linewidth=1.5, zorder=3)
    ax.add_patch(circle)
    ax.text(t, 6.5, f'f{i+1}', ha='center', va='center', fontsize=8, fontweight='bold')

# Task description
ax.text(4, 5.5, 'Task: Can history of View A\npredict future of View B?', 
        ha='center', fontsize=11, style='italic',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFF8DC', edgecolor='#DAA520', linewidth=2))

# Focus label
ax.text(2.5, 4.5, 'Focus: Local / Time Trends', 
        ha='center', fontsize=11, fontweight='bold', color='#8B4513',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFE4B5', edgecolor='#DAA520', linewidth=1.5))

# ========== Right Side: Contextual Contrasting ==========
ax.text(7.5, 10, '🆚 Contextual Contrasting', 
        ha='center', va='center', fontsize=16, fontweight='bold', color='#8B4513')

# Summary Vector zis (from View A)
summary_box1 = FancyBboxPatch((6.5, 8.2), 0.8, 0.6,
                              boxstyle='round,pad=0.1',
                              facecolor=color_weak, edgecolor='black', linewidth=2)
ax.add_patch(summary_box1)
ax.text(6.9, 8.5, 'zis\n(Summary\nfrom A)', ha='center', va='center', fontsize=10, fontweight='bold')

# Summary Vector zjs (from View B)
summary_box2 = FancyBboxPatch((8.2, 8.2), 0.8, 0.6,
                              boxstyle='round,pad=0.1',
                              facecolor=color_strong, edgecolor='black', linewidth=2)
ax.add_patch(summary_box2)
ax.text(8.6, 8.5, 'zjs\n(Summary\nfrom B)', ha='center', va='center', fontsize=10, fontweight='bold')

# Double arrow between them
arrow3 = FancyArrowPatch((7.3, 8.5), (8.2, 8.5),
                         arrowstyle='<->', mutation_scale=25,
                         color=color_arrow, linewidth=3, zorder=2)
ax.add_patch(arrow3)
ax.text(7.75, 8.9, 'Compare\nSimilarity', ha='center', fontsize=10, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))

# Task description
ax.text(7.5, 7, 'Task: Do View A and View B\nrepresent the same object?', 
        ha='center', fontsize=11, style='italic',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#E6E6FA', edgecolor='#9370DB', linewidth=2))

# Focus label
ax.text(7.5, 4.5, 'Focus: Global / Overall Shape', 
        ha='center', fontsize=11, fontweight='bold', color='#8B4513',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#E6E6FA', edgecolor='#9370DB', linewidth=1.5))

# ========== Bottom: Comparison Table ==========
table_y = 3
table_data = [
    ['', 'Temporal Contrasting', 'Contextual Contrasting'],
    ['Task Type', 'Prediction (Forecasting)', 'Comparison (Similarity)'],
    ['Input', 'Time Steps of views', 'Summary Vector (c_t)'],
    ['Logic', 'Can history predict future?', 'Do views represent same?'],
    ['Focus', 'Local / Time Trends', 'Global / Overall Shape']
]

# Draw table with cute style
cell_width = 2.5
cell_height = 0.6
start_x = 1.5
start_y = table_y

colors_table = ['#FFE4E1', '#FFF8DC', '#E6E6FA']

for i, row in enumerate(table_data):
    for j, cell in enumerate(row):
        x = start_x + j * cell_width
        y = start_y - i * cell_height
        
        # Header row
        if i == 0:
            facecolor = '#FFB6C1' if j == 0 else ('#FFD700' if j == 1 else '#9370DB')
            fontweight = 'bold'
            fontsize = 11
        else:
            facecolor = colors_table[j] if j > 0 else '#F0F0F0'
            fontweight = 'normal' if j == 0 else 'normal'
            fontsize = 10
        
        rect = FancyBboxPatch((x - cell_width/2, y - cell_height/2), 
                              cell_width, cell_height,
                              boxstyle='round,pad=0.05',
                              facecolor=facecolor, edgecolor='black', linewidth=1)
        ax.add_patch(rect)
        ax.text(x, y, cell, ha='center', va='center', 
               fontsize=fontsize, fontweight=fontweight)

# Add cute emoji decorations
ax.text(0.5, 2, '📊', fontsize=30, ha='center')
ax.text(9.5, 2, '🎯', fontsize=30, ha='center')

plt.tight_layout()
plt.savefig('temporal_contextual_comparison.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("✅ Image saved as 'temporal_contextual_comparison.png'")
plt.close()
