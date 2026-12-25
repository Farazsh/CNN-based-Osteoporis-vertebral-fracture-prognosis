from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
d=Document()
s=d.sections[0];s.page_height=Cm(29.7);s.page_width=Cm(21);s.left_margin=s.right_margin=Cm(2);s.top_margin=s.bottom_margin=Cm(1.9)
s.header.paragraphs[0].text='MrOS     /     VERTEBRAL FRACTURE PROGNOSIS                                         EXPERIMENT PLAN'
s.footer.paragraphs[0].text='Frozen BYOL SE-ResNet50     •     Exploratory development study     •     22 December 2026'
d.styles['Normal'].font.size=Pt(11)
def h(t):d.add_heading(t,2)
p=d.add_paragraph
d.add_heading('Clinical-guided multiscale attention',0)
p('Does learning how to weight CT regions, feature scales and vertebrae improve ten-year fracture ranking? Does random vertebra removal during training reduce the loss of performance when only one vertebra is available?')
h('Data and clinical representation')
p('Keep the v8 participant folds fixed. MrOS-Full includes 3,654 men and 92 IF10SQ1 events. Cap follow-up at 3,653 days. Binary AUROC uses the original 2,549 MrOS-CNN participants. No hidden test evaluation. Use training-only imputation and standardization.')
p('Embed age, BMI, vertebral SQ grade, hip history, wrist or forearm history, diabetes, cardiac disease, osteoporosis medication, weekly drinks and smoking separately for clinical queries. Include a direct clinical pathway in multimodal models.')
h('Controlled architecture comparisons')
rows=['Clinical linear Cox baseline','CT only, global mean pooling within each scale','Global CT pooling and clinical concatenation','Image-only attention MIL followed by clinical concatenation','Clinical cross-attention on Layer 2 only','Clinical cross-attention on Layer 3 only','Flat clinical cross-attention across both layers and levels','Learned scale weights and equal available vertebra weights','Equal scale weights and learned vertebra weights','Learned scale and vertebra weights','Full hierarchy plus random single-vertebra removal']
table=d.add_table(rows=0,cols=2);table.style='Light Shading Accent 1'
for i,r in enumerate(['Architecture']+rows):
 a,b=table.add_row().cells;a.text=f'A{i}' if i else 'ID';b.text=r
for i,w in enumerate([2,15]):
 table.columns[i].width=Cm(w)
 for c in table.columns[i].cells:c.width=Cm(w)
h('Spatial representation')
p('Use the frozen BYOL Layer 2 and 3 caches with grids of 6³ and 3³ per patch. Share scale-specific projections between L1 and L2. Add grid coordinates and vertebral identity. In A8–A11, attend to locations within a level and scale, then combine scales within each level, then levels within each clinical query. Combine queries before the Cox head.')
d.add_page_break()
d.add_heading('Optimization and evaluation',0)
h('1    Hierarchical search')
p('Run 32 Optuna TPE trials on the full hierarchy, including dropout rates 0, 0.1, 0.2 and 0.3. Search embedding width 4, 8, 16 or 32, one or two heads, AdamW learning rate 0.0002–0.005, weight decay 0.001–0.2, output dropout 0.1–0.5, image channel dropout 0–0.3, optional image normalization and mean or learned clinical aggregation.')
p('Rank candidates by the equally weighted mean of validation binary AUROC and Harrell’s C across four folds. Use the best positive-dropout configuration as the matched A11 reference. For A10 change only vertebral dropout to zero. Retain the same applicable settings for all controlled comparisons.')
h('2    Matched ablations and competitor searches')
p('Run A1–A11 using seeds 42, 123 and 2026. Refit both single-scale controls. Rank A3–A9 by mean combined score over seeds and folds. Tune the two strongest competing architectures separately for 16 trials each, with natural masking and no artificial removal. Use seed 42 for searches. Total budget is 97 four-fold configurations or 388 fits.')
h('3    Logging and early stopping')
p('One optimizer update per epoch uses all training risk sets and the Efron Cox loss. Record the stochastic objective and post-update training and validation loss, AUROC and Harrell’s C without dropout. Use the earliest maximum validation binary AUROC, patience 12 and a 100-epoch cap. Save the selected weights, predictions and learning curves. Reload each checkpoint to verify its scores.')
h('4    Missing vertebrae and interpretation')
p('Mask missing levels and always retain one observed vertebra. Apply random removal only to complete pairs in training. Evaluate natural availability, 3,499 complete pairs, their simulated L1-only and L2-only inputs and the 155 naturally incomplete cases. Report denominators and leave undefined scores blank. Use matched participants to quantify losses.')
p('For the proposed model, evaluate clinical permutation importance and inspect attention weights and stability. Spatial maps represent grid locations, not verified anatomical landmarks. Selection and evaluation reuse the same folds. Treat all estimates as exploratory.')
d.save('MrOS_attention_plan.docx')
