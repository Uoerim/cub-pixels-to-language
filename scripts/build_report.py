import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M2 = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results_m2")
M1 = ROOT / "outputs/verification/drive/downloaded"
OUT = ROOT / "outputs/report"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def img(path, caption, width=100):
    path = Path(path)
    if not path.exists():
        return f"<p class='missing'>[figure not produced: {path.name}]</p>"
    data = base64.b64encode(path.read_bytes()).decode()
    return f"<figure style='width:{width}%'><img src='data:image/png;base64,{data}'><figcaption>{caption}</figcaption></figure>"


def table(header, rows):
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def f(x, d=2):
    return f"{x:.{d}f}"


def history(path):
    return load(path) if Path(path).exists() else []


def main():
    color_runs = {"color_unet": "Classifier encoder, stem+layer1 frozen (main)", "color_unet_frozen": "Classifier encoder, fully frozen",
                  "color_unet_imagenet": "ImageNet encoder, stem+layer1 frozen"}
    color = {k: load(M2 / f"outputs/colorization/{k}/evaluation/test/metrics.json") for k in color_runs}
    color_hist = {k: history(M2 / f"outputs/colorization/{k}/logs/{k}/history.json") for k in color_runs}
    cap_runs = {"transformer": "caption_transformer", "lstm": "caption_lstm"}
    cap = {k: load(M2 / f"outputs/captioning/{k}/evaluation/test/metrics.json") for k in cap_runs}
    cap_hist = {k: history(M2 / f"outputs/captioning/{k}/logs/{v}/history.json") for k, v in cap_runs.items()}
    base = load(M2 / "outputs/captioning/baselines/metrics_test.json")
    gray = color["color_unet"]["metrics"]["grayscale_baseline"]
    best_color = max(color, key=lambda k: max(r["val_psnr"] for r in color_hist[k]))
    best_cap = max(cap, key=lambda k: max(r["val_bleu4"] for r in cap_hist[k]))
    imagenet_test = color["color_unet_imagenet"]["metrics"]["model"]["psnr"]
    uniq = {k: cap[k]["unique_captions"] for k in cap}
    demos = sorted((M2 / "outputs/demo").glob("*_demo.png"))
    preds = load(M2 / f"outputs/captioning/{best_cap}/evaluation/test/predictions.json")

    color_rows = [[color_runs[k], f(v["metrics"]["model"]["psnr"]), f(v["metrics"]["model"]["mae"]), f(v["metrics"]["model"]["ssim"], 4),
                   f(max(r["val_psnr"] for r in color_hist[k])) if color_hist[k] else "-", len(color_hist[k]),
                   f(sum(r["epoch_seconds"] for r in color_hist[k]) / 60, 1) if color_hist[k] else "-"] for k, v in color.items()]
    color_rows.append(["Grayscale baseline (a=b=0)", f(gray["psnr"]), f(gray["mae"]), f(gray["ssim"], 4), "-", "-", "-"])

    def cap_row(name, m):
        return [name, f(m["bleu1"]), f(m["bleu2"]), f(m["bleu3"]), f(m["bleu4"]), f(m["rouge_l"]), f(m["cider_d"], 3), f(m["mean_length"], 1), m["vocab_used"]]

    cap_rows = []
    for k in cap:
        cap_rows.append(cap_row(f"{k.title()} (beam 3)", cap[k]["metrics"]["model_beam"]))
        cap_rows.append(cap_row(f"{k.title()} (greedy)", cap[k]["metrics"]["model_greedy"]))
    cap_rows.append(cap_row("Nearest-neighbour retrieval (k=5, consensus)", base["nearest_neighbour_k5"]))
    cap_rows.append(cap_row("Constant most-frequent caption", base["constant_most_frequent_caption"]))
    cap_rows.append(cap_row("Human (1 reference vs other 9)", base["human_leave_one_out"]))

    m1 = [["Scratch CNN", "4.67%", "4.09%", "16.29%", "2.49%", "4.6963"], ["Transfer baseline (ResNet-18)", "54.06%", "58.94%", "86.31%", "57.10%", "2.3801"],
          ["Tuned transfer (lr 3e-4)", "67.30%", "69.57%", "91.75%", "68.94%", "1.3509"]]
    examples = "".join(f"<li><b>{p['file_name']}</b><br>Generated: <i>{p['generated']}</i><br>Reference: {p['references'][0]}</li>" for p in preds[:: max(1, len(preds) // 8)][:8])

    cm, bm = color[best_color]["metrics"]["model"], cap[best_cap]["metrics"]["model_beam"]
    html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Team 25 Final Report</title><style>
body{{font-family:'Segoe UI',Arial,sans-serif;font-size:10.5pt;line-height:1.45;margin:0 14mm;color:#111}}
h1{{font-size:20pt;margin:0 0 4px}} h2{{font-size:13.5pt;border-bottom:2px solid #1f4e79;color:#1f4e79;margin-top:20px;padding-bottom:2px}} h3{{font-size:11pt;margin:12px 0 4px}}
table{{border-collapse:collapse;margin:6px 0 10px;width:100%;font-size:9pt}} th,td{{border:1px solid #bbb;padding:3px 6px;text-align:left}} th{{background:#e8eef5}}
figure{{margin:8px auto;text-align:center;break-inside:avoid}} img{{max-width:100%}} figcaption{{font-size:8.5pt;color:#444}} .missing{{color:#a00}}
.box{{background:#f3f6fa;border-left:4px solid #1f4e79;padding:6px 10px;margin:8px 0}} code{{font-size:9pt;background:#f1f1f1;padding:0 3px}} li{{margin-bottom:4px}}
</style></head><body>
<h1>From Pixels to Language: Final Report</h1>
<p><b>CSE 485 / CSE 488 Deep Learning, Team 25</b>, Ain Shams University<br>
Yosuf Mohamed Ali Ibrahim (22p0241, team leader) and Yosuf Helmy (20p7954)<br>
Repository: <a href='https://github.com/Uoerim/cub-pixels-to-language'>github.com/Uoerim/cub-pixels-to-language</a></p>
<div class='box'><b>Final systems.</b> Classification: fine-tuned ResNet-18, <b>69.57%</b> top-1 / 91.75% top-5 on all 5,794 official test images.
Colorization: Lab U-Net on that encoder, <b>{f(cm['psnr'])} dB test PSNR</b>, MAE {f(cm['mae'])}, SSIM {f(cm['ssim'],3)}, against {f(gray['psnr'])} dB for the grayscale baseline.
Captioning: frozen encoder with a {best_cap.title()} decoder, <b>BLEU-4 {f(bm['bleu4'])}</b>, ROUGE-L {f(bm['rouge_l'])}, CIDEr-D {f(bm['cider_d'],3)} with beam 3.
All three share one visual encoder, as the project requires.</div>

<h2>1. Introduction</h2>
<p>We build one multimodal pipeline on a single visual encoder. The encoder is first trained for 200-way bird classification. It then serves as the contracting path of an image-to-image colorization network. Finally, frozen, it feeds an autoregressive caption decoder. We use the default <b>CUB-200-2011</b> dataset with the Reed et al. (2016) captions (<code>Multimodal-Fatima/CUB_train</code> / <code>CUB_test</code>, pinned revisions). It suits all three tasks: every image has a species label and ten human captions, and colour photographs give free grayscale/colour pairs. Its fine-grained, colour-dependent classes also make it a demanding test of transfer between tasks. At about 1.1 GB it fits free GPU budgets.</p>

<h2>2. Data: EDA, cleaning, preprocessing and augmentation</h2>
{table(['Measurement','Train','Test'],[['Images','5,994','5,794'],['Images per class','29-30','11-30'],['Median width x height','500 x 375','500 x 375'],['Originally grayscale images','4','4'],['Captions per image','10','10'],['Mean words per caption','15.31','15.29'],['Clean vocabulary','4,055','3,936'],['Records with repeated captions','585','604']])}
<p><b>Cleaning.</b> Every image decodes. One exact pixel duplicate in training (row 1731 = row 1712, same label) is removed. There are no train/test pixel overlaps and no conflicting labels. A seeded, stratified 15% holdout gives 5,094 train / 899 validation images, and the official test set is untouched. That holdout is reused <i>unchanged</i> for colorization and captioning, so no Milestone 2 model ever trains on images the encoder was validated or tested on.</p>
<p><b>Caption preprocessing.</b> The <code>description</code> field holds ten captions in one string. We split it on line boundaries, decode HTML entities, apply Unicode NFKC, lowercase, replace punctuation with spaces, collapse whitespace and drop empty lines. Typos (<i>aalso, abdobmen, againsst</i>), digit noise (65/58 records) and control characters (27/29 records) are flagged. Spelling is not auto-corrected, because rare anatomy terms are valid. For captioning, words appearing at least 5 times in the training split form the vocabulary. Everything else maps to <code>&lt;unk&gt;</code>, which suppresses most typos. Sequences are wrapped in <code>&lt;bos&gt;/&lt;eos&gt;</code> and truncated to 32 tokens; mean caption length is about 15 words.</p>
<p><b>Augmentation.</b> Classification uses 65-100% random-resized crops, horizontal flips, mild colour jitter and rotations up to 10 degrees. Colorization uses random 128 px crops from 144 px images and horizontal flips. Colour jitter is deliberately <i>excluded</i>, because it would corrupt the colour targets. Captioning uses no image augmentation: the encoder is frozen and features are cached once, and the ten captions per image already act as strong target-side augmentation.</p>
{img(M1/'eda/statistics_train.png','Training split: class counts, image sizes, aspect ratios and caption statistics (Milestone 1 EDA).',92)}

<h2>3. Models</h2>
<h3>3.1 Encoder and classification (Milestone 1)</h3>
<p>The <b>scratch CNN</b> has five Conv-BN-ReLU-MaxPool stages (64-512 channels), global pooling, dropout and a linear head. The <b>transfer encoder</b> is ImageNet ResNet-18 with a new 200-way head, fully fine-tuned. Both implement a <code>BaseEncoder</code> interface (<code>forward_features</code>, <code>forward_head</code>, <code>get_last_conv_layer</code>). This lets the classifier, Grad-CAM, colorizer and captioner swap encoders without touching training loops.</p>
<h3>3.2 Colorization U-Net (Task 2.1)</h3>
<p>We work in <b>CIE Lab</b>. The input is the lightness channel L, repeated to 3 channels and ImageNet-normalised so the pretrained encoder sees a familiar grayscale photo. The target is the a/b chroma, divided by 110 to lie in [-1, 1]. The <b>encoder</b> is the Milestone 1 ResNet-18 (stem /2, layer1 /4, layer2 /8, layer3 /16, layer4 /32). The <b>decoder</b> has four up-blocks (bilinear upsampling, concatenation with the encoder skip, two 3x3 Conv-BN-ReLU) going 512 to 256 to 128 to 64 to 32 channels. A head concatenates the input L, applies Conv-ReLU-Conv and outputs 2 channels through tanh. The loss is Smooth-L1 (beta=0.05) on ab: an L1-type loss is less prone than L2 to the grey "average colour" solution. Predicting only chroma guarantees the output keeps the input's structure. Three encoder variants answer the question "does the classification encoder help?":</p>
<ul><li><b>Classifier encoder, stem and layer1 frozen</b> (main). Low-level filters are kept and deeper semantic layers are fine-tuned.</li><li><b>Classifier encoder fully frozen.</b> Only the decoder learns.</li><li><b>ImageNet encoder</b> (same freezing). This isolates the value of the CUB classification training.</li></ul>
<h3>3.3 Captioning decoders (Task 2.2)</h3>
<p>The tuned classifier encoder is <b>frozen</b>. Its last feature map (512 x 7 x 7 at 224 px) is cached once and flattened into 49 region vectors, which form the latent space the decoders attend to.</p>
<ul><li><b>Transformer decoder.</b> LayerNorm and a linear map take regions to d=256, plus learned region positions. Three pre-norm decoder layers (4 heads, FFN 1024, dropout 0.1) use causal self-attention over words and cross-attention over regions. Token embeddings use sinusoidal positions and are tied with the output layer.</li>
<li><b>Soft-attention LSTM</b> (Show, Attend and Tell). Hidden state 512 and embedding 256; the initial h and c come from the mean region. At each step additive attention weights the regions, a sigmoid gate scales the context, and [word embedding; context] drives an LSTMCell.</li></ul>
<p>Both are trained with teacher forcing and label-smoothed (0.1) cross-entropy. Generation is <b>autoregressive</b>: greedy decoding, or batched beam search (beam 3, length penalty 0.7).</p>

<h2>4. Experiments and settings</h2>
{table(['Task','Run','Key settings'],[['Classification','scratch / transfer / tuned','AdamW, cosine LR, batch 32, 5 epochs, 224 px, dropout 0.5, wd 1e-4; lr 1e-3 / 1e-4 / 3e-4'],
['Colorization','color_unet, _frozen, _imagenet','AdamW + OneCycle, lr 5e-4, wd 1e-4, batch 32, 128 px crops, 10 epochs, AMP; best checkpoint by validation PSNR'],
['Captioning','caption_transformer','AdamW + OneCycle, lr 5e-4, wd 0.01, batch 128, 15 epochs, label smoothing 0.1; best checkpoint by validation BLEU-4 (greedy, 300 images)'],
['Captioning','caption_lstm','AdamW + OneCycle, lr 1e-3, wd 1e-4, batch 128, 10 epochs, dropout 0.3, same selection rule']])}
<p>Milestone 1 ran on an RTX 3060. Milestone 2 ran on a Google Colab GPU in one scripted run (<code>bash scripts/run_milestone2.sh</code>). Each image was decoded once into a cache of 144 px crops and frozen encoder features, which made every epoch I/O-free. All training and selection used the train/validation split only; the official test split was used once per final model.</p>
{img(M1/'experiments/transfer_tuned/figures/accuracy_transfer.png','Milestone 1 tuned classifier: training/validation top-1 and top-5.',80)}
{img(M2/'outputs/colorization/color_unet/logs/color_unet/figures/curves_color_unet.png','Colorization (main run): training/validation loss, validation PSNR and MAE per epoch.',95)}
{img(M2/'outputs/captioning/transformer/logs/caption_transformer/figures/curves_caption_transformer.png','Transformer captioner: losses, validation perplexity, BLEU-4 and BLEU-1 per epoch.',95)}
{img(M2/'outputs/captioning/lstm/logs/caption_lstm/figures/curves_caption_lstm.png','Attention-LSTM captioner learning curves.',95)}

<h2>5. Hyperparameter tuning</h2>
<p>Tuning was required in Milestone 1. Grid search and random search were run over the transfer learning rate {{1e-4, 3e-4}} (dropout 0.5, wd 1e-4) with identical budgets: 2 trials x 2 epochs and the same seed and split.</p>
{table(['Method','Trials','Epochs/trial','Best val top-1','Total time (s)'],[['Grid','2','2','48.50%','323.4'],['Random','2','2','48.94%','253.0']])}
<p>Both chose lr = 3e-4. Retraining with it for 5 epochs raised test top-1 from 58.94% to 69.57%. With a 2-point space both methods are exhaustive, so the tiny score and time gaps come from run-to-run noise, not from the method. Random search only pays off in larger spaces. Tuning is optional in Milestone 2. There we compared architectures and encoder initialisations instead (Sections 3, 7), choosing learning rates from common practice: a higher rate for the LSTM, AdamW and OneCycle for all runs.</p>
{img(M1/'tuning/comparison.png','Grid vs random search: best validation accuracy, trial count and wall time.',75)}

<h2>6. Experiment tracking</h2>
<p>Every run of every task is logged to <b>MLflow</b> (<code>outputs/mlflow.db</code>). The experiments are <code>cub-classification</code>, <code>cub-colorization</code> and <code>cub-captioning</code>, and each run records its full flattened configuration, per-epoch metrics, curve figures and checkpoint references with SHA-256 hashes. JSON/CSV histories are also written next to each run. <code>mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db</code> reproduces the comparison views. Run IDs are stored inside every checkpoint.</p>

<h2>7. Evaluation</h2>
<h3>7.1 Classification (test, 5,794 images)</h3>
{table(['Model','Best val top-1','Test top-1','Test top-5','Macro F1','Test loss'],m1)}
<h3>7.2 Colorization (test, 5,794 images, 144 x 144 full frame)</h3>
{table(['Model','PSNR (dB) up','MAE (0-255) down','SSIM up','Best val PSNR','Epochs','Train min'],color_rows)}
<p><b>PSNR</b> = 10 log10(1/MSE) on RGB in [0, 1]; it rises 6 dB each time pixel error halves. <b>MAE</b> is the mean absolute RGB error on a 0-255 scale. <b>SSIM</b> compares local luminance, contrast and structure (1 = identical). Because the L channel is copied from the input, structure is mostly preserved and SSIM is high for every method. All three metrics reward <i>plausible-on-average</i> colour. The grayscale baseline is already strong (desaturated colours are "close" to many truths), so the meaningful number is the <b>gain over grayscale</b>: {f(cm['psnr']-gray['psnr'])} dB PSNR for the selected model. Pixel metrics also punish vivid but wrong colours more than dull ones, which is why the samples below matter as much as the table.</p>
{img(M2/f'outputs/colorization/{best_color}/evaluation/test/samples_random.png','Random test images: grayscale input, our colorization, ground truth (PSNR per image).',78)}
{img(M2/f'outputs/colorization/{best_color}/evaluation/test/samples_best.png','Best test cases by PSNR.',70)}
{img(M2/f'outputs/colorization/{best_color}/evaluation/test/samples_worst.png','Worst test cases by PSNR.',70)}
<h3>7.3 Captioning (test, 5,794 images, 10 references each)</h3>
{table(['Model','BLEU-1','BLEU-2','BLEU-3','BLEU-4','ROUGE-L','CIDEr-D','Mean len','Words used'],cap_rows)}
<p><b>BLEU-n</b> is the corpus-level geometric mean of clipped 1..n-gram precision against all ten references, times a brevity penalty (0-100). BLEU-1 reflects word choice and BLEU-4 fluency and phrase correctness. <b>ROUGE-L</b> is the longest-common-subsequence F-score with the best reference (recall-weighted, beta=1.2). <b>CIDEr-D</b> is the TF-IDF-weighted n-gram cosine similarity with a length penalty, scaled x10. It rewards <i>informative</i> words (such as "red crown") over words every caption shares (such as "this bird has"), so it is the most discriminative metric here. Mean length and distinct words used expose the generic "safe caption" failure mode.</p>
{img(M2/f'outputs/captioning/{best_cap}/evaluation/test/samples.png','Random test images: generated caption (beam 3) against two of the ten human references.',95)}
<ul>{examples}</ul>
{''.join(img(p,'Attention-LSTM: where the decoder looks while emitting each word.',90) for p in sorted((M2/'outputs/captioning/lstm/evaluation/test').glob('attention_*.png'))[:2])}

<h2>8. Explainability</h2>
<p><b>Grad-CAM</b> (Milestone 1) targets the predicted class at ResNet-18's last convolution. For correct predictions, attention concentrates on the head, breast and wing patterns that separate similar species. For wrong predictions, it often spreads to branches, water or background, or locks onto a feature shared with the confused class, for example the dark head of similar terns or warblers. This shows the encoder mostly uses the bird itself, which is exactly what the colorizer and captioner inherit. The LSTM's attention maps (7.3) are a second, built-in explanation: colour and part words attend to the matching body region.</p>
{''.join(img(p, p.stem.replace('_',' '), 46) for p in sorted((M1/'gradcam').glob('*.png'))[:4])}

<h2>9. Benchmarking</h2>
<p><b>Classification.</b> Lin et al. (bilinear CNN, VGG-M+VGG-D, fine-tuned) report 84.1% per-image top-1 on the same official test split; our 69.57% is 14.5 points lower. The split and metric match, but they use two deeper backbones, 448 px inputs, bilinear pooling and longer training. We trained ResNet-18 at 224 px for 5 epochs.</p>
<p><b>Colorization.</b> No fully automatic CUB colorization benchmark with a shared protocol was found. The closest published numbers are interactive methods on CUB at 224 px given <i>one</i> user colour hint, reported as PSNR@1: iColoriT 27.99 dB, InstColor 27.69 dB, iDeepColor 27.45 dB. Our model uses zero hints, a 144 px resolution and a different test protocol, so this is context, not a fair ranking. We therefore add a fair comparison we ran ourselves on the identical test images and metrics: the grayscale (a=b=0) baseline, which every automatic method must beat.</p>
<p><b>Captioning.</b> We found no published CUB captioning result with a matching protocol, because CUB captions are mostly used for text-to-image work. We therefore re-implemented and ran three reference methods on the identical test split, references and metric code. <b>Nearest-neighbour retrieval</b> (Devlin et al., 2015) copies the consensus caption among the five closest training images in our encoder space. The <b>constant caption</b> predicts the most frequent training caption for every image. <b>Human agreement</b> scores one reference against the other nine. The Transformer with beam search is best on every metric: BLEU-4 {f(bm['bleu4'])}, ROUGE-L {f(bm['rouge_l'])} and CIDEr-D {f(bm['cider_d'],3)}, against {f(base['nearest_neighbour_k5']['bleu4'])} / {f(base['nearest_neighbour_k5']['rouge_l'])} / {f(base['nearest_neighbour_k5']['cider_d'],3)} for retrieval. Two results are a warning about the metrics. First, the constant caption <i>"{base['constant_most_frequent_caption']['caption']}"</i> reaches BLEU-4 {f(base['constant_most_frequent_caption']['bleu4'])}. That is higher than both decoders with greedy decoding, and higher than human captions ({f(base['human_leave_one_out']['bleu4'])}). Ten templated references per image make n-gram overlap easy, so BLEU rewards conventional phrasing rather than correct content. Second, CIDEr-D down-weights n-grams that appear in every caption, and it ranks the systems sensibly: Transformer {f(bm['cider_d'],3)}, LSTM {f(cap['lstm']['metrics']['model_beam']['cider_d'],3)}, retrieval {f(base['nearest_neighbour_k5']['cider_d'],3)}, constant {f(base['constant_most_frequent_caption']['cider_d'],3)}. Human references score low on all metrics because each writer is idiosyncratic and is compared with only nine references. We therefore treat CIDEr-D as the primary caption metric.</p>

<h2>10. Final model selection</h2>
<ul><li><b>Classification:</b> tuned ResNet-18 (lr 3e-4), the best validation top-1 (67.30%), chosen before test evaluation.</li>
<li><b>Colorization:</b> <code>{best_color}</code> (classifier encoder, deeper layers fine-tuned), which has the best validation PSNR ({f(max(r['val_psnr'] for r in color_hist[best_color]))} dB). On test, the ImageNet-initialised variant is marginally higher ({f(imagenet_test)} vs {f(cm['psnr'])} dB). A difference of a few hundredths of a dB is within run-to-run noise, so CUB classification pretraining gives no measurable colorization benefit over ImageNet. Fine-tuning the deeper layers does help clearly over a fully frozen encoder ({f(color['color_unet_frozen']['metrics']['model']['psnr'])} dB). We kept the validation-selected model rather than re-selecting on test.</li>
<li><b>Captioning:</b> the <b>{best_cap}</b> decoder with beam 3. It has the best validation BLEU-4, and on test it is best on every metric, including CIDEr-D. Beam search raises test CIDEr-D from {f(cap[best_cap]['metrics']['model_greedy']['cider_d'],3)} (greedy) to {f(bm['cider_d'],3)}.</li></ul>
{''.join(img(p,'End-to-end demo (python -m src.cli demo): one photo, species prediction, colorization of its grayscale version, and generated caption.',95) for p in demos[:2])}

<h2>11. Failures and limitations</h2>
<ul><li><b>Short training budgets.</b> The scratch CNN (5 epochs, 4% top-1) is badly underfit. All Milestone 2 runs used 10-15 epochs on one GPU session. Longer schedules would likely improve every number.</li>
<li><b>Colorization is desaturated.</b> A regression loss averages several plausible colours toward brown or grey, so vivid plumage (cardinals, buntings) is under-saturated, as the worst cases show. Next steps: classification-over-quantised-ab (Zhang et al., 2016) with class rebalancing, or a GAN or perceptual loss. Resolution was limited to 144 px for speed.</li>
<li><b>Captions are generic: mode collapse.</b> Across 5,794 test images, beam search produced only {uniq['transformer']} distinct captions with the Transformer and {uniq['lstm']} with the LSTM. They use {bm['vocab_used']} and {cap['lstm']['metrics']['model_beam']['vocab_used']} distinct words, against {base['human_leave_one_out']['vocab_used']} in the human captions. Decoders learn the template "this bird has wings that are &lt;colour&gt; and has a &lt;colour&gt; belly" and mainly vary the colour words. Maximum-likelihood training with label smoothing and beam search both favour such high-probability generic sentences. Next steps: CIDEr-optimised self-critical training, diversity-promoting decoding (sampling, diverse beam search), joint fine-tuning of the encoder, and conditioning on the predicted species.</li>
<li><b>Caption typos.</b> Typos remain in the references, which slightly lowers achievable scores. The min-frequency vocabulary keeps them out of the generated text.</li>
<li><b>Pretraining overlap.</b> ImageNet pretraining may overlap some CUB images (noted by the dataset authors), which can inflate transfer results.</li>
<li><b>Single-seed results</b> with no confidence intervals. Differences under about 0.2 dB PSNR or 0.5 BLEU should not be over-read.</li></ul>

<h2>12. Team contributions</h2>
{table(['Member','Milestone 1','Milestone 2'],[['Yosuf Mohamed Ali Ibrahim (22p0241)','Project structure and CLI, CUB dataset and augmentation, base and scratch encoders, training loop and MLflow, Grad-CAM and plots','Image-to-text captioning: frozen encoder features, vocabulary, Transformer and attention-LSTM decoders, beam search, BLEU/ROUGE-L/CIDEr, baselines; shared cache, generation trainer, demo, report'],
['Yosuf Helmy (20p7954)','EDA and caption preprocessing, transfer-learning encoder, grid/random search, evaluation metrics and confusion matrices, checkpoint packaging','Image colorization: Lab grayscale/colour pairs, encoder U-Net, PSNR/MAE/SSIM evaluation, colorization experiments']])}

<h2>13. References</h2>
<ol><li>Wah et al., <i>The Caltech-UCSD Birds-200-2011 Dataset</i>, CNS-TR-2011-001, 2011.</li>
<li>Reed, Akata, Lee, Schiele, <i>Learning Deep Representations of Fine-Grained Visual Descriptions</i>, CVPR 2016.</li>
<li>He et al., <i>Deep Residual Learning for Image Recognition</i>, CVPR 2016 (torchvision ResNet-18 weights).</li>
<li>Selvaraju et al., <i>Grad-CAM</i>, ICCV 2017.</li>
<li>Lin, RoyChowdhury, Maji, <i>Bilinear CNNs for Fine-grained Visual Recognition</i>, arXiv:1504.07889.</li>
<li>Ronneberger et al., <i>U-Net</i>, MICCAI 2015. Zhang, Isola, Efros, <i>Colorful Image Colorization</i>, ECCV 2016.</li>
<li>Yun et al., <i>iColoriT: Towards Propagating Local Hints to the Right Region in Interactive Colorization</i>, WACV 2023.</li>
<li>Vaswani et al., <i>Attention Is All You Need</i>, NeurIPS 2017. Xu et al., <i>Show, Attend and Tell</i>, ICML 2015.</li>
<li>Devlin et al., <i>Exploring Nearest Neighbor Approaches for Image Captioning</i>, arXiv:1505.04467.</li>
<li>Papineni et al., BLEU, ACL 2002. Lin, ROUGE, 2004. Vedantam et al., CIDEr, CVPR 2015. Wang et al., SSIM, TIP 2004.</li>
<li>Hugging Face datasets <code>Multimodal-Fatima/CUB_train</code> and <code>CUB_test</code>; PyTorch, torchvision, MLflow.</li></ol>
</body></html>"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.html").write_text(html, encoding="utf-8")
    summary = {"colorization": {k: v["metrics"] for k, v in color.items()}, "captioning": {k: v["metrics"] for k, v in cap.items()}, "baselines": base,
               "selected": {"colorization": best_color, "captioning": best_cap}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(OUT / "report.html")


if __name__ == "__main__":
    main()
