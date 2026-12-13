'use strict';

// Manually reviewed, public study results. Pin each work sample to the evaluated code.
const checks = new Map([
  ['handwritingRating', [
    'What the saved model missed',
    'I reran the published weights and scored each image once. The network identified 9,908 of 10,000 MNIST digits but just 80 of 110 digits from one writer. It read eight of the 11 nines as eights and the other three as ones.',
    'The older notebook reported batch averages from separate runs. Model choice used MNIST test scores. Hold out new writers before judging generalization.',
    'https://github.com/danielshort3/Handwriting-Rating/tree/80f722ca83a577733e834f2ae045a63219608c97'
  ]],
  ['babynames', [
    'Does a spelling model beat popularity?',
    'I grouped repeated ratings before splitting 935 boy names and 1,168 girl names into five folds. For boy names, US birth counts ranked the top ten better than a spelling model (0.688 vs 0.469). For girl names the spelling model led (0.589 vs 0.492).',
    'Higher nDCG@10 rewards higher-rated names near the top. These scores describe a separate ranking comparison on family preferences. They cannot predict other people’s tastes.',
    'https://github.com/danielshort3/Baby-Names/tree/9fe7cdf0ef2b879e94af9e674333ffcbd291e7bc'
  ]],
  ['smartSentence', [
    'How did hosted search compare with two local methods?',
    'On the original 12 questions, hosted Snowflake Arctic found 11 targets in the first five results. MiniLM found 10 and TF-IDF found nine. MiniLM ranked the passage naming William the Conqueror third when asked which invader Alice thought brought the mouse to England. TF-IDF missed it. Their local warm median times were 3.42 ms and 0.29 ms.',
    'For six new questions, one blinded AI reviewer graded 58 passages without seeing which method found them. Hosted search found a direct answer in the top five for all six, MiniLM for five and TF-IDF for four. Rank-sensitive nDCG@5 scores were 0.900, 0.652 and 0.516 respectively. These six questions are a small sample.',
    'https://github.com/danielshort3/Smart-Sentence-Finder/tree/10edbd538f5acdc52e4f51943462c0bdbc7fe6ea/evaluation',
    'On December 12, 2026, two requests returned HTTP 502 after about 120 seconds each. In a later session with the service ready, all 18 searches succeeded. Median round-trip time was 563 ms. The 95th percentile was 847 ms, also the maximum in this sample. A separate probe confirmed home processing. Verified cold-start latency and cost per 1,000 requests remain unmeasured.'
  ]],
  ['shapeClassifier', [
    'Which shapes were confused?',
    'I trained a separate two-convolution baseline on 25,000 sketches. It classified 4,148 of 5,000 disjoint test drawings correctly (82.96%). Hexagon recall was 60.3% and octagon recall was 70.1%. Confusion between those two classes accounted for 481 of the 852 mistakes.',
    'I would collect more varied polygon sketches and test those classes again. The original ResNet18 checkpoint was unavailable for this comparison. The baseline score applies only to the new model.',
    'https://github.com/danielshort3/Shape-Analyzer/tree/05a3e95a993d7b6a1b4d949a45a94182cbbca1ef'
  ]],
  ['nonogram', [
    'What happens without answer feedback?',
    'I tested the saved policy on 1,000 distinct 5 × 5 puzzles with unique solutions. It solved zero when committed moves stayed on the board. Row and column deductions solved 986 without guessing.',
    'The 95% Wilson interval for the policy’s solve rate is 0–0.383%. Historical training grids were not logged. I would use deductions first and exact search for the remaining boards.',
    'https://github.com/danielshort3/Nonogram-Solver/tree/7ba40b1cbbcdd69a0d9eb41d5b5c0c010865dd25'
  ]],
  ['digitGenerator', [
    'Reconstruction and variation',
    'I measured mean squared error per pixel over 10,000 MNIST images. Reconstructions scored 0.006243 compared with 0.067470 for the mean training image. Across 5,000 disjoint pairs, generated images varied less than the real samples (0.10621 vs 0.13412).',
    'Pixel variation alone cannot establish quality. Test loss influenced the historical checkpoint. The revised training code uses 54,000 training and 6,000 validation images before a final test.',
    'https://github.com/danielshort3/Handwritten-Digit-Generator/tree/f3bf14eac365101c6bbaea5e265b76242e27b3b8'
  ]],
  ['covidAnalysis', [
    'Could a recent trend warn sooner?',
    'I counted a crossing after seven observed days below 90% in the same jurisdiction. I set both thresholds to give seven alerts each on January–June 2023 calibration data. On later data, XGBoost warned of 1 of 25 crossings, first five days early. A seven-day linear trend warned of none.',
    'With thresholds fixed, all three model alerts anticipated the same crossing. It had zero false alerts. All 25 trend alerts were false (0.047 per 30-day jurisdiction-month) and came from two jurisdictions. This exploratory comparison reuses a retrospective test period. I would require a fresh prospective test before deployment.',
    'https://github.com/danielshort3/Covid-Analysis/tree/f6c266519ec350c5629c67d3c272d414649e697e#could-a-recent-trend-give-earlier-warning'
  ]],
  ['retailStore', [
    'Which location would you review first?',
    'I separated incident count from proven dollar value. In a five-row SQL example with invented records, North leads by count and South leads by value. I kept an unknown amount separate from a confirmed zero.',
    'Before comparing rates, check that sales, incidents and documented amounts cover the same locations and months. The example can be run independently of the historical data.',
    'https://github.com/danielshort3/Retail-Performance-Analysis-SQL/tree/cc62ba2fec4fc069da517d22f0130ad94e58b2cd'
  ]],
  ['ask-daniel', [
    'Does the search find evidence or decline a question?',
    'I tested local keyword retrieval on 15 questions with known answers. The expected source and fact ranked first for 12 and appeared in the first five for 14. The confidence check declined only five of ten unsupported questions.',
    'I would improve rejection of unsupported questions before relying on automatic answers. This check uses authored prompts and measures retrieval and the local gate. It does not assess a cloud model’s responses.',
    'https://github.com/danielshort3/danielshort3.github.io/blob/572fd16bf040557f8bc3c2c130e9e32c8c4548d2/docs/ASK_DANIEL_EVALUATION.md'
  ]]
]);

function render(id) {
  if (!checks.has(id)) return '';
  const [heading, result, limit, href, availability] = checks.get(id);
  return `<details class="project-methods">
    <summary>${heading}</summary>
    <p>${result}</p>
    <p>${limit}</p>${availability ? `<p>${availability}</p>` : ''}
    <a href="${href}">Review the method and code on GitHub</a>
  </details>`;
}

module.exports = {render};
