# Ask Daniel

[Try the assistant](https://www.danielshort.me/ask-daniel-demo) · [Read the project](https://www.danielshort.me/portfolio/ask-daniel) · [Inspect the questions and expected evidence](../tests/site/chatbot-retrieval-evaluation.test.js)

Can the website assistant find the passage behind an answer? I tested the local keyword search and the decision to send a factual question on for an answer. **Fourteen of 15 answerable questions reached the next step with supporting evidence. Five of ten unsupported questions also got through.** A source can cover the right topic without answering the question.

## What the test measures

| Check | Result | Interpretation |
| --- | ---: | --- |
| First passage supports the answer | 12/15 | The first passage has the expected page and all required fact fragments. |
| Any of up to five passages supports the answer | 14/15 | Two more questions gained support from lower-ranked passages. |
| Early abstention on unrelated questions | 4/5 | Four received the low-confidence response with no citations. |
| Early abstention on unsupported details about a covered topic | 1/5 | Four matched related pages despite the missing fact. |

I wrote the 25 questions and their expected outcomes. Each test starts without conversation history, page boosts or a query embedding. The API’s directory shortcuts must leave these factual questions alone. The retriever must score at least four points to proceed. For an answerable question, a single accepted passage must come from the expected URL and contain every specified phrase or figure. It must fit within the API’s 7,000-character context budget. The scoring script also checks that the corresponding link survives source deduplication.

For an unsupported question, a pass means the local gate declined to proceed and returned the standard low-confidence message with no sources or suggested links. A question that clears the gate could still be declined later by the language model. The test does not call a model, judge generated prose or estimate the accuracy of answers to real visitors.

### What went wrong

- **Shared vocabulary.** A question about cobalt’s melting point matched the Point of View Checker. A single familiar term was enough to pass the threshold.
- **Missing detail.** The biography mentions the French horn. It does not say which brand I play. Matching the biography alone cannot establish a brand.
- **Missed answer.** The book used for semantic search appeared in a relevant passage, but the query scored three points and the gate required four.
- **Ranking.** The Friday pizza tip question and the sheet music dimensions each needed a lower-ranked passage. Taking just the first result would have lost both answers.

I would keep more than one passage and test a second check for the specific requested fact before displaying a citation. I would also reserve new, independently worded questions for the next comparison. These cases are now visible to anyone changing the search logic.

## From a site update to an answer

```mermaid
flowchart TD
  subgraph Build["Site build"]
    A["Published HTML pages"] --> B["Filter excluded routes and hidden text"]
    B --> C["Split text into passages with source URLs"]
    C --> D["Public JSON index in dist and public/dist"]
    C -. "when enabled" .-> E["Amazon Bedrock embeddings"]
    E -.-> D
  end
  subgraph Serve["Deployed website"]
    F["Browser widget or demo"] --> G["POST /api/chatbot"]
    G --> H["Validate request and apply rate limits"]
    H --> I["Rank passages by terms and optional embeddings"]
    D --> I
    I --> J{"Route question"}
    J -->|"Navigation"| K["Direct link"]
    J -->|"Low confidence"| L["Decline without sources"]
    J -->|"Factual question"| M["Build context and include recent conversation"]
    M --> N["Amazon Bedrock answer"]
    N --> O["Check source links and handle a declined answer"]
    N -->|"Model unavailable"| P["Return retrieved excerpts"]
    K --> Q["Show response in browser"]
    L --> Q
    O --> Q
    P --> Q
    G -. "when configured" .-> R["DynamoDB conversation logs"]
  end
```

The [index builder](../build/generate-chatbot-knowledge.js) reads rendered public pages and keeps a URL with each passage. The deployed [API](../api/chatbot.js) uses the [retriever](../api/_lib/chatbot-knowledge.js) to select context. The [browser widget](../js/chatbot/site-chatbot.js) presents sources as links back to those pages. Optional [conversation logs](../api/_lib/chatbot-logs.js) are separate from the public index and the evaluation.

## Reproduce locally

Use the repository’s normal Node dependencies. From a fresh checkout, run `npm ci`. In PowerShell, disable optional build-time embeddings for the local build.

```powershell
$env:CHATBOT_EMBEDDINGS_ENABLED = 'false'
npm run build
node tests/site/chatbot-retrieval-evaluation.test.js --details
node tests/site/chatbot-knowledge-eligibility.test.js
node tests/tools/chatbot-answer-links.test.js
```

On an already built checkout, the three Node commands run locally without cloud credentials. The first lists the evidence rank or gate decision for every question and reports all misses. The results are tied to the pages in this checkout. Review changed counts against the affected passages before updating the public figures.

The evaluation independently rebuilds the index in memory. It compares page metadata, URLs, passage IDs and text with both generated copies, ignoring timestamps and optional embedding vectors. The [eligibility tests](../tests/site/chatbot-knowledge-eligibility.test.js) also simulate an edited page and a deleted page. They confirm that an old index fails the comparison and that the rebuilt index can no longer retrieve the superseded facts. The [link tests](../tests/tools/chatbot-answer-links.test.js) separately check source links, anchors, duplicate URLs and unsupported answers.
