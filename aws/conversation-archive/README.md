# Conversation archive

The admin reader sends signed requests directly from the browser to a CPU Lambda in Ohio. The website verifies the existing administrator session, then exchanges its production Vercel OIDC token for a 15-minute role scoped to the reader function URL. Search terms, results, conversation text and local files do not pass through the website's API. Saved passages and history live in the browser.

The Admin tools entry opens `/tools/conversation-archive` beneath the shared site header. The page embeds `/api/tools/conversation-archive` on the same origin. Both requests enforce the administrator role. Conversation and message bookmarks stay in the URL fragment as the page opens the passage.

The snapshot contains conversation titles, visible message text, branch relationships, a case-folded trigram index, text-only passage vectors and the Nomic query encoder. The local companion reads the original ZIP, previews attachments and searches the complete local file index. AWS has no attachment lookup route.

Opening the visible admin reader sends a signed, content-free `warmup` request. It opens the exact-search database, initializes the CPU encoder with a fixed input and touches the vector index. Pending cloud actions share that request. After ten minutes without a warm-up or theme search, returning to the reader or typing in search can prepare it again. The local ZIP reader works independently. AWS can recycle individual execution environments between requests.

## Build and release

1. Deploy `storage.yaml` with CloudFormation. The storage stack is named `website-conversation-archive-storage`.
2. Run `prepare_snapshot.py --index <completed-local-index> --archive <matching-zip> --model <local-model-directory> --output <empty-private-folder>` with NumPy installed. The model directory contains the local index's matching Nomic weights in `weights.npz` and its `tokenizer.json`. When embedded data is removed from a message, the importer recomputes affected passage vectors against the same model on local Ollama.
3. Install the three packages from `requirements-lambda.txt` into a separate wheel directory for Linux x86-64 and CPython 3.12. Use `--no-deps` with binary wheels. The Lambda runtime supplies boto3.
4. Run `publish.py --profile <aws-profile> --snapshot <private-folder> --wheels <linux-packages>`. It checks bucket privacy, hashes each permitted object, uploads the snapshot and runtime, and reports the parameters for `runtime.yaml`. Use `--runtime-only` to update just the software.
5. Deploy `runtime.yaml` as stack `website-conversation-archive` with the reported parameters and `CAPABILITY_NAMED_IAM`. Set the production website variables `ARCHIVE_READER_FUNCTION_URL` and `ARCHIVE_READER_INVOKE_ROLE_ARN` from the stack outputs before deploying the website.

The standalone reader source and launcher are in the protected `api/_lib/archive-reader/companion.zip`. From an extracted copy, `python archive_reader/build_page.py --website <checkout>/api/_lib/archive-reader` rebuilds both reader distributions. The website build serves their files through the administrator route.

## Verification

Run `python -m unittest discover` in this directory. Set `ARCHIVE_ENCODER_MODEL_DIR` and start the matching local Ollama model to include encoder parity tests. The website's browser status journey uses an invented small archive. Real private-data acceptance checks use a signed-in administrator and the current AWS snapshot.
