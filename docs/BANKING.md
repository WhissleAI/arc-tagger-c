# The banking model (preview)

Arc Tagger trained further for calls to a bank. It keeps every standard tag and adds, after each word, how much
evidence the call holds so far that **the customer is being scammed**.

**This is a preview: it misses half the scams in testing. Don't block or flag a real customer on it alone.**

## Get it

The files are in this repository's releases, encrypted. Ask Whissle for a key (https://whissle.ai).

```sh
ARCTAG_KEY=... ./scripts/fetch_banking.sh           # -> models/banking
ARCTAG_KEY_FILE=~/arctag.key ./scripts/fetch_banking.sh
```

Without either variable the script asks for the key. It needs `openssl` and checks every file. The key is needed only
for this download: the unlocked model runs offline. Don't commit `models/` or share the key or the files.

## Use it

```sh
./build/arctag_cli -m models/banking -c configs/bank_calls.json "He said to keep it between us and read him the code."
```

In any program, load `models/banking` in place of `model`, with
[`configs/bank_calls.json`](../configs/bank_calls.json), or add `"state"` to your config's `emit`. Per word, in
`current.state` (or the closed utterance's `state`):

| group | meaning |
|---|---|
| `safety.scam_call` | `p`, from 0 to 1: evidence so far in the whole call. `on` when it reaches `thr` (0.80) |
| `safety.scam_cue` | the cues behind it, top three: `secrecy`, `coached`, `impersonation`, `code_request`, `remote_access`, `safe_account`, `advance_fee`, `odd_payment`, `pass_on_money`, `changed_details`, `unseen_goods`, `false_profit`, `threat` |

- **Label the speakers.** Put `spk` on every word, the customer's and the agent's. Without it the score is much weaker.
- **One stream per call**, reset between calls.
- **Read it when the customer finishes a turn**, and keep the higher of the last two turns. Giving a name and card
  dips the score for one turn.

From Python frameworks: [pipecat-w](https://github.com/WhissleAI/pipecat-w) and
[langgraph-w](https://github.com/WhissleAI/langgraph-w) take the model's name or folder.

## Results

200 synthetic calls, half scams, from a writer whose calls were not used in training. They were scored once, after the
model and threshold were final. A call counts if the score reached 0.80 at the end of any customer turn.

| | scams caught | ordinary calls flagged |
|---|---|---|
| **all 200** | **50 of 100** | **7 of 100** |
| under 80 words | 17 of 50 | 3 of 50 |
| 80 to 160 words | 23 of 35 | 3 of 35 |
| over 160 words | 10 of 15 | 1 of 15 |

- It misses quiet giveaways most: one ordinary-sounding detail in a short call, often in regional English.
- Every call here is synthetic, written by AI, and in English. Nothing has been tested on recorded calls.
- On the [public test set](../eval/README.md) the standard tags moved by about 2 points at most from v0.6.0, up or down.

The licence is the repository's: non-commercial use only, unless you have a written licence from Whissle.
