## Running main.py

### Prerequisites
- Python 3.10+

After `git clone`, move into the folder that contains main.py:

```bash
cd <cloned-repo>
```

---

## Option A: Using `uv`

1) Install dependencies:
```bash
uv sync
```

2) Run:
```bash
uv run python main.py
```

3) (Optional) Select a problem set:
```bash
uv run python main.py --problem-set 1
```

---

## Option B: Using plain Python (`python` + `pip`)

1) Install required libraries:
```bash
pip install -r requirements.txt
```

2) Run:
```bash
python main.py
```

(Optional) Select a problem set:
```bash
python main.py --problem-set 2
```

---

## Output
- The script saves plot images under output, for example:
  - Q7_part1_success_rate.png