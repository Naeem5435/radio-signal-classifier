# Run guide (Windows)

Step-by-step instructions to reproduce the results on a Windows PC with no GPU. Linux and macOS work the same way, with `source .venv/bin/activate` instead of step 3's activate command.

## 1. Get the code

```powershell
git clone https://github.com/Naeem5435/radio-signal-classifier.git C:\work\radio-signal-classifier
```

```powershell
cd C:\work\radio-signal-classifier
```

Keep the folder path short. PyTorch fails to load from very long Windows paths.

## 2. Create a Python environment

Python 3.10 or newer is needed.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activate script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 3. Install the packages

CPU PyTorch first (about 200 MB), then the rest:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```powershell
pip install -r requirements.txt
```

## 4. Run the tests

```powershell
python -m pytest -q tests
```

Every test should pass. They check the signal generator (unit power, pulse shape, SNR accuracy, same seed gives the same data) and the trained model.

## 5. Try the trained model

```powershell
python predict.py --demo QPSK --snr 10
```

This makes one fresh QPSK example at 10 dB and prints the model's top three guesses. Try other classes and noise levels. Lower SNR makes it harder.

To classify your own samples, save them with NumPy as 256 or more complex values (or a float array of shape `(2, N)` with I and Q as rows) and run:

```powershell
python predict.py --file my_capture.npy
```

## 6. Retrain from scratch

Quick check, about 1 minute:

```powershell
python train.py --quick
```

Full run, about 30 minutes on a laptop CPU:

```powershell
python train.py
```

It writes:

| File | What it holds |
|---|---|
| `results/results.json` | accuracy overall, per SNR and per class, plus the training history |
| `results/model.pt` | the trained weights |
| `results/train_log.txt` | the console log |
| `figures/*.png` | accuracy against SNR, confusion matrices, example signals, training curve |

Your numbers will be close to the README's but not identical. PyTorch on a different CPU gives slightly different results even with the same seeds.
