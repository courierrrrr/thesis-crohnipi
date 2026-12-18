# CNN vs Transformer στο CrohnIPI

Σύγκριση **ResNet-50** και **EfficientNet-B5** (CNN) με το **ViT-B/16** (Transformer)
στην ταξινόμηση εικόνων κάψουλας σε 7 κλάσεις (N, E, O, AU, U3-10, U>10, S).

## Αρχεία

| Αρχείο | Τι κάνει |
|---|---|
| `train.py` | Εκπαιδεύει κάθε μοντέλο με 5-fold cross-validation και σώζει τα αποτελέσματα στο `results/` |
| `run_all.ps1` | Τρέχει όλα τα παρακάτω με τη σειρά, με log στο `run_log.txt` |
| `tune_lr.py` | Διαλέγει learning rate για κάθε μοντέλο (με βάση το validation) και το γράφει στο `lr_choice.json` |
| `compare.py` | Διαβάζει το `results/` και φτιάχνει πίνακες, γραφήματα και στατιστικά tests στο `comparison/` |
| `explain.py` | Grad-CAM: εικόνες με το πού "κοιτάει" κάθε μοντέλο, στο `comparison/gradcam/` |
| `requirements.txt` | Οι βιβλιοθήκες Python που χρειάζονται |

## Πειραματικό setup (ίδιο για όλα τα μοντέλα)

- **Folds:** τα 5 έτοιμα folds του CSV. Σε κάθε fold: test = 1 fold, train = τα άλλα 4, από τα οποία κρατιέται 10% (stratified) για validation.
- **Transfer learning:** όλα ξεκινούν από βάρη προεκπαιδευμένα στο ImageNet (μέσω `timm`) και εκπαιδεύονται ολόκληρα (full fine-tuning).
- **Είσοδος:** 320×320, δηλαδή η αρχική ανάλυση του dataset, ώστε κανένα μοντέλο να μην έχει πλεονέκτημα στην ανάλυση.
- **Ανισορροπία κλάσεων:** το 61% των εικόνων είναι Normal, οπότε χρησιμοποιείται weighted cross-entropy, με label smoothing 0.1.
- **Augmentation:** flips, περιστροφή έως 180°, ελαφρύ color jitter.
- **Βελτιστοποίηση:** AdamW με weight decay 0.05, one-cycle schedule, έως 30 epochs, early stopping (patience 7) με βάση το validation macro-F1.
- **Learning rate ανά μοντέλο:** τα CNN και το ViT θέλουν συνήθως διαφορετικό lr. Το `tune_lr.py` δοκιμάζει 3e-5, 1e-4 και 3e-4 στο fold 1 και κρατά για κάθε μοντέλο αυτό με το καλύτερο **validation** macro-F1 (το test δεν χρησιμοποιείται). Η επιλογή σώζεται στο `lr_choice.json`. Χωρίς αυτό το αρχείο, όλα τρέχουν με 1e-4.
- **Test-time augmentation (TTA):** στο test, εκτός από την κανονική πρόβλεψη, υπολογίζεται και ο μέσος όρος σε 8 εκδοχές κάθε εικόνας (4 περιστροφές × flip). Αναφέρονται και τα δύο αποτελέσματα.
- **Μετρικές:** accuracy, balanced accuracy, macro/weighted F1, macro AUC, F1 ανά κλάση, confusion matrix, και επιπλέον δυαδικά Normal vs αλλοίωση (sensitivity, specificity, AUC). Καταγράφονται επίσης παράμετροι, χρόνος εκπαίδευσης και χρόνος inference (χωρίς TTA).

- **Στατιστική σύγκριση:** εκτός από το paired t-test στα 5 folds (λίγα σημεία), το `compare.py` ενώνει τις προβλέψεις όλων των folds (κάθε εικόνα είναι στο test ακριβώς μία φορά) και δίνει 95% διαστήματα εμπιστοσύνης με bootstrap, διαφορές ανά ζεύγος μοντέλων με CI, McNemar test και καμπύλες ROC.

## Εκτέλεση

Όλα μαζί, από **PowerShell** (όχι Git Bash):

```
powershell -ExecutionPolicy Bypass -File C:\thesis\run_all.ps1
```

Ή ένα-ένα, από το `C:\thesis` και **όχι** από το Desktop:

```
cd C:\thesis
.\.venv312\Scripts\python.exe tune_lr.py              # 1. επιλογή lr ανά μοντέλο (9 εκπαιδεύσεις, προαιρετικό)
.\.venv312\Scripts\python.exe train.py --model all    # 2. και τα 3 μοντέλα × 5 folds
.\.venv312\Scripts\python.exe compare.py              # 3. πίνακες + γραφήματα στο comparison/
.\.venv312\Scripts\python.exe explain.py              # 4. Grad-CAM στο comparison/gradcam/
```

Αν η εκτέλεση διακοπεί, ξανατρέξε την ίδια εντολή. Τα folds που έχουν τελειώσει παραλείπονται και ένα fold που είχε μείνει στη μέση συνεχίζει από το τελευταίο epoch (αρχείο `last.pt`, σβήνεται στο τέλος).
Το fold 1 κάθε μοντέλου δεν ξανατρέχει: αντιγράφεται από το `tune_lr.py`, που το έχει ήδη εκπαιδεύσει με το lr που επιλέχθηκε και τις ίδιες ρυθμίσεις.
Τα βάρη του καλύτερου epoch σώζονται στο `best.pt` κάθε fold (float16, συνολικά ~2-3 GB), για το `explain.py`.
Για γρήγορο τεστ: `.\.venv312\Scripts\python.exe train.py --model resnet50 --folds 1 --epochs 2`.
Με τόσο λίγα epochs το learning rate μένει πολύ χαμηλό, οπότε τα νούμερα δεν σημαίνουν κάτι (ειδικά στο ViT).

**Χρειάζεται GPU.** Σε CPU η πλήρης εκτέλεση θα κρατούσε μέρες.

## AMD GPU (RX 9060 XT, ROCm στα Windows)

- Το `C:\thesis` είναι σύνδεσμος (junction) προς αυτόν τον φάκελο, όχι αντίγραφο. Χρειάζεται επειδή οι βιβλιοθήκες της AMD δεν διαβάζουν διαδρομές με ελληνικά. Τα αρχεία είναι τα ίδια.
- Δούλεψε με το `.venv312`. Το `.venv` (Python 3.14) δεν τρέχει στην κάρτα.
- Το `train.py` κλείνει το cudnn (MIOpen): η BatchNorm του δεν δουλεύει εδώ και οι συνελίξεις του έδωσαν `nan` στο EfficientNet.
