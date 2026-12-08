# CAD vs Real: part presence check
 
Python 3.11, Windows PowerShell.
 
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
 
Put the data in `data\caseA` (root-folder files) and `data\caseB` (TestCase2 files). Then:
 
    python .\src\phase3_classify.py .\data\caseA --reference BG_00.png --real BG_00.png BG_00_TestImage.png BG_00_TestImage2.png BG_00_TestImage3.png
    python .\src\phase4_table.py .\data\caseA
    python .\src\phase5_screens.py .\data\caseA
    python .\src\phase3_classify.py .\data\caseB --real BG_00.png
    python .\src\phase4_table.py .\data\caseB
    python .\src\phase5_screens.py .\data\caseB
 
Results are written to `outputs\`. `phase0` to `phase2` are exploration and diagnostic scripts.
 
## Limitations
 
- Expected labels were read by eye; thresholds were tuned on the same images.
- Only 13/32 (case A) and 6/32 (case B) parts are judged.
- Case A needs a reference photo from the same view; case B cannot report ALTERED.
 