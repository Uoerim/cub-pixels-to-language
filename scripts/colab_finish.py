import subprocess, sys
from pathlib import Path
FILES = [
    ('1nDj430ZAsyhiDlxiwKxSXX9xG_lZWLhF', 'eda/statistics_train.png'),
    ('1u3dlKZxBbq3dh4zA2FkN24szJV1O2aQy', 'gradcam/correct_00000_true_0_pred_0.png'),
    ('1597MbqDnYmHK2_T0fsGVNzJpCV3VWZCI', 'gradcam/correct_00001_true_0_pred_0.png'),
    ('1DoxNIyeJC0ylPUF6UTvhfhTv0NjyD9Vg', 'gradcam/wrong_00003_true_0_pred_2.png'),
    ('164PT98mHKk6lTHj0atVqI-H66oE7kWcF', 'gradcam/wrong_00008_true_0_pred_2.png'),
    ('1q-QLj-w0K_MxLHbXu9EPh_iOd2sl6NHH', 'tuning/comparison.png'),
    ('1XLe_VtFmqPwIhAJzFTLA7EAY6kXyTAdM', 'experiments/transfer_tuned/figures/accuracy_transfer.png'),
]
base = Path('outputs/verification/drive/downloaded')
for fid, rel in FILES:
    dest = base / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        subprocess.run(['gdown', '-q', fid, '-O', str(dest)], check=False)
subprocess.run([sys.executable, 'scripts/build_report.py', '.'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'weasyprint'], check=True)
from weasyprint import HTML
HTML('outputs/report/report.html').write_pdf('outputs/report/Team25_Final_Report.pdf')
print('PDF written', Path('outputs/report/Team25_Final_Report.pdf').stat().st_size)
