import argparse
import matplotlib
matplotlib.use('Agg')
from src.config import PROFILES
from src.data import prepare
from src.eda import explore
from src.features import build
from src.models import fit_models
from src.analysis import evaluate
from src.report import write_report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Run the M5 portfolio pipeline')
    parser.add_argument('--profile',choices=PROFILES,default='portfolio')
    args=parser.parse_args()
    print(prepare(args.profile))
    explore()
    print(build())
    print(fit_models())
    evaluate()
    write_report()
    print('Finished. See README.md and reports/business_summary.md.')
