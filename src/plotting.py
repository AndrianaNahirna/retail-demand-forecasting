import matplotlib.pyplot as plt
from .config import REPORTS

BLUE = '#235789'
TEAL = '#16877D'
ORANGE = '#D28A36'
GRAY = '#91A0AE'

def style():
    plt.rcParams.update({'figure.dpi':110,'savefig.dpi':160,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','axes.grid':True,'grid.alpha':0.18,
                         'axes.axisbelow':True})

def save(fig, name, reports=REPORTS):
    fig.tight_layout()
    fig.savefig(reports/name,bbox_inches='tight',facecolor='white')
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)
