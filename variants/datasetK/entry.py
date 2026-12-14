"""Run unchanged train.py or render.py with process-local camera replacements."""
from pathlib import Path
import runpy,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import install

def main(stage):
    if '--render_path' in sys.argv:
        raise SystemExit('datasetK variant: novel-path MiniCam is not supported; use calibrated input cameras.')
    install(stage)
    sys.argv[0]=str(ROOT/f'{stage}.py')
    runpy.run_path(sys.argv[0],run_name='__main__')
