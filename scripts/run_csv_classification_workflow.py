"""Guided CSV classification search, final evaluation and trusted local export."""
import argparse
from pathlib import Path
import shlex

from backend.workflows.csv_classification import run_workflow
from scripts.choose_csv_task import main as choose


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog='New runs accept setup options: --csv, --metric, --strategy and provider settings.')
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--search-report', type=Path)
    parser.add_argument('--stop-after-search', action='store_true')
    parser.add_argument('--final-timeout', type=float, default=None)
    parser.add_argument('--export-timeout', type=float, default=None)
    args, setup = parser.parse_known_args(argv)
    try:
        if args.resume:
            if setup or args.search_report or args.final_timeout is not None or args.export_timeout is not None:
                parser.error('Resume uses saved inputs and settings.')
            state = run_workflow(args.run_dir, resume=True, stop_after_search=args.stop_after_search)
        elif args.search_report:
            source_parser = argparse.ArgumentParser()
            source_parser.add_argument('--csv', required=True)
            source = source_parser.parse_args(setup)
            state = run_workflow(args.run_dir, csv_path=source.csv, search_report=args.search_report,
                stop_after_search=args.stop_after_search,
                final_timeout=60 if args.final_timeout is None else args.final_timeout,
                export_timeout=60 if args.export_timeout is None else args.export_timeout)
        else:
            if any(s.split('=')[0] in ('--checkpoint', '--pause-after') for s in setup):
                parser.error('Classification supports --stop-after-search; per-fit checkpoints are not wired into this command.')
            if not any(s.split('=')[0] == '--csv' for s in setup):
                path = input('CSV file path (or cancel): ').strip()
                if not path or path.lower() == 'cancel':
                    return None
                setup += ['--csv', str(Path(path).expanduser())]
            def start(options):
                return run_workflow(args.run_dir, csv_path=options[options.index('--csv') + 1],
                    search_args=options, stop_after_search=args.stop_after_search,
                    final_timeout=60 if args.final_timeout is None else args.final_timeout,
                    export_timeout=60 if args.export_timeout is None else args.export_timeout)
            state = choose(setup, search_runner=start, workflow='classification')
        if state is not None and state['stage'] != 'completed':
            print('Resume command:')
            print('PYTHONPATH="$PWD" .venv/bin/python -B scripts/run_csv_classification_workflow.py '
                  '--run-dir ' + shlex.quote(str(args.run_dir)) + ' --resume')
        return state
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        parser.exit(1, f'Workflow stopped: {exc}\nKeep the workflow directory and existing receipts.\n')
    except (EOFError, KeyboardInterrupt):
        print('\nStopped. Saved stages can be inspected with --run-dir and --resume.')
        return None


if __name__ == '__main__':
    main()
