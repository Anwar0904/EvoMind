"""Guided regression search, final evaluation and model export with saved progress."""
import argparse
from pathlib import Path
import shlex

from backend.workflows.csv_regression import run_workflow
from scripts.choose_csv_task import main as choose


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=
        'New runs also accept choose_csv_task.py options such as --csv, --metric and --strategy.')
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--search-report', type=Path, help='Continue an existing completed regression search.')
    parser.add_argument('--pause-after', type=int)
    parser.add_argument('--final-timeout', type=float, default=None)
    parser.add_argument('--export-timeout', type=float, default=None)
    args, setup = parser.parse_known_args(argv)
    try:
        if args.resume:
            if setup or args.search_report or args.final_timeout is not None or args.export_timeout is not None:
                parser.error('Resume uses saved settings. Supply only --run-dir, --resume and optional --pause-after.')
            state = run_workflow(args.run_dir, resume=True, pause_after=args.pause_after)
        elif args.search_report:
            source_parser = argparse.ArgumentParser()
            source_parser.add_argument('--csv', required=True)
            source = source_parser.parse_args(setup)
            state = run_workflow(args.run_dir, csv_path=source.csv, search_report=args.search_report,
                                 pause_after=args.pause_after, final_timeout=60 if args.final_timeout is None else args.final_timeout,
                                 export_timeout=60 if args.export_timeout is None else args.export_timeout)
        else:
            if any(s == '--checkpoint' or s.startswith('--checkpoint=') for s in setup):
                parser.error('The workflow manages its own checkpoint inside --run-dir.')
            if '--csv' not in setup and not any(s.startswith('--csv=') for s in setup):
                path = input('CSV file path (or cancel): ').strip()
                if not path or path.lower() == 'cancel':
                    return None
                setup += ['--csv', str(Path(path).expanduser())]

            def start(options):
                # The shared wizard forwards task explicitly; this entry point
                # is regression-only, so remove the dispatcher flag.
                index = options.index('--task')
                options = options[:index] + options[index + 2:]
                return run_workflow(args.run_dir, csv_path=options[options.index('--csv') + 1],
                    search_args=options, pause_after=args.pause_after,
                    final_timeout=60 if args.final_timeout is None else args.final_timeout,
                    export_timeout=60 if args.export_timeout is None else args.export_timeout)

            state = choose(setup, search_runner=start, workflow=True)
        if state is not None:
            if state['stage'] != 'completed':
                print('Resume command:')
                print('PYTHONPATH="$PWD" .venv/bin/python -B scripts/run_csv_workflow.py --run-dir '
                      + shlex.quote(str(args.run_dir)) + ' --resume')
            else:
                print('For new rows, use scripts/predict_csv_regression.py with --model '
                      + shlex.quote(str(args.run_dir / 'model.zip')) + ' and --trust-local-model.')
        return state
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        parser.exit(1, f'Workflow stopped: {exc}\nProgress is in {args.run_dir}. '
                       'Keep existing receipts and outputs.\n')
    except (EOFError, KeyboardInterrupt):
        print('\nStopped. If a workflow was created, use --run-dir with --resume to recover.')
        return None


if __name__ == '__main__':
    main()
