"""Select a prediction target; EvoMind supplies task, typing and metric defaults."""
import argparse
from backend.data.task_suggestion import read_csv_preview, suggest_task, infer_feature_types


def ask_task():
    while True:
        value = input('Classification or Regression? (or cancel): ').strip().lower()
        if value in {'classification', 'regression', 'cancel'}:
            return value
        print('Please enter Classification or Regression.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--max-evaluations', type=int, default=12)
    parser.add_argument('--task', choices=['classification', 'regression'], help='Override task suggestion.')
    parser.add_argument('--numeric-columns', nargs='*', default=None,
                        help='Advanced: override automatic feature typing; omitted means automatic.')
    args = parser.parse_args(argv)
    if not 2 <= args.max_evaluations <= 1000:
        parser.error('Fit budget must be between 2 and 1000.')
    try:
        names, rows = read_csv_preview(args.csv)
        print('Which column do you want to predict?')
        for i, name in enumerate(names, 1):
            print(f'{i}: {name}')
        while True:
            value = input('Target column number or exact name (or cancel): ').strip()
            if value.lower() == 'cancel':
                print('Cancelled. No training started.')
                return None
            if value in names:
                target = value
                break
            if value.isdigit() and 1 <= int(value) <= len(names):
                target = names[int(value) - 1]
                break
            print('Choose a column number or exact name from the list.')
        advice = suggest_task([row[names.index(target)] for row in rows])
        if advice['blocked']:
            raise ValueError(advice['reason'])
        task = args.task or advice['suggested_task']
        if task is None:
            print(advice['reason'])
            task = ask_task()
        if task == 'cancel':
            print('Cancelled. No training started.')
            return None
        if args.numeric_columns is None:
            numeric = infer_feature_types(names, rows, target)['numeric_columns']
        else:
            numeric = args.numeric_columns
            if len(set(numeric)) != len(numeric) or any(n not in names or n == target for n in numeric):
                raise ValueError('Numeric feature names must be unique, known, and exclude the target.')
        while True:
            metric = 'Macro-F1 (higher is better)' if task == 'classification' else 'RMSE (lower is better)'
            print(f'\nTarget: {target} | Task: {task.title()} | Optimize: {metric}')
            print('Numeric features:', ', '.join(numeric) or '(none)')
            print('Categorical features:', ', '.join(n for n in names if n != target and n not in numeric) or '(none)')
            print(f'Local search: at most {args.max_evaluations} fits. Task/type defaults are suggestions.')
            action = input('Press Enter to start; type task to change task, or cancel to stop: ').strip().lower()
            if action == 'task':
                task = ask_task()
                if task != 'cancel':
                    continue
            if action not in {'', 'run', 'start'}:
                print('Cancelled. No training started.')
                return None
            break
    except (EOFError, KeyboardInterrupt):
        print('\nCancelled. No training started.')
        return None
    except (ValueError, OSError) as exc:
        print(f'Cannot start: {exc}')
        return None
    from scripts.demo_csv_search import main as run_search
    return run_search(['--task', task, '--csv', args.csv, '--target', target,
                       '--strategy', 'mutation_only', '--max-evaluations', str(args.max_evaluations),
                       '--numeric-columns', *numeric])


if __name__ == '__main__':
    main()
